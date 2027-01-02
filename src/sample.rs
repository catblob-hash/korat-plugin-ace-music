//! The latents of a song's windows: the DiT under a solver (`song.rs`). x_t, the solver's pair and its velocities stay on the card, so that an evaluation stands behind the one before it and the card
//! never waits for the sandbox; what a step does to them is `mix`, whose sums are those of a loop over fp32 numbers.

use std::collections::{BTreeMap, VecDeque};

use korat_plugin::model::{At, Engine, Made, Model, Ops, Plan, Running};
use korat_plugin::{Result, bail};

use crate::dit::{Dit, Window, Z};
use crate::ops::Rows;
use crate::song::{CONTEXT, Eval, Solver, joined};

/// Evaluations that are under way at once.
const AHEAD: usize = 3;

/// What an evaluation's plan is made for; its numbers come with each run.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Shape { w: Window, frames: usize, held: usize, between: bool, gives_between: bool, past: bool, keep: bool }
struct Turn { made: Made, x: At, from: At, back: At, on: At, past: Option<At>, time: At }

pub struct Sampler<'a> {
    engine: &'a Engine<'a>,
    dit: &'a Dit,
    m: &'a Model,
    text: usize,
    /// what the mask's other row has besides
    other: Vec<f32>,
    /// rows of the times that were looked at
    times: BTreeMap<u32, Vec<f32>>,
    turns: BTreeMap<Shape, Turn>,
}

impl<'a> Sampler<'a> {
    /// texts: [`crate::dit::Texts::encode`]'s; for windows of up to so many frames.
    pub fn new(engine: &'a Engine<'a>, dit: &'a Dit, m: &'a Model, texts: &[Vec<f32>; 2], frames: usize) -> Result<Sampler<'a>> {
        let text = dit.front(engine, m, texts)?;
        let (_, other) = dit.base(engine, m, frames)?;
        let mut p = Plan::new();
        dit.room(&mut p, text, frames);
        for b in ["x0", "eps", "state", "a", "b", "noise", "p1", "p2"] { p.kept(b, frames * Z); }
        p.kept("known", CONTEXT * Z);
        p.kept("rest", Z);
        engine.send(m, p)?;
        Ok(Sampler { engine, dit, m, text, other, times: BTreeMap::new(), turns: BTreeMap::new() })
    }

    /// The latent `[codes][128]` of a window. known: what is known of its first frames (the end of the window before): the first `locked` of them stay and stand in every x_t as (1 - t) known + t noise,
    /// the others go over into the new ones. rows: of its pass, with those that are not made. base: the latent a solver begins with that does not begin with noise alone. tell(evaluations done).
    #[allow(clippy::too_many_arguments)]
    pub fn window(&mut self, s: &Solver, codes: &[u32], rows: usize, known: &[f32], locked: usize, noise: &[f32], base: Option<&[f32]>, tell: &mut dyn FnMut(usize) -> Result) -> Result<Vec<f32>> {
        let n = codes.len();
        if noise.len() != n * Z || known.len() > n * Z || known.len() > CONTEXT * Z || known.len() < locked * Z || rows - n > 1 { bail!("a window's noise, or what is known of it"); }
        let evals = s.plan();
        let mut new: Vec<f32> = evals.iter().map(|e| e.t as f32).filter(|t| !self.times.contains_key(&t.to_bits())).collect();
        new.dedup();
        if !new.is_empty() { for (t, r) in new.iter().zip(self.dit.times(self.engine, self.m, &new)?) { self.times.insert(t.to_bits(), r); } }
        let mut p = Plan::new();
        let w = self.dit.window(&mut p, self.text, codes, rows, &self.other)?;
        let z = p.input(noise);
        for to in ["noise", "eps"] { p.copy(&z, to, n * Z); }
        match base {
            Some(b) if b.len() == n * Z => { let b = p.input(b); p.copy(&b, "x0", n * Z); }
            Some(_) => bail!("a latent of another length than the song"),
            None => p.zeros(&"x0".into(), n * Z),
        }
        if locked > 0 { let k = p.input(&known[..locked * Z]); p.copy(&k, "known", locked * Z); }
        if rows > n { let r = p.input(self.dit.silence(self.m, n)); p.copy(&r, "rest", Z); }
        self.engine.send(self.m, p)?;

        let mut sent: VecDeque<Running> = VecDeque::new();
        let (mut next, mut done) = (0, 0);
        while done < evals.len() {
            while next < evals.len() && sent.len() < AHEAD {
                sent.push_back(self.eval(&evals[next], w, n, locked)?);
                next += 1;
            }
            self.engine.end(sent.pop_front().expect("one is under way"))?;
            done += 1;
            tell(done)?;
        }
        let mut p = Plan::new();
        p.read(&"x0".into(), n * Z);
        let x = self.engine.run(self.m, p)?.remove(0);
        if x.iter().any(|v| !v.is_finite()) { bail!("the DiT gave numbers that are none"); }
        Ok(joined(x, known, locked))
    }

    /// Gives its memory back, for the next song's.
    pub fn gone(self) -> Result {
        let mut p = Plan::new();
        for k in ["front", "base", "frames", "cs", "x0", "eps", "state", "a", "b", "noise", "p1", "p2", "known", "rest"] { p.let_go(k); }
        self.engine.send(self.m, p)
    }

    fn eval(&mut self, e: &Eval, w: Window, frames: usize, held: usize) -> Result<Running> {
        let s = Shape { w, frames, held, between: e.between, gives_between: e.gives_between, past: e.past.is_some(), keep: e.keep };
        let pair = |t: f64| [(1.0 - t) as f32, t as f32];
        let ([fr, ft], time) = (pair(e.from), &self.times[&(e.t as f32).to_bits()]);
        if !self.turns.contains_key(&s) {
            let made = self.plan(s);
            self.turns.insert(s, made);
        }
        let t = self.turns.get_mut(&s).expect("made just now");
        t.made.set(&t.x, &pair(e.t));
        t.made.set(&t.from, &[fr, ft]);
        t.made.set(&t.back, &[1.0, -ft]);
        t.made.set(&t.on, &[1.0, fr]);
        if let (Some(at), Some(c)) = (&t.past, e.past) { t.made.set(at, &c); }
        t.made.set(&t.time, time);
        self.engine.again(&mut t.made)
    }

    fn plan(&self, s: Shape) -> Turn {
        let (n, held) = (s.frames * Z, s.held * Z);
        let at = |k: &str| At::from(k);
        let mut p = Plan::new();
        let (x_, from, back, on) = (p.input(&[0f32; 2]), p.input(&[0f32; 2]), p.input(&[0f32; 2]), p.input(&[0f32; 2]));
        let (past, time) = (s.past.then(|| p.input(&[0f32; 3])), p.input(&vec![0f32; 2048]));
        let x = p.buffer(s.w.rows * Z);
        let two = |p: &mut Plan, a: At, b: At, by: &At, y: At, n: usize| p.op("mix", &[("a", a.into()), ("b", b.into()), ("by", by.into()), ("y", y.into()), ("n", n.into())]);
        let [a, b] = if s.between { ["a", "b"] } else { ["x0", "eps"] };
        if !s.between { two(&mut p, at(a), at(b), &from, at("state"), n); }
        if held > 0 { two(&mut p, at("known"), at("noise"), &x_, x.clone(), held); }
        two(&mut p, at(a).at(held), at(b).at(held), &x_, x.at(held), n - held);
        if s.w.rows > s.frames { p.copy("rest", x.at(n), Z); }
        let v = self.dit.eval(&mut p, &s.w, &x, &time);
        let mut w = v.clone();
        if let Some(by) = &past {
            w = p.buffer(n);
            p.op("mix", &[("a", (&v).into()), ("b", at("p1").into()), ("c", at("p2").into()), ("by", by.into()), ("y", (&w).into()), ("n", n.into())]);
        }
        if s.keep { p.copy("p1", "p2", n); p.copy(&v, "p1", n); }
        let [a, b] = if s.gives_between { ["a", "b"] } else { ["x0", "eps"] };
        two(&mut p, at("state"), w.clone(), &back, at(a), n);
        two(&mut p, at("state"), w, &on, at(b), n);
        Turn { made: self.engine.made(self.m, p), x: x_, from, back, on, past, time }
    }
}
