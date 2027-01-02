//! The planner stage by stage: a plan and a score as text, then 25 music tokens a second, one text that goes on. A stage may write tokens of one run of the vocabulary (and a few besides), until one of
//! some ids comes or it has its length. Sampling as the makers have it (acemusic/lm/stages.py and the back ends):
//!   a token that stands c times among the last `window` ones of the stage: its logit / penalty^c, or times it below 0; the temperature; the top_k best, of equal ones the lowest ids;
//!   made to sum to 1, the likeliest of them that make up top_p, the one that crosses it too; one draw.
//! With a drafter (`draft.rs`) a pass checks up to seven guesses at once. Guess d was drawn by the same rule from the drafter's numbers, with probability q(d); it stays with min(1, p(d) / q(d)), p the
//! planner's; the first that does not is drawn anew from max(p - q, 0), and behind a block that stays whole one more token from p: every token has the planner's distribution, whatever the guesses are.
//! (The draws differ from those without a drafter, so a seed gives another song.)
//!
//! The engine's own code does the same with `llm/planner.cpp`.

use std::collections::{BTreeMap, VecDeque};

use korat_plugin::{Result, bail};

use crate::draft::Drafter;
use korat_plugin::model::Running;

use crate::lm::{Among, BEST, Best, CONTEXT, Input, PASS, Rule, Scores, Sequence};
use crate::random::Mt64;

#[derive(Clone, Debug)]
pub struct Stage {
    /// everything before the stage, and what it has written before (it goes on behind them; they count for the penalty and the limit)
    pub prefix: Vec<u32>,
    pub done: Vec<u32>,
    /// tokens the stage may have in all
    pub limit: usize,
    /// the ids it may write, [from, to), and those that end it
    pub from: u32,
    pub to: u32,
    pub stops: Vec<u32>,
    pub how: How,
    pub seed: u64,
}
#[derive(Clone, Copy, Debug)]
pub struct How { pub temperature: f32, pub top_k: usize, pub top_p: f32, pub penalty: f32, pub window: usize }

/// The ids that may be drawn and their probabilities, the likeliest first.
#[derive(Clone, Debug, Default)]
pub struct Law { pub ids: Vec<u32>, pub p: Vec<f64> }
impl Law {
    pub fn of(&self, t: u32) -> f64 { self.ids.iter().position(|i| *i == t).map_or(0.0, |i| self.p[i]) }
    /// One of them.
    pub fn draw(&self, g: &mut Mt64) -> u32 { self.ids[draw(&self.p, g)] }
}
fn draw(p: &[f64], g: &mut Mt64) -> usize {
    let mut u = g.unit();
    for (i, x) in p[..p.len() - 1].iter().enumerate() {
        if u < *x { return i; }
        u -= x;
    }
    p.len() - 1
}
/// What stands in the place of guess d, drawn from q, so that it has the law p: none, d itself; else another.
pub fn instead(p: &Law, q: &Law, d: u32, g: &mut Mt64) -> Option<u32> {
    if g.unit() * q.of(d) < p.of(d) { return None; }
    let mut r: Vec<f64> = p.ids.iter().zip(&p.p).map(|(i, x)| (x - q.of(*i)).max(0.0)).collect();
    let sum: f64 = r.iter().sum();
    // (the two are the same to the last bit, the guess was refused by rounding alone)
    if sum > 0.0 { r.iter_mut().for_each(|x| *x /= sum); } else { r = p.p.clone(); }
    Some(p.ids[draw(&r, g)])
}

impl Stage {
    fn may(&self, id: u32) -> bool { (self.from..self.to).contains(&id) || self.stops.contains(&id) }
    /// The part of the vocabulary that holds them: its first token, how many.
    pub fn run(&self) -> (usize, usize) {
        let lo = self.stops.iter().copied().fold(self.from, u32::min);
        let hi = self.stops.iter().map(|t| t + 1).fold(self.to, u32::max);
        (lo as usize, (hi - lo) as usize)
    }
    /// How many of a row's best are enough; 0: only the whole row is. Penalties only push tokens back: the best top_k behind them are among the best top_k + (the tokens they may touch) before. Ids of
    /// the run that may not be written stand between them.
    pub fn candidates(&self) -> usize {
        if self.how.top_k == 0 { return 0; }
        // (the head's rows go by tiles of 64: those of the first one stand among the best, too)
        let between = self.run().1.saturating_sub((self.to - self.from) as usize) + 64;
        let k = self.how.top_k + if self.how.penalty != 1.0 { self.how.window } else { 0 } + between;
        if k <= BEST { k } else { 0 }
    }
    /// What the rule makes of a row's candidates. recent: the stage's tokens.
    pub fn law(&self, mut c: Vec<(f32, u32)>, recent: &[u32]) -> Result<Law> {
        let h = &self.how;
        c.retain(|x| x.0.is_finite() && self.may(x.1));
        if c.is_empty() { bail!("the planner gave no numbers"); }
        if h.penalty != 1.0 && h.window > 0 {
            let mut seen: BTreeMap<u32, i32> = BTreeMap::new();
            for t in &recent[recent.len().saturating_sub(h.window)..] { *seen.entry(*t).or_default() += 1; }
            for (v, id) in &mut c {
                if let Some(n) = seen.get(id) {
                    let f = f64::from(h.penalty).powf(f64::from(*n)) as f32;
                    *v = if *v < 0.0 { *v * f } else { *v / f };
                }
            }
        }
        let k = if h.top_k > 0 { h.top_k.min(c.len()) } else { c.len() };
        let better = |a: &(f32, u32), b: &(f32, u32)| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1));
        if k < c.len() { c.select_nth_unstable_by(k, better); c.truncate(k); }
        c.sort_unstable_by(better);
        let t = f64::from(h.temperature).max(1e-5);
        let mut p: Vec<f64> = c.iter().map(|x| ((f64::from(x.0) - f64::from(c[0].0)) / t).exp()).collect();
        let sum: f64 = p.iter().sum();
        let (mut n, mut before) = (0, 0.0);
        while n < k && (n == 0 || before < f64::from(h.top_p) * sum) { before += p[n]; n += 1; }
        p.truncate(n);
        let sum: f64 = p.iter().sum();
        p.iter_mut().for_each(|x| *x /= sum);
        Ok(Law { ids: c[..n].iter().map(|x| x.1).collect(), p })
    }
}

/// Tokens a plan writes by itself, and plans that are under way at once.
const STEPS: usize = 8;
const AHEAD: usize = 2;
/// Guesses at a time; rounds that are watched, and the guesses that must stay in one for it to be faster than its tokens one by one (9070 XT, bf16: a round 9.4 ms, a token 5.5).
const GUESSES: usize = 7;
const WATCH: usize = 32;
const WORTH: f64 = 0.7;

/// Passes; those with guesses, these and how many stayed.
#[derive(Clone, Copy, Debug, Default)]
pub struct Stats { pub steps: usize, pub rounds: usize, pub guesses: usize, pub kept: usize }

pub struct Writer<'a, 'b> {
    s: Stage,
    seq: &'b mut Sequence<'a>,
    draft: Option<&'b mut Drafter<'a>>,
    best: Best,
    g: Mt64,
    /// how the engine draws by itself; the plans that do, and how many tokens each makes; tokens that were asked for in all
    rule: Rule,
    sent: VecDeque<(Running, usize)>,
    asked: usize,
    /// ... it knows where they are
    begun: bool,
    /// tokens the last pass made that nobody has asked for yet
    queue: VecDeque<u32>,
    last: u32,
    stop: Option<u32>,
    out: Vec<u32>,
    /// passes without guesses still to go; the last rounds
    plain: usize,
    tried: usize,
    stayed: usize,
    pub stats: Stats,
}

impl<'a, 'b> Writer<'a, 'b> {
    /// Reads what stands before the stage. draft: made for this stage's tokens.
    pub fn new(seq: &'b mut Sequence<'a>, s: Stage, draft: Option<&'b mut Drafter<'a>>) -> Result<Writer<'a, 'b>> {
        let vocab = seq.lm.vocab;
        if s.prefix.is_empty() || s.to <= s.from || s.to as usize > vocab || s.stops.iter().any(|t| *t as usize >= vocab) { bail!("a stage of a song: {} tokens before it, ids {} to {}", s.prefix.len(), s.from, s.to); }
        let k = s.candidates();
        if draft.is_some() && k == 0 { bail!("guesses need a top_k of at most 900 or so"); }
        let (lo, n) = s.run();
        // (of a whole row all is looked at: the head's own rows)
        let best = if k == 0 { Best { among: seq.lm.among(0, vocab)?, k: 0, within: false } } else { let a = seq.lm.among(lo, n).or_else(|_| seq.lm.among(0, vocab))?; Best { among: a, k: k.min(a.a + a.n), within: false } };
        let out = s.done.clone();
        let t = [&s.prefix[..], &out].concat();
        if t.len() >= CONTEXT { bail!("{} tokens do not fit the planner's context of {CONTEXT}", t.len()); }
        let h = s.how;
        let rule = Rule { from: s.from, to: s.to, stops: s.stops.clone(), top_k: h.top_k, temperature: h.temperature, top_p: h.top_p, penalty: h.penalty, window: if h.penalty != 1.0 { h.window } else { 0 } };
        let mut w = Writer { g: Mt64::new(s.seed), rule, sent: VecDeque::new(), asked: 0, begun: false, s, seq, draft, best, queue: VecDeque::new(), last: 0, stop: None, out, plain: 0, tried: 0, stayed: 0, stats: Stats::default() };
        w.read(&t)?;
        Ok(w)
    }
    /// All but the last token, which the next step reads.
    fn read(&mut self, t: &[u32]) -> Result {
        self.seq.restart()?;
        if let Some(d) = &mut self.draft { d.reset(); }
        for part in t[..t.len() - 1].chunks(PASS) {
            self.seq.rows(Input::Words(part), &[], false)?;
            if let Some(d) = &mut self.draft { d.feed(self.seq, part.len())?; }
        }
        self.last = t[t.len() - 1];
        self.asked = self.out.len();
        self.begun = false;
        Ok(())
    }
    pub fn tokens(&self) -> &[u32] { &self.out }
    /// The id that ended the stage; none: its length did.
    pub fn stopped(&self) -> Option<u32> { self.stop }
    /// Nobody wants what is still under way.
    pub fn leave(mut self) -> Result { self.over() }
    /// Back to the first n tokens, the draws from another seed.
    pub fn rewind(&mut self, n: usize, seed: u64) -> Result {
        self.out.truncate(n);
        self.g = Mt64::new(seed);
        self.stop = None;
        self.queue.clear();
        self.over()?;
        let t = [&self.s.prefix[..], &self.out].concat();
        self.read(&t)
    }

    /// Row r's candidates, by the tokens they are.
    fn row(among: &Among, s: &Scores, r: usize) -> Vec<(f32, u32)> {
        let val = &s.val[r * s.k..(r + 1) * s.k];
        let id = |at: usize| (at >= among.a && at < among.a + among.n).then(|| (among.lo + at - among.a) as u32);
        if s.idx.is_empty() { return val.iter().enumerate().filter_map(|(i, v)| Some((*v, id(i)?))).collect(); }
        val.iter().zip(&s.idx[r * s.k..]).filter_map(|(v, i)| Some((*v, id(usize::try_from(*i).ok()?)?))).collect()
    }
    /// What is still under way is not wanted any more.
    fn over(&mut self) -> Result {
        for (r, _) in std::mem::take(&mut self.sent) { self.seq.engine.end(r)?; }
        Ok(())
    }
    /// The next tokens, `most` of them, of plans that draw by themselves. The plans behind the one that is waited for are sent as if no stop came: what they make behind one is left out.
    fn steps(&mut self, most: usize) -> Result {
        if !std::mem::replace(&mut self.begun, true) {
            self.asked = self.out.len();
            self.seq.begin(self.last, &self.out, &self.rule)?;
        }
        let end = self.s.limit.min(self.out.len() + most);
        while self.sent.len() < AHEAD {
            let n = STEPS.min(end - self.asked).min(CONTEXT - 1 - self.seq.len);
            if n == 0 { break; }
            let u: Vec<f64> = (0..n).map(|_| self.g.unit()).collect();
            self.sent.push_back((self.seq.steps(&u, &self.best, &self.rule, self.draft.as_deref_mut())?, n));
            self.asked += n;
        }
        let Some((r, n)) = self.sent.pop_front() else { return Ok(()) };
        self.queue.extend(self.seq.engine.end(r)?.remove(0).iter().map(|t| t.to_bits()));
        self.stats.steps += n - 1;
        Ok(())
    }
    fn step(&mut self) -> Result {
        let r = self.seq.step(self.last, &self.best)?;
        if let Some(d) = &mut self.draft { d.feed(self.seq, 1)?; }
        let s = self.seq.scores(r, &self.best)?;
        let t = self.s.law(Self::row(&self.best.among, &s, 0), &self.out)?.draw(&mut self.g);
        self.queue.push_back(t);
        Ok(())
    }
    fn round(&mut self, n: usize) -> Result {
        let best = self.best;
        // (a number for each guess; behind the end nothing is guessed, and its number is the next one's)
        let mut g = self.g.clone();
        let u: Vec<f64> = (0..n).map(|_| g.unit()).collect();
        let (mut d, got) = self.draft.as_mut().expect("rounds are a drafter's").draft(self.seq, self.last, &self.out, &self.rule, &u, &best)?;
        if let Some(e) = d.iter().position(|t| self.s.stops.contains(t)) { d.truncate(e + 1); }
        let mut so = self.out.clone();
        let mut q: Vec<Law> = Vec::new();
        for (i, t) in d.iter().enumerate() {
            self.g.unit();
            q.push(self.s.law(Self::row(&best.among, &got, i), &so)?);
            so.push(*t);
        }
        let t: Vec<u32> = std::iter::once(self.last).chain(d.iter().copied()).collect();
        let (r, _) = self.seq.rows(Input::Words(&t), &[(0..t.len(), self.best)], true)?.expect("its rows are asked for");
        let got = self.seq.scores(r, &self.best)?;
        let mut so = self.out.clone();
        let mut a = 0;
        let last = loop {
            let p = self.s.law(Self::row(&self.best.among, &got, a), &so)?;
            if a == d.len() { break p.draw(&mut self.g); }
            if let Some(o) = instead(&p, &q[a], d[a], &mut self.g) { break o; }
            so.push(d[a]);
            a += 1;
        };
        self.seq.keep(a + 1)?;
        self.draft.as_mut().expect("a drafter").feed(self.seq, a + 1)?;
        self.queue.extend(&d[..a]);
        self.queue.push_back(last);
        self.stats.rounds += 1;
        self.stats.guesses += d.len();
        self.stats.kept += a;
        // a drafter that does not pay for itself rests a while (told by what stayed, never by the clock: a seed stays a seed)
        self.tried += 1;
        self.stayed += a;
        if self.tried == WATCH {
            if (self.stayed as f64) < WATCH as f64 * WORTH { self.plain = 8 * WATCH; }
            (self.tried, self.stayed) = (0, 0);
        }
        Ok(())
    }
    /// A token; none: the stage is over.
    pub fn next(&mut self) -> Result<Option<u32>> {
        if self.stop.is_some() || self.out.len() >= self.s.limit { return Ok(None); }
        if self.queue.is_empty() {
            let room = CONTEXT - self.seq.len;
            if room < 2 && self.sent.is_empty() { return Ok(None); }
            let n = GUESSES.min(self.s.limit - self.out.len() - 1).min(room.saturating_sub(2));
            if self.best.k == 0 { self.step()?; }
            else if self.draft.is_none() || self.plain > 0 || n == 0 {
                // (a drafter that rests: so many steps, and all of them have come before the next guesses)
                let most = if self.draft.is_none() { usize::MAX - self.out.len() } else { self.plain.max(1) };
                self.steps(most)?;
                self.plain = self.plain.saturating_sub(self.queue.len());
                if self.queue.is_empty() { return Ok(None); }
            } else { self.begun = false; self.round(n)?; }
            self.stats.steps += 1;
        }
        let t = self.queue.pop_front().expect("a pass makes one at least");
        if self.queue.is_empty() { self.last = t; }
        if self.s.stops.contains(&t) { self.stop = Some(t); self.queue.clear(); self.over()?; return Ok(None); }
        self.out.push(t);
        Ok(Some(t))
    }
}

/// A run of one token of so many is a planner that hangs (as the makers'): with a penalty, without.
const HANGS: [usize; 2] = [16, 250];
/// Tries to go on from before such a run, with other draws.
const AGAIN: u64 = 3;

/// A song's music tokens, told from `first` on, as they come: more(all that are safe from being taken back, whether they are all) -> after which it goes on.
pub fn music(w: &mut Writer, first: u32, more: &mut dyn FnMut(&[u32], bool) -> Result) -> Result<Vec<u32>> {
    let hang = HANGS[usize::from(!(w.s.how.penalty > 1.0 && w.s.how.window > 0))];
    let mut codes: Vec<u32> = w.out.iter().map(|t| t - first).collect();
    let (mut again, mut run) = (0, 0);
    let seed = w.s.seed;
    loop {
        let Some(t) = w.next()? else { break };
        run = if codes.last() == Some(&(t - first)) { run + 1 } else { 1 };
        codes.push(t - first);
        if run >= hang {
            if again == AGAIN { bail!("the planner writes one token again and again ({}), also with other draws: another precision or another seed may help", t - first); }
            again += 1;
            codes.truncate(codes.len() - run);
            w.rewind(codes.len(), seed + again)?;
            run = codes.iter().rev().take_while(|c| Some(*c) == codes.last()).count();
            continue;
        }
        more(&codes[..codes.len() - run], false)?;
    }
    if codes.is_empty() { bail!("the planner ended the song before its first token"); }
    more(&codes, true)?;
    Ok(codes)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stage(how: How) -> Stage { Stage { prefix: vec![1], done: vec![], limit: 9, from: 10, to: 20, stops: vec![3], how, seed: 0 } }

    #[test]
    fn a_row_becomes_a_law() {
        let s = stage(How { temperature: 1.0, top_k: 3, top_p: 1.0, penalty: 2.0, window: 4 });
        assert_eq!((s.run(), s.candidates()), ((3, 17), 3 + 4 + 7 + 64));
        // (5 is none it may write; 12 came twice among the last four; equal ones: the lowest id)
        let l = s.law(vec![(9.0, 5), (8.0, 12), (3.0, 11), (3.0, 10), (-1.0, 13), (f32::NAN, 14)], &[12, 11, 10, 9, 12, 12]).unwrap();
        assert_eq!(l.ids, [11, 12, 10]);
        assert!((l.p.iter().sum::<f64>() - 1.0).abs() < 1e-12 && l.p[0] > l.p[1]);
        // top_p: the one that crosses it stays
        let l = Stage { how: How { top_p: 0.6, penalty: 1.0, ..s.how }, ..s }.law(vec![(1.0, 10), (1.0, 11), (1.0, 12)], &[]).unwrap();
        assert_eq!(l.ids, [10, 11]);
    }

    /// A kept or replaced guess has the planner's law, by counting.
    #[test]
    fn guesses_change_no_law() {
        let (p, q) = (Law { ids: vec![1, 2, 3], p: vec![0.5, 0.3, 0.2] }, Law { ids: vec![2, 3, 4], p: vec![0.6, 0.2, 0.2] });
        let mut g = Mt64::new(5);
        let mut n = [0usize; 5];
        for _ in 0..200_000 { let d = q.draw(&mut g); n[instead(&p, &q, d, &mut g).unwrap_or(d) as usize] += 1; }
        for (i, want) in [(1, 0.5), (2, 0.3), (3, 0.2), (4, 0.0)] { assert!((n[i] as f64 / 200_000.0 - want).abs() < 0.005, "{n:?}"); }
    }
}
