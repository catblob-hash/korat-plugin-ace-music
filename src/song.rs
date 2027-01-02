//! What lies between the networks of ACE-Music V1 Flash: the windows of a song that is rendered while its tokens come, the flow's solvers, the noise. After
//! acemusic/{timeline.py, backend/pytorch/{dit,dit_noise,dit_sampling}.py}; the engine's own code does the same with `pipeline/flash_song.cpp`.

use korat_plugin::{Result, bail};

use crate::decoder::SAMPLES;
use crate::dit::Z;

/// Frames of the window before that a window reads again, and new ones.
pub const CONTEXT: usize = 256;
pub const HOP: usize = 512;
pub const WINDOW: usize = CONTEXT + HOP;

#[derive(Clone, Copy, Debug, Default)]
pub struct Window {
    /// frames; the first `overlap` of them are known, but for the last `redo` of these
    pub start: usize,
    pub end: usize,
    pub overlap: usize,
    pub redo: usize,
    pub last: bool,
    /// frames at its end whose sound waits for the next window, to go over into it
    pub hold: usize,
}
impl Window {
    pub fn locked(&self) -> usize { self.overlap - self.redo }
    /// Samples (from the song's start) that no later window changes.
    pub fn stable(&self) -> usize { SAMPLES * if self.last { self.end } else { self.end.saturating_sub(self.hold) } }
}

/// The song so far: its latent, how much of its sound is given out, and the sound of the last window's end, which the next one is faded in over.
pub struct Timeline { redo: usize, first: usize, hold: usize, branched: bool, latent: Vec<f32>, pending: Vec<f32>, given: usize }
impl Timeline {
    /// first: tokens of the first window; from there on every window has 256 frames of the one before and 512 new ones. hold: the makers' 256; with fewer the sound comes sooner and goes over into the
    /// next window faster.
    pub fn new(redo: usize, first: usize, hold: usize) -> Timeline { Timeline { redo, first, hold, branched: false, latent: Vec::new(), pending: Vec::new(), given: 0 } }
    /// Goes on from the first (even) frames of an earlier song: their latent, its sound from there on (at most 256 frames of it are used, for the fade).
    pub fn branch(&mut self, latent: Vec<f32>, mut after: Vec<f32>) {
        self.latent = latent;
        self.given = self.frames() * SAMPLES;
        after.truncate(CONTEXT * SAMPLES * 2);
        (self.pending, self.branched) = (after, true);
    }
    pub fn frames(&self) -> usize { self.latent.len() / Z }
    pub fn given(&self) -> usize { self.given }
    pub fn latent(&self) -> &[f32] { &self.latent }
    /// Tokens the next window waits for.
    pub fn wanted(&self) -> usize {
        let had = self.frames();
        if self.first == WINDOW { return had - had.min(CONTEXT) + WINDOW; }
        if had > 0 || self.branched { had + HOP } else { self.first }
    }
    pub fn next(&self, have: usize, closed: bool) -> Option<Window> {
        let (had, want) = (self.frames(), self.wanted());
        if have <= had || (!closed && have < want) { return None; }
        let (overlap, end) = (had.min(CONTEXT), have.min(want));
        Some(Window { start: had - overlap, end, overlap, redo: if self.branched { 0 } else { overlap.min(self.redo) }, last: closed && end == have, hold: self.hold })
    }
    /// What is known of a window's first frames, `[overlap][128]`.
    pub fn reference(&self, w: &Window) -> &[f32] { &self.latent[w.start * Z..(w.start + w.overlap) * Z] }
    /// The window's latent `[frames][128]` and its sound from sample `from` (of the song) on: what can be given out.
    pub fn accept(&mut self, w: &Window, latent: &[f32], mut sound: Vec<f32>, from: usize) -> Result<Vec<f32>> {
        if self.frames() != w.start + w.overlap || latent.len() != (w.end - w.start) * Z || from > self.given || sound.len() / 2 != w.end * SAMPLES - from { bail!("a window that does not follow the song"); }
        sound.drain(..(self.given - from) * 2);
        // the end of the window before goes over into this one's
        let fade = self.pending.len().min(sound.len()) / 2;
        for i in 0..fade {
            let a = if fade > 1 { i as f32 / (fade - 1) as f32 } else { 0.0 };
            for c in 2 * i..2 * i + 2 { sound[c] = (1.0 - a) * self.pending[c] + a * sound[c]; }
        }
        let count = (sound.len() / 2).min(w.stable().saturating_sub(self.given));
        self.pending = sound.split_off(count * 2);
        self.given += count;
        self.latent.truncate(w.start * Z);
        self.latent.extend_from_slice(latent);
        self.branched = false;
        Ok(sound)
    }
    /// The rest, where the song ends with a window.
    pub fn finish(&mut self) -> Vec<f32> {
        self.given += self.pending.len() / 2;
        std::mem::take(&mut self.pending)
    }
    pub fn fresh(&self) -> bool { self.given == 0 && self.pending.is_empty() }
    /// The first samples of a first window went out before the rest was there.
    pub fn early(&mut self, samples: usize) { self.given = samples; }
}

// ---------------- noise ----------------
/// (torch's: a rational start, two Newton steps. Functions in fp64, rounded once)
fn inverse_erf(y: f32) -> f32 {
    let f = |v: f32, g: fn(f64) -> f64| g(f64::from(v)) as f32;
    let a = y.abs();
    if a >= 1.0 { return f32::INFINITY.copysign(y); }
    let mut x = if a <= 0.7 {
        let z = y * y;
        let n = ((-0.140543331f32 * z + 0.914624893) * z - 1.645349621) * z + 0.886226899;
        let d = (((0.012229801f32 * z - 0.329097515) * z + 1.442710462) * z - 2.118377725) * z + 1.0;
        y * n / d
    } else {
        let z = (-f((1.0 - a) / 2.0, f64::ln)).sqrt();
        let n = ((1.641345311f32 * z + 3.429567803) * z - 1.624906493) * z - 1.970840454;
        let d = (1.637067800f32 * z + 3.543889200) * z + 1.0;
        n.copysign(y) / d
    };
    for _ in 0..2 { x -= (f(x, libm::erf) - y) / ((2.0 / std::f32::consts::PI.sqrt()) * f(-x * x, f64::exp)); }
    x
}

/// Normal numbers as MLX makes them (Threefry 2x32, 20 rounds, over a counter in two halves; the inverse error function): `[rows][128]`. The numbers of a row depend on `rows`.
pub fn noise(rows: usize, seed: u64) -> Vec<f32> {
    let half = (rows * Z / 2) as u32;
    let (hi, lo) = ((seed >> 32) as u32, seed as u32);
    let key = [hi, lo, hi ^ lo ^ 0x1BD1_1BDA];
    let mut v = vec![0f32; 2 * half as usize];
    let upper = 1f32.next_down();
    let normal = |u: u32| {
        let mut x = (u as f32 * 2f32.powi(-32)).min(upper);
        x *= 2.0;
        x -= upper;
        inverse_erf(x) * 2f64.sqrt() as f32
    };
    for i in 0..half {
        let (mut l, mut r) = (i.wrapping_add(hi), i.wrapping_add(half).wrapping_add(lo));
        for k in 0..5 {
            for s in [[13, 15, 26, 6], [17, 29, 16, 24]][k % 2] {
                l = l.wrapping_add(r);
                r = l ^ r.rotate_left(s);
            }
            l = l.wrapping_add(key[(k + 1) % 3]);
            r = r.wrapping_add(key[(k + 2) % 3]).wrapping_add(k as u32 + 1);
        }
        v[i as usize] = normal(l);
        v[(i + half) as usize] = normal(r);
    }
    v
}

// ---------------- the solvers ----------------
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind { Midpoint, Euler, Ab3 }
/// x runs from noise (t = 1) to the sound (0) as a pair (x0, eps) with x_t = (1 - t) x0 + t eps.
#[derive(Clone, Copy, Debug)]
pub struct Solver {
    /// midpoint: two evaluations an interval; ab3: one more than it has
    pub kind: Kind,
    /// intervals
    pub steps: usize,
    pub shift: f32,
    /// where it begins: 1 with noise alone; below that with a latent that is there and so much noise
    pub from: f32,
}
/// An evaluation: where, and what comes of its velocity v. All in the arithmetic of fp32 numbers, each rounded.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Eval {
    /// x_t of the pair (x0, eps), or of the one between
    pub t: f64,
    pub between: bool,
    /// where its interval begins
    pub from: f64,
    /// the pair between (from x_t at `from` straight on with v), or the next (x0, eps)
    pub gives_between: bool,
    /// ab3: weights of this velocity and of the last ones, the newest first
    pub past: Option<[f32; 3]>,
    /// ab3: v is one of the past from here on
    pub keep: bool,
}
impl Solver {
    pub fn evaluations(&self) -> usize { match self.kind { Kind::Midpoint => 2 * self.steps, Kind::Euler => self.steps, Kind::Ab3 => self.steps + 1 } }
    /// t of the ends of the intervals: torch.linspace(1, 0, n + 1), shifted, in fp32.
    fn grid(&self) -> Vec<f64> {
        let n = self.steps;
        let step = -1f32 / n as f32;
        (0..=n).map(|i| {
            let u = if i < n.div_ceil(2) { 1.0 + step * i as f32 } else { 0.0 - step * (n - i) as f32 } * self.from;
            f64::from(self.shift * u / (1.0 + (self.shift - 1.0) * u))
        }).collect()
    }
    pub fn plan(&self) -> Vec<Eval> {
        let t = self.grid();
        let mut out = Vec::new();
        for k in 0..self.steps {
            let (from, to) = (t[k], t[k + 1]);
            let one = Eval { t: from, between: false, from, gives_between: false, past: None, keep: false };
            match self.kind {
                Kind::Euler => out.push(one),
                Kind::Ab3 if k > 0 => {
                    let at: Vec<f64> = (0..=k.min(2)).map(|i| t[k - i]).collect();
                    let mut c = [0f32; 3];
                    for (c, w) in c.iter_mut().zip(bashforth(&at, from, from - (from - to))) { *c = w as f32; }
                    out.push(Eval { past: Some(c), keep: true, ..one });
                }
                _ => {
                    out.push(Eval { gives_between: true, keep: self.kind == Kind::Ab3, ..one });
                    out.push(Eval { t: if self.kind == Kind::Ab3 { from - (from - to) / 2.0 } else { (from + to) / 2.0 }, between: true, ..one });
                }
            }
        }
        out
    }
}
/// Weights of the polynomial through the last velocities over [end, start], newest first (two-point Gauss-Legendre).
fn bashforth(nodes: &[f64], start: f64, end: f64) -> Vec<f64> {
    let (mid, half) = ((start + end) / 2.0, (start - end) / 2.0);
    let at = [mid - half / 3f64.sqrt(), mid + half / 3f64.sqrt()];
    (0..nodes.len()).map(|i| {
        let mut w = 0.0;
        for x in at {
            let mut p = 1.0;
            for j in 0..nodes.len() { if j != i { p *= (x - nodes[j]) / (nodes[i] - nodes[j]); } }
            w += p / 2.0;
        }
        w
    }).collect()
}

/// What a window's latent is behind the solver: the first `locked` known frames stay, the others of them go over into the new ones.
pub fn joined(mut x: Vec<f32>, known: &[f32], locked: usize) -> Vec<f32> {
    let held = locked * Z;
    x[..held].copy_from_slice(&known[..held]);
    let go = known.len() / Z - locked;
    for i in 0..go {
        let a = if go > 1 { i as f32 / (go - 1) as f32 } else { 0.0 };
        for k in held + i * Z..held + (i + 1) * Z { x[k] = known[k] + a * (x[k] - known[k]); }
    }
    x
}

/// A window by a network that is a function here (tests): eval(x_t `[n + rest]`, t) -> v.
pub fn denoise(s: &Solver, known: &[f32], locked: usize, noise: &[f32], rest: &[f32], eval: &mut dyn FnMut(&[f32], f32) -> Vec<f32>) -> Vec<f32> {
    let (n, held) = (noise.len(), locked * Z);
    let (mut x0, mut eps) = (vec![0f32; n], noise.to_vec());
    let (mut state, mut a, mut b) = (vec![0f32; n], x0.clone(), x0.clone());
    let mut past: Vec<Vec<f32>> = Vec::new();
    for e in s.plan() {
        let (f, t) = ((1.0 - e.t) as f32, e.t as f32);
        let (p, q) = if e.between { (&a, &b) } else { (&x0, &eps) };
        let mut x: Vec<f32> = (0..n).map(|i| if i < held { f * known[i] + t * noise[i] } else { f * p[i] + t * q[i] }).collect();
        x.extend_from_slice(rest);
        let v = eval(&x, t);
        let (fr, ft) = ((1.0 - e.from) as f32, e.from as f32);
        if !e.between { for i in 0..n { state[i] = fr * x0[i] + ft * eps[i]; } }
        let w: Vec<f32> = match e.past {
            Some(c) => (0..n).map(|i| past.iter().zip(&c[1..]).fold(c[0] * v[i], |s, (p, c)| s + c * p[i])).collect(),
            None => v[..n].to_vec(),
        };
        if e.keep { past.insert(0, v[..n].to_vec()); past.truncate(2); }
        let (p, q) = if e.gives_between { (&mut a, &mut b) } else { (&mut x0, &mut eps) };
        for i in 0..n { p[i] = state[i] - ft * w[i]; q[i] = state[i] + fr * w[i]; }
    }
    joined(x0, known, locked)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_solver_looks_where_it_has_to() {
        let s = |kind, steps| Solver { kind, steps, shift: 1.0, from: 1.0 };
        for (k, n) in [(Kind::Midpoint, 32), (Kind::Euler, 16), (Kind::Ab3, 17)] {
            let p = s(k, 16).plan();
            assert_eq!((p.len(), s(k, 16).evaluations()), (n, n));
            assert_eq!((p[0].t, p[0].between), (1.0, false));
        }
        assert_eq!(s(Kind::Midpoint, 2).plan().iter().map(|e| e.t).collect::<Vec<_>>(), [1.0, 0.75, 0.5, 0.25]);
        // the weights of an interval's velocities add up to one
        for e in s(Kind::Ab3, 9).plan() { if let Some(c) = e.past { assert!((c.iter().sum::<f32>() - 1.0).abs() < 1e-5, "{c:?}"); } }
    }

    /// A network whose velocity points straight at what is there: any solver is there in the end.
    #[test]
    fn a_straight_flow_ends_where_it_leads() {
        let there: Vec<f32> = (0..4 * Z).map(|i| (i as f32 * 0.37).sin()).collect();
        for kind in [Kind::Midpoint, Kind::Euler, Kind::Ab3] {
            let x = denoise(&Solver { kind, steps: 8, shift: 1.0, from: 1.0 }, &[], 0, &noise(4, 3), &[], &mut |x, t| x.iter().zip(&there).map(|(x, s)| (x - s) / t).collect());
            for (a, b) in x.iter().zip(&there) { assert!((a - b).abs() < 1e-4, "{a} {b}"); }
        }
    }

    #[test]
    fn windows_follow_each_other() {
        let mut l = Timeline::new(16, WINDOW, CONTEXT);
        assert!(l.next(767, false).is_none());
        let w = l.next(768, false).unwrap();
        assert_eq!((w.start, w.end, w.overlap, w.last, w.stable()), (0, 768, 0, false, 512 * SAMPLES));
        let out = l.accept(&w, &vec![0.0; 768 * Z], vec![1.0; 768 * SAMPLES * 2], 0).unwrap();
        assert_eq!((out.len(), l.given(), l.wanted()), (512 * SAMPLES * 2, 512 * SAMPLES, 1280));
        let w = l.next(1000, true).unwrap();
        assert_eq!((w.start, w.end, w.overlap, w.locked(), w.last), (512, 1000, 256, 240, true));
        let from = l.given();
        let out = l.accept(&w, &vec![0.0; 488 * Z], vec![3.0; (1000 * SAMPLES - from) * 2], from).unwrap();
        assert_eq!((out[0], out[256 * SAMPLES * 2 - 1], out[256 * SAMPLES * 2]), (1.0, 3.0, 3.0));
        assert_eq!((l.finish().len(), l.given()), (0, 1000 * SAMPLES));
        // sooner: a first window of 256 frames
        let mut l = Timeline::new(16, CONTEXT, 48);
        assert_eq!(l.wanted(), 256);
        l.branch(vec![0.0; 100 * Z], vec![]);
        assert_eq!((l.wanted(), l.given(), l.fresh()), (612, 100 * SAMPLES, false));
    }
}
