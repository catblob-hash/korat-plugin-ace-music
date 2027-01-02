//! The MS2 latent encoder for ACE-Music V1 Flash (mcnameface's, another author's than the model): 48 kHz stereo -> the decoder's latents, 128 values at 25 frames a second:
//!   middle and side as spectra of 4096 every 480 samples; three views of them (values and turns of 4 neighbouring bins with what lies between the sides; the lowest 64 bins; magnitudes) go through a
//!   pyramid of four strided convolutions with a residual unit each, joined to one row of 640 a frame; twelve gated blocks with a depthwise convolution over time; a head.
//!   Then the bass: the latent's own sound below 375 Hz (the decoder on its lowest bins, [`Decoder::low`]) against the input's, by a small network that moves 16 directions of the latent.
//! A song goes through in windows of 96 frames with 16 more to either side. After acemusic/backend/pytorch/latent_encoder.py; the engine's own code does the same with `models/ace_flash_encoder.cpp`.

use korat_plugin::model::{At, Engine, Model, Ops, Plan};
use korat_plugin::{Result, bail, json};
use serde::{Deserialize, Serialize};

use crate::decoder::{Decoder, SAMPLES, turn};
use crate::dit::Z;
use crate::ops::Rows;

const D: usize = 640;
const HOP: usize = 480;
const EPS: f32 = 1e-4;
const WINDOW: usize = 96;
const CONTEXT: usize = 16;
/// Of the pyramid: channels in and out, taps and strides over times and bins.
const PYRAMID: [(&str, [usize; 6]); 4] = [("joint.0", [48, 96, 3, 6, 1, 4]), ("joint.1", [96, 192, 3, 6, 1, 4]), ("fuse.0", [192, 192, 4, 4, 2, 2]), ("fuse.1", [192, 256, 4, 4, 2, 2])];
const BLOCKS: usize = 12;

type C = (f32, f32);
/// (functions in fp64, rounded once)
fn size(v: C) -> f32 { (f64::from(v.0) * f64::from(v.0) + f64::from(v.1) * f64::from(v.1)).sqrt() as f32 }
fn power(x: f32, p: f32) -> f32 { f64::from(x).powf(f64::from(p)) as f32 }
fn squeezed(v: C, p: f32) -> C { let d = power(size(v) + EPS, p); (v.0 / d, v.1 / d) }
fn against(a: C, b: C) -> C { (a.0 * b.0 - a.1 * -b.1, a.0 * -b.1 + a.1 * b.0) }
fn silu(x: f32) -> f32 { x / (1.0 + f64::from(-x).exp() as f32) }

/// The spectrum of a real signal: columns c = 0 .. cols - 1, each the bins 0 .. bins - 1 of n samples around c hop (zeros beyond the ends) under a Hann window: `[cols][bins]`.
fn stft(x: &[f32], n: usize, hop: usize, cols: usize, bins: usize) -> Vec<C> {
    let lg = n.trailing_zeros();
    let turns: Vec<(f64, f64)> = (0..n / 2).map(|k| { let (c, s) = turn(k, n); (c, -s) }).collect();
    let win: Vec<f64> = (0..n).map(|k| 0.5 - 0.5 * turn(k, n).0).collect();
    let rev: Vec<usize> = (0..n as u32).map(|k| (k.reverse_bits() >> (32 - lg)) as usize).collect();
    let mut y = vec![(0f32, 0f32); cols * bins];
    let mut v = vec![(0f64, 0f64); n];
    for p in 0..cols.div_ceil(2) {
        // two columns in one transform
        for k in 0..n {
            let at = |c: usize| (c * hop + k).checked_sub(n / 2).filter(|i| c < cols && *i < x.len()).map_or(0.0, |i| f64::from(x[i]) * win[k]);
            v[rev[k]] = (at(2 * p), at(2 * p + 1));
        }
        let mut h = 1;
        while h < n {
            for s in (0..n).step_by(2 * h) {
                let (a, b) = v[s..s + 2 * h].split_at_mut(h);
                for j in 0..h {
                    let (u, q, w) = (a[j], b[j], turns[j * (n / 2 / h)]);
                    let t = (q.0 * w.0 - q.1 * w.1, q.0 * w.1 + q.1 * w.0);
                    a[j] = (u.0 + t.0, u.1 + t.1);
                    b[j] = (u.0 - t.0, u.1 - t.1);
                }
            }
            h *= 2;
        }
        for k in 0..bins {
            let (f, g) = (v[k], v[(n - k) % n]);
            let g = (g.0, -g.1);
            y[2 * p * bins + k] = ((0.5 * (f.0 + g.0)) as f32, (0.5 * (f.1 + g.1)) as f32);
            if 2 * p + 1 < cols {
                let d = (f.0 - g.0, f.1 - g.1);
                y[(2 * p + 1) * bins + k] = ((0.5 * d.1) as f32, (-0.5 * d.0) as f32);
            }
        }
    }
    y
}
/// Unit phasors' advance from one column to the next (the first: 0): what `[cols][bins]` columns v / (|v| + eps) turn by.
fn advance(v: &[C], bins: usize, eps: f32) -> Vec<C> {
    let u: Vec<C> = v.iter().map(|v| { let d = size(*v) + eps; (v.0 / d, v.1 / d) }).collect();
    (0..v.len()).map(|i| if i < bins { (0.0, 0.0) } else { against(u[i], u[i - bins]) }).collect()
}

/// A norm's weight and shift; of the depthwise convolutions of the gated blocks theirs.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
struct Part { w: usize, b: usize, n: usize }
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Encoder { norms: Vec<Part>, convs: Vec<Part>, mean: usize, std: usize, sub: usize, dirs: usize }

fn norm(x: &mut [f32], w: &[f32], b: &[f32]) {
    let k = w.len();
    for v in x.chunks_exact_mut(k) {
        let mut s = 0f64;
        v.iter().for_each(|v| s += f64::from(*v));
        s /= k as f64;
        let mut q = 0f64;
        v.iter().for_each(|v| q += (f64::from(*v) - s) * (f64::from(*v) - s));
        let r = (1.0 / (q / k as f64 + 1e-5).sqrt()) as f32;
        for ((v, w), b) in v.iter_mut().zip(w).zip(b) { *v = (f64::from(*v) - s) as f32 * r * w + b; }
    }
}

impl Encoder {
    pub fn is_one(has: impl Fn(&str) -> bool) -> bool { ["bass_patch.0.weight", "subspace", "wide.1.weight"].iter().all(|k| has(k)) }

    pub fn load(engine: &Engine, key: &str, path: &str) -> Result<(Encoder, Model)> {
        let m = engine.model(key, |m| {
            let st = engine.tensors(path, &[])?;
            if !Encoder::is_one(|n| st.has(n)) { bail!("{path}: another file than the MS2 encoder's"); }
            m.file("own", path, &[], &[]);
            for (i, (n, _)) in PYRAMID.iter().enumerate() {
                m.part("patches", &format!("d{i}"), json!({"file": "own", "of": format!("{n}.down")}));
                m.part("filters", &format!("d{i}.w3"), json!({"file": "own", "of": format!("{n}.local.2")}));
                for (to, of) in [("g1", "0"), ("g2", "3"), ("w1", "5")] { for (to, of) in [(format!("d{i}.{to}"), format!("{n}.local.{of}.weight")), (format!("d{i}.{to}.b"), format!("{n}.local.{of}.bias"))] { m.vector(&to, "own", &of, 0); } }
            }
            let blocks: Vec<String> = (0..BLOCKS).map(|i| if i < 6 { format!("seq.{i}.") } else { format!("seq2.{}.", i - 6) }).collect();
            let hosted = [("proj", "proj.1"), ("low", "low"), ("wide", "wide.1"), ("head", "head.1")].map(|(a, b)| (a.to_owned(), b.to_owned(), 1));
            let more = blocks.iter().enumerate().flat_map(|(i, b)| [(format!("e{i}"), format!("{b}expand"), 1), (format!("o{i}"), format!("{b}out"), 1)]);
            for (name, of, taps) in hosted.into_iter().chain(more).chain((0..3).map(|i| (format!("p{i}"), format!("bass_patch.{}", 2 * i), if i < 2 { 3 } else { 1 }))) { m.part("hosted", &name, json!({"file": "own", "of": of, "taps": taps})); }
            let mut names: Vec<String> = Vec::new();
            for n in ["proj.0", "wide.0", "head.0"].into_iter().map(str::to_owned).chain(blocks.iter().map(|b| format!("{b}pre"))).chain(blocks.iter().map(|b| format!("{b}conv"))) { names.extend([format!("{n}.weight"), format!("{n}.bias")]); }
            names.extend(["mean", "std", "subspace"].map(str::to_owned));
            let got = engine.values(&st, &names.iter().map(String::as_str).collect::<Vec<_>>())?;
            let mut at = Vec::new();
            let mut all: Vec<f32> = Vec::new();
            for v in &got { at.push(all.len()); all.extend(v); }
            let part = |i: usize| Part { w: at[2 * i], b: at[2 * i + 1], n: got[2 * i + 1].len() };
            let e = Encoder { norms: (0..3 + BLOCKS).map(part).collect(), convs: (3 + BLOCKS..3 + 2 * BLOCKS).map(part).collect(), mean: at[at.len() - 3], std: at[at.len() - 2], sub: at[at.len() - 1], dirs: got[got.len() - 1].len() / Z };
            if e.norms[0].n != 2048 || e.norms[1].n != 8192 || e.norms[2..].iter().any(|n| n.n != D) || e.convs.iter().any(|c| c.n != 2 * D) || e.dirs == 0 { bail!("{path}: another file than the MS2 encoder's"); }
            m.host(serde_json::to_value(&e)?, &all);
            Ok(())
        })?;
        Ok((serde_json::from_value(m.about.clone())?, m))
    }
    fn of<'a>(m: &'a Model, p: &Part, taps: usize) -> (&'a [f32], &'a [f32]) { (&m.host[p.w..p.w + p.n * taps], &m.host[p.b..p.b + p.n]) }
    /// Rows through matrices of the host's, one behind the other.
    fn times(engine: &Engine, m: &Model, x: &[f32], rows: usize, of: &[(&str, usize, usize)]) -> Result<Vec<f32>> {
        let mut p = Plan::new();
        let mut at = p.input(x);
        for (w, n, act) in of {
            let y = p.buffer(rows * n);
            p.op("host_rows", &[("x", (&at).into()), ("w", (*w).into()), ("y", (&y).into()), ("rows", rows.into()), ("act", (*act).into())]);
            at = y;
        }
        p.read(&at, rows * of.last().map_or(0, |o| o.1));
        Ok(engine.run(m, p)?.remove(0))
    }

    fn trunk(&self, engine: &Engine, m: &Model, mid: &[f32], side: &[f32], t: usize) -> Result<Vec<f32>> {
        const B: usize = 2048;
        let f = 4 * t;
        let (sm, ss) = (stft(mid, 4096, HOP, f, B), stft(side, 4096, HOP, f, B));
        let (am, as_) = (advance(&sm, B, EPS), advance(&ss, B, EPS));
        // a pixel: 4 neighbouring bins of 12 values
        let mut planes: Vec<f32> = Vec::with_capacity(f * B * 12);
        let mut low = vec![0f32; t * 512];
        let sizes = |v: &[C]| v.iter().map(|v| size(*v)).collect::<Vec<_>>();
        let (zm, zs) = (sizes(&sm), sizes(&ss));
        for i in 0..f * B {
            let (p, q) = (power(zm[i] + EPS, 0.7), power(zs[i] + EPS, 0.7));
            let (cm, cs) = ((sm[i].0 / p, sm[i].1 / p), (ss[i].0 / q, ss[i].1 / q));
            let (a, b) = (zm[i], zs[i]);
            let (u, w) = ((ss[i].0 / (b + EPS), ss[i].1 / (b + EPS)), (sm[i].0 / (a + EPS), sm[i].1 / (a + EPS)));
            let x = against(u, w);
            planes.extend([cm.0, cm.1, am[i].0, am[i].1, cs.0, cs.1, as_[i].0, as_[i].1, x.0, x.1, f64::from((b + EPS) / (a + EPS)).ln() as f32 / 4.0, b / (a + b + EPS)]);
            let (row, k) = (i / B, i % B);
            if k < 64 { (low[row * 128 + 2 * k], low[row * 128 + 2 * k + 1]) = cm; }
        }
        let mut wide = vec![0f32; t * 8192];
        for r in 0..t {
            for (c, z) in [&zm, &zs].into_iter().enumerate() {
                for h in 0..4 {
                    let v = &z[(r * 4 + h) * B..];
                    for k in 0..1024 { wide[r * 8192 + (c * 4 + h) * 1024 + k] = 0.5 * (power(v[2 * k] + EPS, 0.3) + power(v[2 * k + 1] + EPS, 0.3)); }
                }
            }
        }
        // ---- the pyramid
        let mut p = Plan::new();
        let (mut h, mut w) = (f, 512);
        // (a pixel of zeros behind each picture: what a patch has outside of it)
        let mut x = p.buffer((h * w + 1) * 48);
        let given = p.input(&planes);
        p.copy(&given, &x, planes.len());
        for (i, (_, [cin, c, kt, kf, st, sf])) in PYRAMID.iter().enumerate() {
            let (ho, wo, taps) = ((h + 2 - kt) / st + 1, (w + 2 - kf) / sf + 1, kt * kf);
            let n = ho * wo;
            let mut at: Vec<i32> = Vec::with_capacity(n * taps);
            for r in 0..ho { for q in 0..wo { for a in 0..*kt { for b in 0..*kf {
                let (y, z) = ((r * st + a).wrapping_sub(1), (q * sf + b).wrapping_sub(1));
                at.push(if y < h && z < w { y * w + z } else { h * w } as i32);
            } } } }
            let at = p.input(&at);
            let (g, y, a, b, z) = (p.buffer(n * taps * cin), p.buffer(n * c), p.buffer(n * c), p.buffer(n * c), p.buffer((n + 1) * c));
            p.take_rows(&x, &at, &g, n * taps, *cin, h * w + 1);
            let part = |k: &str| format!("d{i}{k}");
            p.product(&g, &part(""), true, &y, [n, *c, taps * cin], false);
            let groups = |p: &mut Plan, k: &str, x: &At, y: &At| p.op("group_norm", &[("x", x.into()), ("w", At::from(part(k).as_str()).into()), ("b", At::from(part(&format!("{k}.b")).as_str()).into()), ("y", y.into()), ("pixels", n.into()), ("channels", (*c).into()), ("groups", 8usize.into()), ("eps", 1e-5f32.into()), ("silu", true.into())]);
            groups(&mut p, ".g1", &y, &a);
            p.op("conv_full", &[("x", (&a).into()), ("w", At::from(part(".w3").as_str()).into()), ("b", At::from(part(".w3.b").as_str()).into()), ("y", (&b).into()), ("t", ho.into()), ("bins", wo.into()), ("in", (*c).into()), ("out", (*c).into())]);
            groups(&mut p, ".g2", &b, &a);
            p.copy(&y, &z, n * c);
            p.product(&a, &part(".w1"), true, &z, [n, *c, *c], true);
            (x, h, w) = (z, ho, wo);
        }
        if h != t || w != 8 { bail!("the encoder's pyramid ends with {h} x {w}"); }
        p.read(&x, t * 8 * 256);
        // (what the host does with the other two views meanwhile)
        let going = engine.start(m, p)?;
        let l = Self::times(engine, m, &low, t, &[("low", D, 0)]);
        let (nw, nb) = Self::of(m, &self.norms[1], 1);
        norm(&mut wide, nw, nb);
        let wide = Self::times(engine, m, &wide, t, &[("wide", D, 0)]);
        let v = engine.end(going)?.remove(0);
        let mut h: Vec<f32> = vec![0.0; t * 2048];
        for r in 0..t { for f in 0..8 { for c in 0..256 { h[r * 2048 + c * 8 + f] = v[(r * 8 + f) * 256 + c]; } } }
        let (nw, nb) = Self::of(m, &self.norms[0], 1);
        norm(&mut h, nw, nb);
        let mut h = Self::times(engine, m, &h, t, &[("proj", D, 0)])?;
        for ((h, l), w) in h.iter_mut().zip(l?).zip(wide?) { *h += l + w; }
        // ---- the gated blocks
        for i in 0..BLOCKS {
            let mut v = h.clone();
            let (nw, nb) = Self::of(m, &self.norms[3 + i], 1);
            norm(&mut v, nw, nb);
            let e = Self::times(engine, m, &v, t, &[(&format!("e{i}"), 4 * D, 0)])?;
            let ((cw, cb), dil) = (Self::of(m, &self.convs[i], 5), 1i64 << (i % 3));
            let mut g = vec![0f32; t * 2 * D];
            for r in 0..t {
                let own: Vec<(usize, &[f32])> = (0..5).filter_map(|k| usize::try_from(r as i64 + (k as i64 - 2) * dil).ok().filter(|a| *a < t).map(|a| (k, &e[a * 4 * D..a * 4 * D + 2 * D]))).collect();
                for c in 0..2 * D {
                    let mut y = cb[c];
                    for (k, e) in &own { y += cw[c * 5 + k] * e[c]; }
                    g[r * 2 * D + c] = silu(y) * e[r * 4 * D + 2 * D + c];
                }
            }
            let o = Self::times(engine, m, &g, t, &[(&format!("o{i}"), D, 0)])?;
            h.iter_mut().zip(o).for_each(|(h, o)| *h += o);
        }
        let (nw, nb) = Self::of(m, &self.norms[2], 1);
        norm(&mut h, nw, nb);
        let mut z = Self::times(engine, m, &h, t, &[("head", Z, 0)])?;
        for (i, z) in z.iter_mut().enumerate() { *z = m.host[self.mean + i % Z] + m.host[self.std + i % Z] * *z; }
        Ok(z)
    }

    /// What the bass network adds along the latent's directions.
    fn bass(&self, engine: &Engine, m: &Model, mid: &[f32], z: &[f32], low: &[f32], t: usize) -> Result<Vec<f32>> {
        let (mean, std) = (&m.host[self.mean..self.mean + Z], &m.host[self.std..self.std + Z]);
        let mut x = vec![0f32; t * 960];
        for r in 0..t { for c in 0..Z { x[r * 960 + c] = (z[r * Z + c] - mean[c]) / std[c]; } }
        let mut put = |r: usize, at: usize, v: C| (x[r * 960 + at], x[r * 960 + at + 1]) = v;
        let (s, a, f, p) = (stft(mid, 4096, HOP, 4 * t, 16), stft(mid, 16384, SAMPLES, t, 32), stft(mid, 2048, 120, 16 * t, 7), stft(low, 4096, HOP, 4 * t, 16));
        let (sa, sf) = (advance(&a, 32, 2.0), advance(&f, 7, 1e-3));
        for r in 0..t {
            for h in 0..4 {
                for k in 0..16 {
                    let (u, v) = (s[(r * 4 + h) * 16 + k], p[(r * 4 + h) * 16 + k]);
                    put(r, 128 + (h * 16 + k) * 2, squeezed(u, 0.7));
                    let d = power(1.0 + size(u) + size(v), 0.65);
                    put(r, 832 + (h * 16 + k) * 2, (2.0 * (u.0 - v.0) / d, 2.0 * (u.1 - v.1) / d));
                }
            }
            for k in 0..32 {
                put(r, 256 + 2 * k, squeezed(a[r * 32 + k], 0.7));
                put(r, 320 + 2 * k, (3.0 * sa[r * 32 + k].0, 3.0 * sa[r * 32 + k].1));
            }
            for h in 0..16 {
                for k in 0..7 {
                    let i = (r * 16 + h) * 7 + k;
                    put(r, 384 + (h * 14 + k) * 2, squeezed(f[i], 0.7));
                    put(r, 384 + (h * 14 + 7 + k) * 2, sf[i]);
                }
            }
        }
        let mut c = 960;
        for (i, out) in [256, 256, 128].into_iter().enumerate() {
            if i < 2 {
                let mut w = vec![0f32; t * 3 * c];
                for r in 0..t { for j in 0..3 { if let Some(q) = (r + j).checked_sub(1).filter(|q| *q < t) { w[(r * 3 + j) * c..(r * 3 + j + 1) * c].copy_from_slice(&x[q * c..(q + 1) * c]); } } }
                x = w;
            }
            x = Self::times(engine, m, &x, t, &[(&format!("p{i}"), out, if i < 2 { 2 } else { 0 })])?;
            c = out;
        }
        let sub = &m.host[self.sub..];
        let mut d = vec![0f32; t * Z];
        for r in 0..t {
            for q in 0..self.dirs {
                let mut v = 0f64;
                for c in 0..Z { v += f64::from(x[r * Z + c]) * f64::from(std[c]) * f64::from(sub[c * self.dirs + q]); }
                for c in 0..Z { d[r * Z + c] += v as f32 * sub[c * self.dirs + q]; }
            }
        }
        Ok(d)
    }

    /// `[frames * 1920][2]` at once.
    pub fn window(&self, engine: &Engine, m: &Model, dec: (&Decoder, &Model), x: &[f32]) -> Result<Vec<f32>> {
        let t = x.len() / 2 / SAMPLES;
        let (mid, side): (Vec<f32>, Vec<f32>) = x.chunks_exact(2).map(|x| ((x[0] + x[1]) * 0.5, (x[0] - x[1]) * 0.5)).unzip();
        let mut z = self.trunk(engine, m, &mid, &side, t)?;
        let low = dec.0.low(engine, dec.1, &z)?;
        let d = self.bass(engine, m, &mid, &z, &low, t)?;
        z.iter_mut().zip(d).for_each(|(z, d)| *z += d);
        Ok(z)
    }
    /// A sound `[n][2]` -> `[ceil(n / 1920)][128]`.
    pub fn encode(&self, engine: &Engine, m: &Model, dec: (&Decoder, &Model), sound: &[f32]) -> Result<Vec<f32>> {
        const F: usize = SAMPLES * 2;
        let mut x = sound.to_vec();
        x.resize(x.len().next_multiple_of(F), 0.0);
        let t = x.len() / F;
        let mut out = Vec::with_capacity(t * Z);
        for s in (0..t).step_by(WINDOW) {
            let (a, e, n) = (s.saturating_sub(CONTEXT), t.min(s + WINDOW + CONTEXT), WINDOW.min(t - s));
            let z = self.window(engine, m, dec, &x[a * F..e * F])?;
            out.extend_from_slice(&z[(s - a) * Z..(s - a + n) * Z]);
        }
        Ok(out)
    }
}
