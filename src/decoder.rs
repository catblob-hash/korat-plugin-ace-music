//! The sound decoder of ACE-Music V1 Flash (a relative of EAR_VAE2's): latents of 128 values at 25 frames a second -> 48 kHz stereo, by way of the spectrogram.
//!   two 1x1 layers of 8192 (= 1024 channels x 8 frequency bins); a residual block that makes 2048 channels, half of them a side; then either side by itself through seven blocks (3x3 convolution,
//!   transposed convolution, the shortcut's nearest pixels; a snake in front of each with numbers by frequency bin) to 4 frames a latent frame, 2048 bins, 128 channels; a 7x7 convolution to the real
//!   and imaginary parts; the inverse transform of 4096 every 480 samples.
//!
//! In fp16 between the convolutions, as the makers' GPU path; the sums of the 1x1 layers and the inverse transform in fp32. After acemusic/backend/pytorch/{audio_decoder,audio_decoder_model}.py. A long
//! sound goes through in chunks of 128 frames, 32 of them shared with the next, of which each side keeps the half next to it. The engine's own code does the same with `models/ace_flash_decoder.cpp`.

use std::cell::Cell;
use std::collections::VecDeque;

use korat_plugin::model::{At, Engine, Model, Ops, Plan, Running};
use korat_plugin::{Result, bail, json};
use serde::{Deserialize, Serialize};

use crate::dit::Z;
use crate::ops::{Parts, Picture, Rows, half};
use crate::tower::part;

/// Samples of a latent frame, a side.
pub const SAMPLES: usize = 1920;
pub const RATE: usize = 48_000;
const WIDE: usize = 8192;
const BINS: usize = 8;
const CH: usize = 1024;
const HOP: usize = 480;
const N: usize = 4096;
pub const CHUNK: usize = 128;
const SHARED: usize = 32;
const STRIDES: [[usize; 2]; 8] = [[1, 1], [2, 2], [2, 2], [1, 2], [1, 2], [1, 4], [1, 2], [1, 2]];

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
struct Block { cin: usize, cout: usize, sy: usize, sx: usize, bins: usize }

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Decoder {
    blocks: Vec<Block>,
    /// the last layer's bias
    last: [f32; 2],
    #[serde(skip)]
    inverse: Cell<usize>,
}

pub fn front(has: impl Fn(&str) -> bool) -> Option<&'static str> {
    ["", "vae."].into_iter().find(|p| has(&format!("{p}bottleneck_block.conv2.weight")) && ["transposed_conv", "upsample"].iter().any(|k| has(&format!("{p}decoder_stream.6.{k}.weight"))))
}

/// What one side of an image is on its way through the blocks: behind its snake, and as it is.
type Two = [At; 2];

impl Decoder {
    pub fn load(engine: &Engine, key: &str, path: &str) -> Result<(Decoder, Model)> {
        let m = engine.model(key, |m| {
            let st = engine.tensors(path, &[])?;
            let Some(pre) = front(|n| st.has(n)) else { bail!("{path} does not look like the decoder of ACE-Music V1 Flash") };
            m.file("own", path, &[], &[]);
            let b = format!("{pre}bottleneck_block.");
            let of = |i: usize| if i == 0 { format!("{pre}pre_split_block.") } else { format!("{pre}decoder_stream.{}.", i - 1) };
            // the small tensors, all at once: the snakes (their two numbers), biases that are summed
            let mut small: Vec<String> = Vec::new();
            for s in [format!("{b}act"), format!("{b}act2")].into_iter().chain((0..8).map(|i| format!("{}act", of(i)))) { small.extend([format!("{s}.alpha"), format!("{s}.inverse_beta")]); }
            small.extend([format!("{b}shortcut.bias"), format!("{b}conv2.bias"), format!("{pre}output_conv.bias")]);
            let got = engine.values(&st, &small.iter().map(String::as_str).collect::<Vec<_>>())?;
            let snake = |i: usize| [&got[2 * i][..], &got[2 * i + 1][..]].concat();
            if snake(0).len() != 2 * Z || snake(1).len() != 2 * WIDE || got[20].len() != WIDE || got[21].len() != WIDE || got[22].len() != 2 { bail!("{path}: unexpected first or last layers"); }
            m.data("a1", &snake(0));
            m.data("a2", &snake(1));
            // output 8 c + f of the second layer is channel c of bin f: in the order of the image [T][8][1024]
            let to: Vec<i32> = (0..WIDE).map(|r| (r % BINS * CH + r / BINS) as i32).collect();
            m.chain("w1", "own", &[part(&format!("{b}conv1.weight"), Some(&format!("{b}conv1.bias")))], None);
            let j = json!({"file": "own", "of": [format!("{b}conv2")], "as": "fp16", "rows": m.numbers(&to)});
            m.part("laid", "w2", j);
            m.chain("ws", "own", &[part(&format!("{b}shortcut.weight"), None)], Some(&to));
            let mut bias = vec![0f32; WIDE];
            for (r, n) in to.iter().enumerate() { bias[*n as usize] = got[20][r] + got[21][r]; }
            m.data("ws.b", &bias);
            let s = snake(2);
            if s.len() != 2 * BINS { bail!("{path}: a first block of {} bins", s.len() / 2); }
            m.data("a3", &(0..2 * WIDE).map(|n| s[n / WIDE * BINS + n % WIDE / CH]).collect::<Vec<_>>());
            let (mut blocks, mut host) = (Vec::new(), Vec::new());
            for (i, [sy, sx]) in STRIDES.into_iter().enumerate() {
                let (p, s) = (of(i), snake(2 + i));
                let bins = s.len() / 2;
                m.picture(&format!("{i}.proj"), "own", &format!("{p}projection"), None, 1);
                m.picture(&format!("{i}.conv"), "own", &format!("{p}conv1"), None, bins);
                m.picture(&format!("{i}.up"), "own", &format!("{p}transposed_conv"), Some([sy, sx]), bins);
                m.data(&format!("{i}.snake"), &s);
                let w = st.shape(&format!("{p}projection.weight"))?;
                blocks.push(Block { cout: w[0], cin: w[1], sy, sx, bins });
                host.extend(s);
            }
            for i in 0..7 {
                let (a, c) = (blocks[i], blocks[i + 1]);
                if a.bins * a.sx != c.bins || a.cout != if i > 0 { 1 } else { 2 } * c.cin { bail!("{path}: blocks {i} and {} do not fit", i + 1); }
            }
            // (over time alone, what tap x adds to channel o as output 2 x + o: `spec_fold` sums them. Two channels in one step would be 16 of the product's, seven times the work)
            m.part("images", "out", json!({"file": "own", "of": format!("{pre}output_conv"), "apart": true}));
            let turn = |k: usize| 2.0 * std::f64::consts::PI * k as f64 / N as f64;
            m.data("turns", &(0..N).flat_map(|k| [turn(k).cos() as f32, turn(k).sin() as f32]).collect::<Vec<_>>());
            m.data("window", &hann().iter().map(|w| w / N as f32).collect::<Vec<_>>());
            let d = Decoder { blocks, last: [got[22][0], got[22][1]], inverse: Cell::new(0) };
            m.host(serde_json::to_value(&d)?, &host);
            Ok(())
        })?;
        Ok((serde_json::from_value(m.about.clone())?, m))
    }

    /// The 1x1 layers: the first block's input behind its snake, and as it is.
    fn first(p: &mut Plan, z: &[f32]) -> Two {
        let t = z.len() / Z;
        let x = p.input(z);
        let (h, g, g2, o) = (p.buffer(t * Z), p.buffer(t * WIDE), p.buffer(half(t * WIDE)), p.buffer(t * WIDE));
        p.snake_rows(&x, None, "a1", None, &h, [t, Z], false);
        p.product(&h, "w1", true, &g, [t, WIDE, Z], false);
        p.snake_rows(&g, None, "a2", None, &g2, [t, WIDE], true);
        p.op("linear_half", &[("x", (&g2).into()), ("w", "w2".into()), ("y", (&o).into()), ("rows", t.into())]);
        let r = p.buffer(t * WIDE);
        p.product(&x, "ws", true, &r, [t, WIDE, Z], false);
        let to = [p.buffer(half(t * WIDE)), p.buffer(half(t * WIDE))];
        p.snake_rows(&o, Some(&r), "a3", Some(&to[1]), &to[0], [t, WIDE], true);
        to
    }

    /// Block i over an image `[t][bins][apart]`. bins: fewer than the block has, the lowest, where the picture has no others.
    #[allow(clippy::too_many_arguments)]
    fn run(&self, p: &mut Plan, m: &Model, i: usize, [act, raw]: &Two, t: usize, apart: usize, bins: Option<usize>) -> Two {
        let b = self.blocks[i];
        let w = bins.unwrap_or(b.bins);
        // a snake's numbers by bin, for a picture of fewer bins
        let snake = |p: &mut Plan, i: usize, n: usize| -> Option<At> {
            let c = self.blocks.get(i)?;
            if n == c.bins { return Some(format!("{i}.snake").as_str().into()); }
            let at: usize = self.blocks[..i].iter().map(|b| 2 * b.bins).sum();
            Some(p.input(&[&m.host[at..at + n], &m.host[at + c.bins..at + c.bins + n]].concat()))
        };
        let (own, next) = (snake(p, i, w), snake(p, i + 1, w * b.sx));
        let (grid, large) = (half(t * w * b.cout), half(t * b.sy * w * b.sx * b.cout));
        let (cut, mid) = (p.buffer(grid), p.buffer(grid));
        let of = Picture { t, bins: w, apart, ..Picture::default() };
        p.picture(raw.clone(), &format!("{i}.proj"), false, Picture { raw: Some(cut.clone()), ..of.clone() });
        p.picture(act.clone(), &format!("{i}.conv"), false, Picture { y: Some(mid.clone()), snake: own, top: 1, left: 1, ..of.clone() });
        let r = p.buffer(large);
        let a = if next.is_some() { p.buffer(large) } else { r.clone() };
        p.picture(mid, &format!("{i}.up"), true, Picture { apart: b.cout, resid: Some(cut), y: next.is_some().then(|| a.clone()), snake: next, raw: Some(r.clone()), ..of });
        [a, r]
    }

    /// The real and imaginary parts of the bins `[t][bins][2]` in fp16.
    fn last(&self, p: &mut Plan, x: &At, t: usize, bins: usize) -> At {
        let (a, y) = (p.buffer(half(t * bins * 16)), p.buffer(t * bins));
        p.picture(x.clone(), "out", false, Picture { t, bins, top: 3, raw: Some(a.clone()), ..Picture::default() });
        p.op("spec_fold", &[("p", (&a).into()), ("y", (&y).into()), ("b0", self.last[0].into()), ("b1", self.last[1].into()), ("t", t.into()), ("bins", bins.into())]);
        y
    }

    /// The network and its transform over all of z `[frames][128]` at once: samples from .. to of its sound `[frames * 1920][2]`.
    pub fn chunk(&self, engine: &Engine, m: &Model, z: &[f32], [from, to]: [usize; 2]) -> Result<Running> {
        let frames = z.len() / Z;
        let (f, n) = (4 * frames, frames * SAMPLES);
        let mut p = Plan::new();
        let kept = At::from(format!("inverse{n}").as_str());
        let of = if self.inverse.get() == n { kept } else {
            let v = p.input(&inverse(f, n));
            if self.inverse.get() == 0 {
                self.inverse.set(n);
                let k = p.kept(&format!("inverse{n}"), n);
                p.copy(&v, &k, n);
            }
            v
        };
        let first = Decoder::first(&mut p, z);
        let both = self.run(&mut p, m, 0, &first, frames, self.blocks[0].cin, None);
        let mut sides = Vec::new();
        for s in 0..2 {
            // (both sides lie next to each other in the first block's image)
            let c = self.blocks[1].cin;
            let mut t = frames;
            let mut x = both.clone().map(|a| a.at(half(s * c)));
            for i in 1..8 {
                x = self.run(&mut p, m, i, &x, t, if i == 1 { 2 * c } else { self.blocks[i].cin }, None);
                t *= self.blocks[i].sy;
            }
            sides.push(self.last(&mut p, &x[1], t, N / 2));
        }
        let (y, out) = (p.buffer(f * N * 2), p.buffer(2 * n));
        p.op("spec_ifft", &[("l", (&sides[0]).into()), ("r", (&sides[1]).into()), ("turns", At::from("turns").into()), ("window", At::from("window").into()), ("y", (&y).into()), ("t", f.into())]);
        p.op("overlap_add", &[("y", (&y).into()), ("inv", of.into()), ("out", (&out).into()), ("t", f.into()), ("hop", HOP.into()), ("n", n.into())]);
        p.read(&out.at(2 * from), 2 * (to - from));
        engine.start(m, p)
    }

    /// Samples [from, frames * 1920) of z `[frames][128]`, in consecutive pieces `[n][2]`: a sample belongs to one chunk whatever `from` is. The next chunk is under way while one is given out.
    pub fn pieces(&self, engine: &Engine, m: &Model, z: &[f32], from: usize, piece: &mut dyn FnMut(Vec<f32>) -> Result) -> Result {
        let frames = z.len() / Z;
        let last = frames.saturating_sub(CHUNK);
        let (mut at, mut s, mut over) = (from, 0, false);
        let mut sent: VecDeque<Running> = VecDeque::new();
        loop {
            while !over && sent.len() < 2 {
                let e = frames.min(s + CHUNK);
                // what this chunk may say for good
                let end = if s == last { e } else { e - SHARED / 2 } * SAMPLES;
                if end > at {
                    sent.push_back(self.chunk(engine, m, &z[s * Z..e * Z], [at - s * SAMPLES, end - s * SAMPLES])?);
                    at = end;
                }
                over = s == last;
                s = last.min(s + CHUNK - SHARED);
            }
            let Some(r) = sent.pop_front() else { return Ok(()) };
            piece(engine.end(r)?.remove(0))?;
        }
    }

    /// The middle of both sides below 375 Hz, about, `[frames * 1920]`. Every block sees its lowest bins alone (0.3 % off by the MS2 encoder's author, whose network was trained with it).
    pub fn low(&self, engine: &Engine, m: &Model, z: &[f32]) -> Result<Vec<f32>> {
        const OF: [usize; 7] = [8, 12, 12, 12, 12, 16, 24];
        const LAST: usize = 32;
        let frames = z.len() / Z;
        let (f, n) = (4 * frames, frames * SAMPLES);
        let mut p = Plan::new();
        let first = Decoder::first(&mut p, z);
        let both = self.run(&mut p, m, 0, &first, frames, self.blocks[0].cin, None);
        let mut wide = 0;
        for s in 0..2 {
            let c = self.blocks[1].cin;
            let mut t = frames;
            let mut x = both.clone().map(|a| a.at(half(s * c)));
            for i in 1..8 {
                let (b, bins) = (self.blocks[i], OF[i - 1]);
                if i > 1 {
                    // the lowest bins of what the block before gave
                    let at = p.input(&(0..t).flat_map(|y| (0..bins).map(move |x| (y * wide + x) as i32)).collect::<Vec<_>>());
                    x = x.map(|a| {
                        let c = p.buffer(half(t * bins * b.cin));
                        p.take_rows(&a, &at, &c, t * bins, half(b.cin), t * wide);
                        c
                    });
                }
                x = self.run(&mut p, m, i, &x, t, if i == 1 { 2 * c } else { b.cin }, Some(bins));
                wide = bins * b.sx;
                t *= b.sy;
            }
            let y = self.last(&mut p, &x[1], t, wide);
            p.read(&y, t * wide);
        }
        let mut mid = vec![0f64; f * LAST * 2];
        for side in engine.run(m, p)? {
            for y in 0..f {
                for k in 0..LAST {
                    let v = side[y * wide + k].to_bits();
                    for (q, h) in [v as u16, (v >> 16) as u16].into_iter().enumerate() { mid[(y * LAST + k) * 2 + q] += 0.5 * unhalf(h); }
                }
            }
        }
        let turn: Vec<(f64, f64)> = (0..N).map(|k| turn(k, N)).collect();
        let win = hann();
        let (mut y, mut e) = (vec![0f64; n], vec![0f64; n]);
        for t in 0..=f {
            for j in 0..N {
                let Some(at) = (t * HOP + j).checked_sub(N / 2).filter(|a| *a < n) else { continue };
                let w = f64::from(win[j]);
                e[at] += w * w;
                // (one more frame of zeros counts among the windows here, unlike in a chunk)
                if t == f { continue; }
                let v = &mid[t * LAST * 2..];
                let mut x = v[0];
                for k in 1..LAST { let (c, s) = turn[k * j % N]; x += 2.0 * (v[2 * k] * c - v[2 * k + 1] * s); }
                y[at] += x / N as f64 * w;
            }
        }
        Ok(y.iter().zip(&e).map(|(y, e)| (y / e) as f32).collect())
    }
}

/// cos and sin of 2 pi k / n (n: a multiple of 8) by sums and products alone. What a C library gives differs in the last place from one to the next (the sandbox has its own), and sums of such products
/// in fp64 carry that into the fp32 numbers they end as.
pub fn turn(k: usize, n: usize) -> (f64, f64) {
    let (q, r) = (k % n / (n / 4), k % (n / 4));
    let e = if r > n / 8 { n / 4 - r } else { r };
    let x = 2.0 * std::f64::consts::PI * e as f64 / n as f64;
    let y = x * x;
    let (mut c, mut s) = (1.0, 1.0);
    for i in (1..10u32).rev() {
        c = 1.0 - c * y / f64::from((2 * i - 1) * (2 * i));
        s = 1.0 - s * y / f64::from(2 * i * (2 * i + 1));
    }
    s *= x;
    if e != r { (c, s) = (s, c); }
    match q { 0 => (c, s), 1 => (-s, c), 2 => (-c, -s), _ => (s, -c) }
}
fn hann() -> Vec<f32> { (0..N).map(|k| (0.5 - 0.5 * (2.0 * std::f64::consts::PI * k as f64 / N as f64).cos()) as f32).collect() }
/// One over the sum of the squared windows of f frames, `[n]`.
fn inverse(f: usize, n: usize) -> Vec<f32> {
    let win = hann();
    let mut e = vec![0f64; n];
    for t in 0..f { for (j, w) in win.iter().enumerate() { if let Some(at) = (t * HOP + j).checked_sub(N / 2).filter(|a| *a < n) { e[at] += f64::from(*w) * f64::from(*w); } } }
    e.iter().map(|e| (1.0 / e) as f32).collect()
}
/// A 16-bit number (fp16).
fn unhalf(h: u16) -> f64 {
    let (e, m) = (i32::from(h >> 10 & 31), f64::from(h & 1023));
    let v = match e { 0 => m * 2f64.powi(-24), 31 => if m == 0.0 { f64::INFINITY } else { f64::NAN }, _ => (1024.0 + m) * 2f64.powi(e - 25) };
    if h >> 15 > 0 { -v } else { v }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_turn_is_one() {
        for n in [2048, 4096, 16384] {
            for k in 0..n {
                let (a, (c, s)) = (2.0 * std::f64::consts::PI * k as f64 / n as f64, turn(k, n));
                assert!((c - a.cos()).abs() < 1e-15 && (s - a.sin()).abs() < 1e-15, "{k} of {n}");
            }
        }
    }
}
