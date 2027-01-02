//! The planner as a listener: which music tokens a sound has (HoppouAI's "LM audio tokenizer": LoRA weights over the planner in bf16, two rounds of the loop; acemusic/backend/pytorch/
//! audio_tokenizer.py). A frame of the sound's latent becomes a row of the prompt by a small network (`projector`: mean, std, net.{0,2,4}, slot); the prompt has them twice, in the user's turn and,
//! with `slot` added, as the answer, whose states the head reads. Long sounds in windows of 5000 frames, 4000 apart, whose votes are weighed over 400 frames from their edges.
//!
//! The engine's own code does the same with `llm/planner.cpp` song_tokens.

use korat_plugin::model::{Engine, Model, Ops, Plan};
use korat_plugin::{Error, Result, bail, json};

use crate::dit::{Z, halves};
use crate::lm::{Best, Input, PASS, Planner, Scores, Sequence};

/// Frames of a window, between two of them, over which its votes grow from its edges.
#[derive(Clone, Copy, Debug)]
pub struct Windows { pub frames: usize, pub apart: usize, pub edge: usize }
pub const WINDOWS: Windows = Windows { frames: 5000, apart: 4000, edge: 400 };
/// Frames the projector takes at a time.
const SOME: usize = 1024;

pub fn projector(engine: &Engine, key: &str, path: &str, h: usize) -> Result<Model> {
    engine.model(key, |m| {
        let st = engine.tensors(path, &[])?;
        if st.shape("net.0.weight")? != [h, Z] || st.shape("net.2.weight")? != [h, h] || st.shape("net.4.weight")? != [h, h] { bail!("{path} goes with another model"); }
        m.file("own", path, &[], &[]);
        for i in [0, 2, 4] { m.part("hosted", &format!("n{i}"), json!({"file": "own", "of": format!("net.{i}")})); }
        let v = engine.values(&st, &["mean", "std", "slot"])?;
        if v[0].len() != Z || v[1].len() != Z || v[2].len() != h { bail!("{path} goes with another model"); }
        m.host(json!(null), &v.concat());
        Ok(())
    })
}

/// head, tail: the prompt's tokens before the frames and between them and the answer. -> a music token a frame, told from 0 on.
#[allow(clippy::too_many_arguments)]
pub fn listen(engine: &Engine, lm: &Planner, m: &Model, pm: &Model, latent: &[f32], head: &[u32], tail: &[u32], w: Windows) -> Result<Vec<u32>> {
    let (h, all) = (lm.width(), latent.len() / Z);
    if all == 0 || latent.len() % Z > 0 { bail!("a sound of {} numbers", latent.len()); }
    let among = lm.song().ok_or_else(|| Error::new("a planner that was loaded for no music"))?;
    // ---- the frames as rows, 16-bit values by twos: as the prompt has them, as the answer
    let (mean, std, slot) = (&pm.host[..Z], &pm.host[Z..2 * Z], &pm.host[2 * Z..]);
    let round = |v: f32| { let b = v.to_bits(); f32::from_bits((b + 0x7fff + (b >> 16 & 1)) & 0xffff_0000) };
    let (mut given, mut answer): (Vec<u32>, Vec<u32>) = (Vec::with_capacity(all * h / 2), Vec::with_capacity(all * h / 2));
    for part in latent.chunks(SOME * Z) {
        let n = part.len() / Z;
        let x: Vec<f32> = part.iter().enumerate().map(|(i, v)| (v - mean[i % Z]) / std[i % Z]).collect();
        let mut p = Plan::new();
        let mut at = p.input(&x);
        for (i, act) in [(0, 1usize), (2, 1), (4, 0)] {
            let y = p.buffer(n * h);
            p.op("host_rows", &[("x", (&at).into()), ("w", format!("n{i}").as_str().into()), ("y", (&y).into()), ("rows", n.into()), ("act", act.into())]);
            at = y;
        }
        p.read(&at, n * h);
        let y = engine.run(pm, p)?.remove(0);
        given.extend(halves(&y));
        answer.extend(halves(&y.iter().enumerate().map(|(i, v)| round(*v) + round(slot[i % h])).collect::<Vec<_>>()));
    }
    let words = |t: &[u32]| -> Result<Vec<u32>> { Ok(halves(&engine.rows(&lm.words.0, &[(&lm.words.1, &t.iter().map(|i| *i as usize).collect::<Vec<_>>())])?.remove(0))) };
    let (before, between) = (words(head)?, words(tail)?);

    let mut starts = vec![0];
    if all > w.frames {
        starts = (0..all - w.frames).step_by(w.apart).collect();
        starts.push(all - w.frames);
    }
    let mut out = vec![0u32; all];
    // (of the frames that the next window has too: [frames][codes])
    let mut votes: Vec<f32> = Vec::new();
    let mut seq = Sequence::new(engine, lm, m, "ear", head.len() + tail.len() + 2 * all.min(w.frames), None)?;
    let (few, whole) = (Best { among, k: 4, within: true }, Best { among, k: 0, within: true });
    for (i, s) in starts.iter().enumerate() {
        let n = w.frames.min(all - s);
        let (done, had) = (starts.get(i + 1).map_or(n, |e| e - s), votes.len() / among.n);
        let of = |v: &[u32]| v[s * h / 2..(s + n) * h / 2].to_vec();
        let rows = [&before[..], &of(&given), &between, &of(&answer)].concat();
        let (len, at) = (rows.len() * 2 / h, head.len() + n + tail.len());
        seq.restart()?;
        let mut next = vec![0f32; (n - done) * among.n];
        for p in (0..len).step_by(PASS) {
            let c = PASS.min(len - p);
            // the rows whose frames have this window's vote alone, and those of two
            let mut asked = Vec::new();
            for (a, b, two) in [(0, had, true), (had, done, false), (done, n, true)] {
                let (a, b) = ((at + a).max(p).min(p + c) - p, (at + b).max(p).min(p + c) - p);
                if a < b { asked.push((a..b, if two { whole } else { few })); }
            }
            let r = seq.rows(Input::Rows(&rows[p * h / 2..(p + c) * h / 2], c), &asked, false)?;
            let Some((r, pieces)) = r else { continue };
            for ((row0, _, b), v) in pieces.iter().zip(engine.end(r)?) {
                let v = Scores::of(v, b);
                for row in 0..v.val.len() / v.k {
                    let (f, x) = (p + row0 + row - at, &v.val[row * v.k..(row + 1) * v.k]);
                    if b.k > 0 {
                        // (of equal ones the first)
                        let idx = &v.idx[row * v.k..(row + 1) * v.k];
                        out[s + f] = x.iter().zip(idx).fold((f32::NEG_INFINITY, i32::MAX), |b, (v, i)| if *v > b.0 || (*v == b.0 && *i < b.1) { (*v, *i) } else { b }).1 as u32;
                        continue;
                    }
                    let x = &x[among.a..among.a + among.n];
                    let top = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let weight = (f + 1).min(n - f).min(w.edge) as f32;
                    let sum: f64 = x.iter().map(|x| f64::from(f64::from(x - top).exp() as f32)).sum();
                    let z = top + sum.ln() as f32;
                    let l: Vec<f32> = x.iter().enumerate().map(|(k, x)| (x - z) * weight + if f < had { votes[f * among.n + k] } else { 0.0 }).collect();
                    if f >= done { next[(f - done) * among.n..(f - done + 1) * among.n].copy_from_slice(&l); }
                    else { out[s + f] = l.iter().enumerate().fold((0, f32::NEG_INFINITY), |b, (k, v)| if *v > b.1 { (k, *v) } else { b }).0 as u32; }
                }
            }
        }
        votes = next;
    }
    seq.gone()?;
    Ok(out)
}
