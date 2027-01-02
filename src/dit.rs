//! The DiT of ACE-Music V1 Flash and its two text encoders: music tokens (25 a second, one a frame), a description and lyrics to the decoder's latents of 128 values a frame. A pass is one sequence
//! that sees all of itself (`tower.rs`):
//!   [description | lyrics | a learned row "no reference voice" | the time | the frames]
//! with rows of 2048: the text encoders' last states through a linear each, the time's 256 cosines and sines through two, and a frame's
//!   proj_in [target_proj(x_t) | src_proj(silence) | mask_embed | time_embed(every fifth frame its number)] + token_proj(token_embed(token)).
//! No modulation, no cross-attention, no guidance. After acemusic/backend/pytorch/{dit,dit_model}.py; what does not depend on x_t is worked out once a window, linears that follow each other without
//! anything between them are one. The engine's own code does the same with `models/ace_flash_dit.cpp`.

use korat_plugin::model::{Act, At, Engine, Lies, Made, Model, Ops, Plan, Running};
use korat_plugin::{Error, Json, Result, bail, json};
use serde::{Deserialize, Serialize};

use crate::ops::{Parts, Rows, half};
use crate::tower::{Tower, part, turns};

/// Values of a frame, of a row.
pub const Z: usize = 128;
const D: usize = 2048;
/// Rows the encoders have, tokens' rows.
const TEXT: usize = 1024;
const TOKEN: usize = 512;
/// The most tokens of the two texts, as the makers cut them.
pub const WORDS: [usize; 2] = [512, 2048];
/// Frames of the silence and the marks that are made at once: a window's.
const BASE: usize = 768;

/// Two of 16 bits in a value of 32.
pub fn halves(v: &[f32]) -> Vec<u32> {
    let half = |v: f32| { let b = v.to_bits(); (b + 0x7fff + (b >> 16 & 1)) >> 16 };
    v.chunks(2).map(|c| half(c[0]) | half(c.get(1).copied().unwrap_or(0.0)) << 16).collect()
}

/// 256 features of t: cosines, then sines, of t 10000^(-i / 128), t in 0 .. 1 as it is.
fn features(t: f32) -> Vec<f32> {
    let l = -10000f64.ln() as f32;
    let a: Vec<f64> = (0..128).map(|i| f64::from(t * f64::from(l * i as f32 / 128.0).exp() as f32)).collect();
    a.iter().map(|a| a.cos() as f32).chain(a.iter().map(|a| a.sin() as f32)).collect()
}

/// The two text encoders of a file (the makers' dit/weights.safetensors has them too).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Texts { towers: [Tower; 2], tables: [String; 2], path: String }

impl Texts {
    pub fn load(engine: &Engine, key: &str, path: &str, precision: Json) -> Result<(Texts, Model)> {
        let m = engine.model(key, |m| {
            let st = engine.tensors(path, &[])?;
            let one = st.has("text_encoders.prompt_encoder.norm.weight");
            m.precision(precision);
            m.file("own", path, &[], &[]);
            let mut towers = Vec::new();
            let mut tables = Vec::new();
            for (name, part) in [("words", "prompt_encoder."), ("lyrics", "lyrics_encoder.")] {
                let p = if one { format!("text_encoders.{part}") } else { part.to_owned() };
                let t = Tower::load(engine, m, &st, "own", name, &if one { p.clone() } else { format!("{p}transformer.") }, false)?;
                m.plus(&format!("{name}.norm"), "own", &format!("{p}norm.weight"), 1.0);
                let table = format!("{p}embed_tokens.weight");
                if t.d != TEXT || st.shape(&table)?[1] != TEXT { bail!("{path}: a text encoder of {}", t.d); }
                towers.push(t);
                tables.push(table);
            }
            let t = Texts { towers: towers.try_into().map_err(|_| Error::new("two encoders"))?, tables: tables.try_into().map_err(|_| Error::new("two tables"))?, path: path.into() };
            m.host(serde_json::to_value(&t)?, &[]);
            Ok(())
        })?;
        Ok((serde_json::from_value(m.about.clone())?, m))
    }

    /// The last states of both texts behind their norms, `[tokens][1024]` in fp32 each.
    pub fn encode(&self, engine: &Engine, m: &Model, texts: [&[u32]; 2]) -> Result<[Vec<f32>; 2]> {
        let mut out = Vec::new();
        for ((t, table), ids) in self.towers.iter().zip(&self.tables).zip(texts) {
            if ids.is_empty() { bail!("an empty text"); }
            let ids: Vec<usize> = ids.iter().map(|i| *i as usize).collect();
            let rows = engine.rows(&self.path, &[(table, &ids)])?.remove(0);
            let n = ids.len();
            let mut p = Plan::new();
            let (x, given) = (p.buffer(n * TEXT), p.input(&rows));
            p.copy(&given, &x, n * TEXT);
            let cs = p.input(&turns(0..n));
            let x = t.run(&mut p, x, n, 0, &cs);
            let (y, z) = (p.buffer(half(n * TEXT)), p.buffer(n * TEXT));
            p.norm_rows(&x, format!("{}.norm", t.name()).as_str(), &y, [n, TEXT], 1e-6);
            p.wide_rows(&y, &z, [n, TEXT]);
            p.read(&z, n * TEXT);
            out.push(engine.start(m, p)?);
        }
        let mut got = Vec::new();
        for r in out { got.push(engine.end(r)?.remove(0)); }
        got.try_into().map_err(|_| Error::new("two texts"))
    }
}

/// marks: where the rows of a frame's number stand in the file, and how many there are; tokens, silent: how many music tokens, frames of silence it has.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Dit { tower: Tower, path: String, tokens: usize, marks: (String, usize), silent: usize }

/// What of the frames' rows does not change with x_t, on the card: rows of the texts, of the frames.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Window { pub text: usize, pub rows: usize }
/// The evaluations of a window: one plan, that runs with other inputs.
pub struct Step { made: Made, x: At, time: At }

pub fn front(has: impl Fn(&str) -> bool) -> Option<&'static str> {
    ["model.", "model.diffusion_model."].into_iter().find(|p| has(&format!("{p}flow_head.weight")) && has(&format!("{p}vocal_ref_encoder.null_token")))
}

impl Dit {
    /// loras: files of the makers' form and their strengths.
    pub fn load(engine: &Engine, key: &str, path: &str, precision: Json, loras: &[(String, f32)]) -> Result<(Dit, Model)> {
        let m = engine.model(key, |m| {
            let st = engine.tensors(path, &[])?;
            let Some(pre) = front(|n| st.has(n)) else { bail!("{path} does not look like the DiT of ACE-Music V1 Flash") };
            let comfy = pre != "model.";
            let n = |k: &str| format!("{pre}{k}");
            m.precision(precision);
            m.file("own", path, loras, &["", "model.", "transformer.", "model.transformer."]);
            m.file("plain", path, &[], &[]);
            let col = |w: &str, from: usize, n: usize, b: Option<&str>| json!({"w": w, "from": from, "n": n, "b": b});
            let (pi, pb) = (n("proj_in.weight"), n("proj_in.bias"));
            m.chain("in", "plain", &[col(&pi, 0, D, Some(&pb)), part(&n("target_proj.weight"), Some(&n("target_proj.bias")))], None);
            m.chain("quiet", "plain", &[col(&pi, D, D, None), part(&n("src_proj.weight"), Some(&n("src_proj.bias")))], None);
            m.chain("wide", "plain", &[col(&pi, 2 * D, 2 * D, None)], None);
            let (table, through) = if comfy { ("embeddings.hk_music_token_embed.weight", "embeddings.hk_music_token_pair_proj.weight") } else { ("embeddings.ace_music_token_embed.weight", "embeddings.ace_music_token_proj.weight") };
            m.vector("tokens", "plain", &n(table), 0);
            m.vector("token", "plain", &n(through), 0);
            for (to, of) in [("words", "prompt_proj"), ("lyrics", "lyric_proj")] {
                m.vector(to, "plain", &n(&format!("{of}.weight")), 0);
                m.vector(&format!("{to}.b"), "plain", &n(&format!("{of}.bias")), 0);
            }
            m.vector("voice", "plain", &n("vocal_ref_encoder.null_token"), 0);
            for (to, of) in [("t1", "t_embed.mlp.0"), ("t2", "t_embed.mlp.2")] { m.matrix(to, "plain", &[&n(of)], Lies { bias: true, own: true, ..Lies::default() }); }
            m.plus("norm", "plain", &n("final_norm.weight"), 1.0);
            // (proj_out, the makers': a transposed convolution of one tap, its inputs first)
            m.chain("out", "plain", &[part(&n("flow_head.weight"), Some(&n("flow_head.bias"))), json!({"w": n("proj_out.weight"), "across": !comfy, "b": n("proj_out.bias")})], None);
            let tower = Tower::load(engine, m, &st, "own", "dit", &if comfy { pre.to_owned() } else { format!("{pre}transformer.") }, true)?;
            if tower.d != D { bail!("{path}: a tower of {}", tower.d); }
            let (silence, marks) = (if comfy { n("silence_latents") } else { "silence_latents".into() }, n("embeddings.time_embed.weight"));
            let quiet: usize = st.shape(&silence)?.iter().product();
            if quiet == 0 || quiet % Z > 0 { bail!("{path}: silence of {quiet} values"); }
            let d = Dit { tower, tokens: st.shape(&n(table))?[0], marks: (marks.clone(), st.shape(&marks)?[0]), silent: quiet / Z, path: path.into() };
            // (the silence is read a window at a time, and is not large: it stays on this side)
            let v = engine.values(&st, &[&silence, &n("embeddings.mask_embed.weight")])?;
            m.host(serde_json::to_value(&d)?, &v.concat());
            Ok(())
        })?;
        Ok((serde_json::from_value(m.about.clone())?, m))
    }

    pub fn silence<'a>(&self, m: &'a Model, frame: usize) -> &'a [f32] { let at = frame % self.silent * Z; &m.host[at..at + Z] }

    /// Both texts' rows (of [`Texts::encode`]) through their linears, then the learned row, on the card as "front"; -> how many.
    pub fn front(&self, engine: &Engine, m: &Model, texts: &[Vec<f32>; 2]) -> Result<usize> {
        let rows: usize = texts.iter().map(|t| t.len() / TEXT).sum::<usize>() + 1;
        let mut p = Plan::new();
        let front = p.kept("front", rows * D);
        let mut at = 0;
        for (t, w) in texts.iter().zip(["words", "lyrics"]) {
            let (n, x) = (t.len() / TEXT, p.input(t));
            p.product(&x, w, true, front.at(at * D), [n, D, TEXT], false);
            at += n;
        }
        p.copy("voice", front.at(at * D), D);
        engine.send(m, p)?;
        Ok(rows)
    }

    /// The rows of the times a solver looks at, one each.
    pub fn times(&self, engine: &Engine, m: &Model, t: &[f32]) -> Result<Vec<Vec<f32>>> {
        // (each by itself, as a row of its own: that is how the engine's code does it)
        let through = |w: &str, k: usize, x: &[Vec<f32>]| -> Result<Vec<Vec<f32>>> {
            let mut p = Plan::new();
            for r in x {
                let (a, y) = (p.input(&halves(r)), p.buffer(D));
                debug_assert_eq!(r.len(), k);
                p.dense(&a, w, &y, 1, Act::None, true);
                p.read(&y, D);
            }
            engine.run(m, p)
        };
        let h = through("t1", 256, &t.iter().map(|t| features(*t)).collect::<Vec<_>>())?;
        let h: Vec<Vec<f32>> = h.into_iter().map(|h| h.into_iter().map(|v| v / (1.0 + (f64::from(-v)).exp() as f32)).collect()).collect();
        through("t2", D, &h)
    }

    /// Silence, the marks of every fifth frame and the mask's row "to be made" for `rows` frames from the start of a window on: kept as "base"; -> what the mask's other row has besides.
    pub fn base(&self, engine: &Engine, m: &Model, rows: usize) -> Result<(usize, Vec<f32>)> {
        let n = rows.max(BASE);
        let quiet: Vec<f32> = (0..n).flat_map(|i| self.silence(m, i)).copied().collect();
        // [mask row | mark row]: every row there is of them once, row 0 mark 0 and the mask's row 0, row 1 + j mark j and the mask's row 1
        let marks = self.marks.1;
        let j = marks.min((n + 4) / 5 + 1);
        let of: Vec<usize> = (0..j).collect();
        let mark = engine.rows(&self.path, &[(&self.marks.0, &of)])?.remove(0);
        let mask = &m.host[self.silent * Z..];
        let mut e = Vec::with_capacity((j + 1) * 2 * D);
        for i in 0..=j {
            let k = i.saturating_sub(1);
            e.extend_from_slice(&mask[if i > 0 { D..2 * D } else { 0..D }]);
            e.extend_from_slice(&mark[k * D..(k + 1) * D]);
        }
        let at: Vec<i32> = (0..n).map(|i| 1 + if i % 5 == 0 { (i / 5 + 1).min(marks - 1) as i32 } else { 0 }).collect();
        let mut p = Plan::new();
        let (s, e, at) = (p.input(&quiet), p.input(&e), p.input(&at));
        let (r, g) = (p.buffer((j + 1) * D), p.kept("base", n * D));
        p.product(&e, "wide", false, &r, [j + 1, D, 2 * D], false);
        p.take_rows(&r, &at, &g, n, D, j + 1);
        p.product(&s, "quiet", true, &g, [n, D, Z], true);
        p.read(&r, 2 * D);
        let r = engine.run(m, p)?.remove(0);
        Ok((n, (0..D).map(|i| r[i] - r[D + i]).collect()))
    }

    /// Memory for the windows of a call: of up to so many frames, behind so many rows of texts.
    pub fn room(&self, p: &mut Plan, text: usize, frames: usize) {
        p.kept("frames", frames * D);
        let cs = turns(0..text + 1 + frames);
        let (v, to) = (p.input(&cs), p.kept("cs", cs.len()));
        p.copy(&v, &to, cs.len());
    }
    /// The rows of a window's frames, in "frames": codes, one a frame; rows - codes.len() more at its end that are not to be made (a whole song of odd length has one): the last token again, the mask's
    /// other row (`other`: of [`Dit::base`]).
    pub fn window(&self, p: &mut Plan, text: usize, codes: &[u32], rows: usize, other: &[f32]) -> Result<Window> {
        let n = codes.len();
        if n < 1 || rows < n { bail!("a window of {n} frames of {rows}"); }
        if let Some(c) = codes.iter().find(|c| **c as usize >= self.tokens) { bail!("music token {c} of {}", self.tokens); }
        let ids: Vec<i32> = (0..rows).map(|i| codes[i.min(n - 1)] as i32).collect();
        let (ids, e, f) = (p.input(&ids), p.buffer(rows * TOKEN), At::from("frames"));
        p.copy("base", &f, rows * D);
        p.take_rows("tokens", &ids, &e, rows, TOKEN, self.tokens);
        p.product(&e, "token", false, &f, [rows, D, TOKEN], true);
        if rows > n {
            let o = p.input(&(n..rows).flat_map(|_| other).copied().collect::<Vec<f32>>());
            p.add(f.at(n * D), &o, f.at(n * D), (rows - n) * D);
        }
        Ok(Window { text, rows })
    }

    /// An evaluation: x `[rows][128]` and the row of its time -> the velocity (noise - sound) `[rows][128]`.
    pub fn eval(&self, p: &mut Plan, w: &Window, x: &At, time: &At) -> At {
        let (rows, all, at) = (w.rows, w.text + 1 + w.rows, w.text + 1);
        let r = p.buffer(all * D);
        p.copy("front", &r, w.text * D);
        p.copy(time, r.at(w.text * D), D);
        p.copy("frames", r.at(at * D), rows * D);
        p.product(x, "in", true, r.at(at * D), [rows, D, Z], true);
        let r = self.tower.run(p, r, all, at, &"cs".into());
        let (y, f, o) = (p.buffer(half(rows * D)), p.buffer(rows * D), p.buffer(rows * Z));
        p.norm_rows(r.at(at * D), "norm", &y, [rows, D], 1e-6);
        p.wide_rows(&y, &f, [rows, D]);
        p.product(&f, "out", true, &o, [rows, Z, D], false);
        o
    }
    /// ... as a plan of its own, whose x comes with it.
    pub fn step(&self, engine: &Engine, m: &Model, w: &Window) -> Step {
        let mut p = Plan::new();
        let (x, time) = (p.input(&vec![0f32; w.rows * Z]), p.input(&vec![0f32; D]));
        let o = self.eval(&mut p, w, &x, &time);
        p.read(&o, w.rows * Z);
        Step { made: engine.made(m, p), x, time }
    }
}
impl Step {
    pub fn start(&mut self, engine: &Engine, x: &[f32], time: &[f32]) -> Result<Running> {
        self.made.set(&self.x, x);
        self.made.set(&self.time, time);
        engine.again(&mut self.made)
    }
}
