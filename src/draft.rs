//! The drafter of ACE-Music V1 Flash ("DSpark", the makers' drafter/): a small network that guesses the next up to eight music tokens in one pass, which the planner then checks in one pass of its own.
//! It never sees the tokens before, only what the planner's residual was behind five visits of its layers ([`Taps`]), made one row a token:
//!   h = norm(fc [tap 1 | .. | tap 5]);  each of five Qwen3 layers keeps K and V of h (no layer reads another's);
//!   a guess: rows [the token that is to come next, mask x 7] -> norm(embedding) -> the five layers, every row sees all of h and the first row (its own key only there) -> norm -> the planner's head;
//!   row i then gets w2 w1[the token before it] added, one row after the other, since token i is drawn before row i + 1 is looked at.
//! What the tokens are drawn by is the caller's (`writer.rs`), and so is the check that keeps the planner's distribution. It is a part of the planner's model on the card, since both read its rows.
//!
//! The engine's own code does the same with `llm/draft.cpp`.

use korat_plugin::model::{At, Engine, Keep, Made, Maker, Model, Ops, PAGE, Pass, Plan, Qkv, Rows as Places, To};
use korat_plugin::nets::{Net, Pages, turns};
use korat_plugin::{Json, Result, bail, json};
use serde::{Deserialize, Serialize};

use crate::lm::{Among, Best, CONTEXT, Drawn, LAST, Rule, Scores, Sequence, Taps, bits, lately};
use crate::ops::{Rows, half};

/// Guesses at a time it was made for, the token that stands in the place of what is not known.
const BLOCK: usize = 8;
/// Rows whose kernels queue.
const FEW: usize = 16;

/// What the planner's model says of the drafter in it.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Shape { net: Net, mask: u32, rank: usize, taps: Vec<usize>, words: usize }

impl Shape {
    /// The drafter of a folder (its model.safetensors and config.json) into the planner's model: `visits` it has, run `times` rounds; its head's rows for the tokens `a`.
    pub fn load(engine: &Engine, m: &mut Maker, path: &str, c: &Json, h: usize, visits: usize, times: usize, table: &str, a: &Among) -> Result<Shape> {
        let st = engine.tensors(path, &[])?;
        let n = |k: &str| c[k].as_u64().map(|v| v as usize).ok_or_else(|| korat_plugin::Error::new(format!("the drafter's config.json: no {k}")));
        let d = n("head_dim")?;
        let theta = c["rope_parameters"]["rope_theta"].as_f64().unwrap_or(1e7);
        let net = Net { name: "draft".into(), h: n("hidden_size")?, layers: n("num_hidden_layers")?, heads: n("num_attention_heads")?, kv: n("num_key_value_heads")?, d, ffn: n("intermediate_size")?, eps: c["rms_norm_eps"].as_f64().unwrap_or(1e-6) as f32, qk_norm: true, window: 0, freq: turns(theta, d), ..Net::default() };
        // the visits it was made for; the makers name them by how often the planner's middle runs
        let at = Some(&c["target_layer_ids_by_depth"][times.to_string()]).filter(|v| v.is_array()).unwrap_or(&c["target_layer_ids"]);
        let taps: Vec<usize> = at.as_array().into_iter().flatten().filter_map(|v| v.as_u64()).map(|v| v as usize).collect();
        if net.h != h || c["block_size"].as_u64().unwrap_or(8) as usize != BLOCK || taps.is_empty() || taps.iter().any(|t| *t >= visits) || st.shape("fc.weight")? != [h, h * taps.len()] { bail!("{path}: a drafter of another planner"); }
        let rank = c["markov_rank"].as_u64().unwrap_or(256) as usize;
        m.file("draft", path, &[], &[]);
        // (it is multiplied in 16 bits, whatever the planner is in)
        for l in 0..net.layers {
            let (p, n) = (format!("layers.{l}."), |k: &str| format!("draft.{l}.{k}"));
            for (to, of) in [("ln1", "input_layernorm"), ("ln2", "post_attention_layernorm"), ("qn", "self_attn.q_norm"), ("kn", "self_attn.k_norm")] { m.vector(&n(to), "draft", &format!("{p}{of}.weight"), 0); }
            let q = |k: &str| format!("{p}self_attn.{k}_proj");
            let of = |k: &str| format!("{p}mlp.{k}_proj");
            m.part("steps", &n("qkv"), json!({"file": "draft", "of": [q("q"), q("k"), q("v")]}));
            m.part("steps", &n("kv"), json!({"file": "draft", "of": [q("k"), q("v")]}));
            m.part("steps", &n("o"), json!({"file": "draft", "of": [q("o")]}));
            m.part("steps", &n("up"), json!({"file": "draft", "of": [of("gate"), of("up")], "glu": true}));
            m.part("steps", &n("down"), json!({"file": "draft", "of": [of("down")]}));
        }
        m.vector("draft.norm", "draft", "norm.weight", 0);
        m.vector("draft.hidden", "draft", "hidden_norm.weight", 0);
        for i in 0..taps.len() { m.part("blocks", &format!("draft.fc{i}"), json!({"file": "draft", "of": "fc.weight", "rows": [0, h], "columns": [i * h, h]})); }
        m.part("blocks", "draft.w2", json!({"file": "draft", "of": "markov_head.markov_w2.weight", "rows": [a.lo - a.a, a.wide], "columns": [0, rank]}));
        m.part("words", "draft.w1", json!({"file": "draft", "of": "markov_head.markov_w1.weight"}));
        m.part("words", "draft.words", json!({"file": "own", "of": table, "norm": {"file": "draft", "of": "hidden_norm.weight", "eps": net.eps}}));
        let words = st.shape("markov_head.markov_w1.weight")?[0];
        Ok(Shape { net, mask: n("mask_token_id")? as u32, rank, taps, words })
    }
    pub fn taps(&self) -> Taps { Taps { at: self.taps.clone(), of: (0..self.taps.len()).map(|i| format!("draft.fc{i}")).collect(), n: self.net.h } }
}

pub struct Drafter<'a> {
    engine: &'a Engine<'a>,
    m: &'a Model,
    s: &'a Shape,
    kv: Pages,
    len: usize,
}

impl<'a> Drafter<'a> {
    pub fn new(engine: &'a Engine<'a>, m: &'a Model, s: &'a Shape, ahead: usize) -> Drafter<'a> {
        let kv = Pages::new("draft.kv", &s.net, 1, CONTEXT + PAGE + BLOCK, ahead.clamp(1, CONTEXT).div_ceil(PAGE));
        Drafter { engine, m, s, kv, len: 0 }
    }
    pub fn reset(&mut self) {
        self.kv.drop(0);
        self.len = 0;
    }
    fn grow(&mut self, of: &mut Sequence, len: usize) -> Result {
        self.kv.take(0, len);
        if !self.kv.grown() { return Ok(()); }
        let mut p = Plan::new();
        self.kv.ready(&mut p);
        // (a loop's plans go with what is let go of)
        of.anew();
        self.engine.send(self.m, p)
    }
    fn rows(&self, p: &mut Plan, n: usize, steps: Option<usize>) -> Places {
        let mut cs = Vec::with_capacity(n * self.s.net.d);
        for i in 0..n { self.s.net.rope(self.len + i, &mut cs); }
        Places {
            rows: n, steps: if steps.is_some() { n } else { 0 }, slot: p.input(&vec![0i32; n]), pos: p.input(&(0..n).map(|i| (self.len + i) as i32).collect::<Vec<_>>()), len: steps.map(|l| p.input(&vec![l as i32; n])), cs: p.input(&cs), runs: None,
        }
    }
    /// The first n rows of the pass the planner has just made.
    pub fn feed(&mut self, of: &mut Sequence, n: usize) -> Result {
        self.grow(of, self.len + n)?;
        let mut p = Plan::new();
        let (r, table) = (self.rows(&mut p, n, None), p.input(self.kv.table()));
        self.fed(&mut p, of, &r, &table);
        self.len += n;
        self.engine.send(self.m, p)
    }
    /// The same behind each of n steps of one plan: what their rows are told by, which is set anew when the plan runs again.
    pub fn beside(&mut self, of: &mut Sequence, n: usize) -> Result { self.grow(of, self.len + n) }
    pub fn behind(&self, p: &mut Plan, of: &Sequence, table: &At) -> [At; 2] {
        let r = Places { rows: 1, steps: 0, slot: p.input(&[0i32]), pos: p.input(&[0i32]), len: None, cs: p.input(&vec![0f32; self.s.net.d]), runs: None };
        self.fed(p, of, &r, table);
        [r.pos, r.cs]
    }
    pub fn table(&self) -> &[i32] { self.kv.table() }
    pub fn set(&mut self, m: &mut Made, at: &[[At; 2]]) {
        for [pos, cs] in at {
            let mut v = Vec::with_capacity(self.s.net.d);
            self.s.net.rope(self.len, &mut v);
            m.set(pos, &[self.len as i32]);
            m.set(cs, &v);
            self.len += 1;
        }
    }
    fn fed(&self, p: &mut Plan, of: &Sequence, r: &Places, table: &At) {
        let (net, n, given) = (&self.s.net, r.rows, of.tapped());
        let some = |p: &mut Plan| {
            let (h, x) = (p.buffer(half(n * net.h)), p.buffer(n * net.h));
            p.norm_rows(&given, "draft.hidden", &h, [n, net.h], net.eps);
            p.wide_rows(&h, &x, [n, net.h]);
            let (nq, ld) = (net.heads * net.d, (net.heads + 2 * net.kv) * net.d);
            // (nobody writes or reads the queries)
            let (qkv, q) = (p.buffer(half(n * ld)), p.buffer(half(n * nq)));
            for l in 0..net.layers {
                let of = |k: &str| At::from(format!("draft.{l}.{k}").as_str());
                p.linear(&x, Some((of("ln1"), net.eps)), &format!("draft.{l}.kv"), qkv.at(half(nq)), n, To::Half(ld));
                p.keep_rows(Keep { x: Qkv::Half(qkv.clone()), norms: Some((of("qn"), of("kn"), net.eps)) }, &q, r, net.heads(), &self.kv.layer(l, table));
            }
        };
        if n <= FEW { p.pass(n, Pass::Part, false, some); } else { some(p); }
    }
    /// As many guesses as there are numbers u behind the token `next`, which nobody has read yet, each drawn by the rule from the best of its place; recent: the stage's last tokens. -> the guesses, and
    /// the best of every place.
    pub fn draft(&mut self, of: &mut Sequence, next: u32, recent: &[u32], rule: &Rule, u: &[f64], best: &Best) -> Result<(Vec<u32>, Scores)> {
        let n = u.len();
        if n < 1 || n > BLOCK || self.len < 1 || next as usize >= self.s.words { bail!("{n} guesses behind the token {next}"); }
        self.grow(of, self.len + BLOCK)?;
        let (net, a) = (&self.s.net, best.among);
        let mut p = Plan::new();
        let ids: Vec<i32> = (0..n).map(|k| if k == 0 { next } else { self.s.mask } as i32).collect();
        let (ids, id) = (p.input(&ids), p.input(&[next as i32]));
        let (r, table) = (self.rows(&mut p, n, Some(self.len + 1)), p.input(self.kv.table()));
        // (the last tokens, then what the one before the next place adds to it)
        let (last, logits, got) = (p.buffer(LAST + half(self.s.rank)), p.buffer(n * a.wide), p.buffer(2 * n * best.k));
        let given = p.input(&lately(recent, rule.window));
        p.copy(&given, &last, LAST);
        let e = p.buffer(half(n * net.h));
        p.word_rows("draft.w1", &id, &last.at(LAST), 1, false);
        p.word_rows("draft.words", &ids, &e, n, false);
        let how = Drawn::of(&mut p, best, rule);
        for (i, u) in u.iter().enumerate() {
            // what the head says of place i, what the token before it adds; its best
            let (val, idx) = (got.at(2 * i * best.k), got.at((2 * i + 1) * best.k));
            let passes = if i == 0 { n } else { 1 };
            p.pass(passes, Pass::Part, false, |p| {
                if i == 0 {
                    let x = p.buffer(n * net.h);
                    p.wide_rows(&e, &x, [n, net.h]);
                    net.run(p, &x, &r, &self.kv, &table);
                    p.linear(&x, net.norm(), "run", &logits, n, To::Full(0));
                }
                let l = logits.at(i * a.wide);
                p.linear(last.at(LAST), None, "draft.w2", &l, 1, To::Onto(0));
                p.best_rows(&l, [1, a.a + a.n, a.wide], best.k, &val, &idx, passes);
            });
            let u = p.input(&bits(*u));
            how.draw(&mut p, [&val, &idx], &u, &last, "draft.w1");
        }
        p.read(&last.at(LAST - n), n);
        p.read(&got, 2 * n * best.k);
        let mut out = self.engine.run(self.m, p)?;
        let v = out.remove(1);
        let (mut val, mut idx) = (Vec::with_capacity(n * best.k), Vec::with_capacity(n * best.k));
        for c in v.chunks_exact(2 * best.k) { val.extend_from_slice(&c[..best.k]); idx.extend(c[best.k..].iter().map(|v| v.to_bits() as i32)); }
        Ok((out.remove(0).iter().map(|t| t.to_bits()).collect(), Scores { k: best.k, val, idx }))
    }
}
