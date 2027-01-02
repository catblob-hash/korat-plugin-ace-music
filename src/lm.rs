//! The planner of ACE-Music V1 Flash: a Qwen3.5 of 2 B (three layers with a Gated DeltaNet, one with gated attention) whose layers 8 to 15 run once, twice or three times a token on the same weights,
//! every visit with K and V pages and a recurrent state of its own; where a round begins the residual is made anew. It writes a song's plan, its score and its music tokens, one sequence.
//!
//! The engine's own code does the same with `llm/{model,loop}.cpp`: bits and launches are the same.

use std::collections::BTreeMap;

use korat_plugin::model::{At, Engine, Lies, Made, Maker, Model, Ops, Pass, Plan, Running, Tensors, To};
use korat_plugin::nets::{Net, Pages};
use korat_plugin::{Json, Result, bail, json};
use serde::{Deserialize, Serialize};

use crate::draft::{Drafter, Shape};
use crate::ops::{CHANNELS, CONV_STATE, Delta, Gated, HEADS, Laid, Of, Parts, Rows, STATE, WIDE, half};
use crate::tower::turns;

/// Attention: heads of queries, of keys, their width.
const HQ: usize = 8;
const HK: usize = 2;
const HD: usize = 256;
/// Tokens of a sequence, and rows of the table of first states.
pub const CONTEXT: usize = 24576;
/// Rows of a prompt a pass takes; rows whose kernels queue; the most of the best that are asked for.
pub const PASS: usize = 2048;
const FEW: usize = 16;
pub const BEST: usize = 1024;

/// A visit of a layer: which, its place among the pages or among the states, whether a round begins there.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
struct Visit { l: usize, attn: Option<usize>, lin: Option<usize>, enter: bool }

/// A part of the vocabulary, by the head's rows that hold it: tokens [lo, lo + n), which begin at output `a` of `wide`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Among { pub lo: usize, pub n: usize, pub a: usize, pub wide: usize, whole: bool }

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Planner {
    h: usize,
    layers: usize,
    visits: Vec<Visit>,
    pub vocab: usize,
    eps: f32,
    /// what keeps the projection out of the state from dividing by nothing; none: no loop
    ortho: Option<f32>,
    /// its table of words: the file, the tensor
    pub words: (String, String),
    /// the tokens a song's music is drawn among
    song: Option<Among>,
    /// the drafter that reads along
    pub draft: Option<Shape>,
}

/// Where the planner's parts are.
#[derive(Clone, Debug, Default)]
pub struct Files {
    pub model: String,
    /// config.json of the model, of the loop (`loop/config.json`)
    pub config: Json,
    pub ring: Json,
    /// `loop/weights.safetensors`, `loop/initial_state.safetensors`; none: in the model's own file, or drawn
    pub weights: Option<String>,
    pub first: Option<String>,
    /// the drafter's model.safetensors and config.json
    pub draft: Option<(String, Json)>,
}

fn sixteen(x: f32) -> f32 { let b = x.to_bits(); f32::from_bits((b + 0x7fff + (b >> 16 & 1)) & 0xffff_0000) }

impl Planner {
    /// among: a run of tokens the music is drawn from. loops: rounds of the middle layers, 0: as the files say.
    #[allow(clippy::too_many_arguments)]
    pub fn load(engine: &Engine, key: &str, f: &Files, precision: Json, loras: &[(String, f32)], loops: usize, among: Option<(usize, usize)>) -> Result<(Planner, Model)> {
        let m = engine.model(key, |m| {
            let st = engine.tensors(&f.model, &[])?;
            let Some(pre) = ["model.language_model.", "language_model.model.", "text_encoders.lm.", "model.", ""].into_iter().find(|p| st.has(&format!("{p}layers.0.input_layernorm.weight"))) else { bail!("{} is no language model this plugin reads", f.model) };
            let t = if f.config["text_config"].is_object() { &f.config["text_config"] } else { &f.config };
            let shape = st.shape(&format!("{pre}embed_tokens.weight"))?.to_vec();
            let (vocab, h) = (shape[0], shape[1]);
            let layers = (0..).take_while(|l| st.has(&format!("{pre}layers.{l}.input_layernorm.weight"))).count();
            let is = |k: &str, want: usize| t[k].as_u64().is_none_or(|v| v as usize == want);
            if h % 256 > 0 || !is("num_attention_heads", HQ) || !is("num_key_value_heads", HK) || !is("head_dim", HD) || !is("linear_num_key_heads", HEADS) || !is("linear_num_value_heads", HEADS) || !is("hidden_size", h) || t["rope_parameters"]["rope_theta"].as_f64().is_some_and(|v| v != 1e7) {
                bail!("{} is not the planner of ACE-Music V1 Flash", f.model);
            }
            m.precision(precision);
            m.file("own", &f.model, loras, &["", pre, "model.language_model."]);
            let mut scan = Vec::new();
            for l in 0..layers { scan.push(Self::layer(m, &st, &format!("{pre}layers.{l}."), l)); }
            m.plus("lm.norm", "own", &format!("{pre}norm.weight"), 1.0);
            m.part("words", "words", json!({"file": "own", "of": format!("{pre}embed_tokens.weight")}));
            let head = if st.has("lm_head.weight") && t["tie_word_embeddings"] != true { "lm_head".into() } else { format!("{pre}embed_tokens") };
            m.part("heads", "head", json!({"file": "own", "of": head}));
            let rows = vocab.next_multiple_of(32);
            let song = among.map(|(lo, n)| {
                let r0 = lo / 64 * 64;
                m.part("heads", "run", json!({"part": "head", "from": lo, "n": n}));
                Among { lo, n, a: lo - r0, wide: (lo + n - r0).next_multiple_of(64).min(rows - r0), whole: false }
            });
            let mut p = Planner { h, layers, visits: Vec::new(), vocab, eps: t["rms_norm_eps"].as_f64().unwrap_or(1e-6) as f32, ortho: None, words: (f.model.clone(), format!("{pre}embed_tokens.weight")), song, draft: None };
            let ring = p.ring(engine, m, &st, f, loops)?;
            let (mut attn, mut lin) = (0, 0);
            for (l, enter) in ring {
                let v = if scan[l] { lin += 1; Visit { l, attn: None, lin: Some(lin - 1), enter } } else { attn += 1; Visit { l, attn: Some(attn - 1), lin: None, enter } };
                p.visits.push(v);
            }
            if let Some((path, c)) = &f.draft {
                let Some(a) = &p.song else { bail!("a drafter guesses music tokens") };
                let times = p.visits.iter().filter(|v| v.enter).count();
                p.draft = Some(Shape::load(engine, m, path, c, h, p.visits.len(), times, &format!("{pre}embed_tokens.weight"), a)?);
            }
            m.host(serde_json::to_value(&p)?, &[]);
            Ok(())
        })?;
        Ok((serde_json::from_value(m.about.clone())?, m))
    }
    fn layer(m: &mut Maker, st: &Tensors, p: &str, l: usize) -> bool {
        let n = |k: &str| format!("lm.{l}.{k}");
        let scan = st.has(&format!("{p}linear_attn.A_log"));
        m.plus(&n("n1"), "own", &format!("{p}input_layernorm.weight"), 1.0);
        m.plus(&n("n2"), "own", &format!("{p}post_attention_layernorm.weight"), 1.0);
        if scan {
            let q = |k: &str| format!("{p}linear_attn.{k}");
            m.matrix(&n("qkvz"), "own", &[&q("in_proj_qkv"), &q("in_proj_z")], Lies::default());
            m.laid(&n("ab"), "own", &[&q("in_proj_a"), &q("in_proj_b")], false, Laid { half: true, ..Laid::default() });
            m.matrix(&n("o"), "own", &[&q("out_proj")], Lies::default());
            for (k, of) in [("conv", "conv1d.weight"), ("decay", "A_log"), ("step", "dt_bias"), ("out", "norm.weight")] { m.vector(&n(k), "own", &q(of), 0); }
        } else {
            let q = |k: &str| format!("{p}self_attn.{k}");
            m.matrix(&n("qkv"), "own", &[&q("q_proj"), &q("k_proj"), &q("v_proj")], Lies::default());
            m.matrix(&n("o"), "own", &[&q("o_proj")], Lies::default());
            m.plus(&n("qn"), "own", &q("q_norm.weight"), 1.0);
            m.plus(&n("kn"), "own", &q("k_norm.weight"), 1.0);
        }
        m.matrix(&n("up"), "own", &[&format!("{p}mlp.gate_proj"), &format!("{p}mlp.up_proj")], Lies { glu: true, ..Lies::default() });
        m.matrix(&n("down"), "own", &[&format!("{p}mlp.down_proj")], Lies::default());
        scan
    }
    /// The layers in the order they run, and where a round begins; what stands there.
    fn ring(&mut self, engine: &Engine, m: &mut Maker, st: &Tensors, f: &Files, loops: usize) -> Result<Vec<(usize, bool)>> {
        // (ComfyUI's one file has it below the planner's name)
        let pre = if st.has("text_encoders.lm.projection.weight") { "text_encoders.lm." } else { "" };
        let own = st.has(&format!("{pre}projection.weight"));
        if !own && f.weights.is_none() { return Ok((0..self.layers).map(|l| (l, false)).collect()); }
        let layout: Vec<usize> = f.ring["layout"].as_array().map_or(vec![self.layers / 3; 3], |a| a.iter().filter_map(|n| n.as_u64()).map(|n| n as usize).collect());
        let times = if loops > 0 { loops } else { f.ring["depth"].as_u64().unwrap_or(2) as usize };
        if layout.len() != 3 || layout.iter().sum::<usize>() != self.layers || layout[0] < 1 || layout[1] < 1 || !(1..=8).contains(&times) { bail!("the planner's loop: a layout of {layout:?} for {} layers", self.layers); }
        // (ComfyUI's one file says nothing of it)
        self.ortho = Some(if own { 1e-6 } else if f.ring["injection"] == "orthoinj" { f.ring["ortho_eps"].as_f64().unwrap_or(1e-6) as f32 } else { 0.0 });
        let (scale, decay) = if own {
            m.laid("loop.proj", "own", &[&format!("{pre}projection")], false, Laid { half: true, ..Laid::default() });
            let v = engine.values(st, &[&format!("{pre}scale"), &format!("{pre}decay")])?;
            (v[0].iter().map(|x| sixteen(*x)).collect::<Vec<_>>(), v[1].iter().map(|x| sixteen(*x)).collect::<Vec<_>>())
        } else {
            let path = f.weights.as_ref().expect("looked at above");
            let s = engine.tensors(path, &[])?;
            m.file("ring", path, &[], &[]);
            m.laid("loop.proj", "ring", &["projection"], false, Laid { half: true, ..Laid::default() });
            let v = engine.values(&s, &["log_a", "dt_bias"])?;
            // (functions in fp64, rounded once)
            let r = |x: f32, g: fn(f64) -> f64| g(f64::from(x)) as f32;
            let step: Vec<f32> = v[1].iter().map(|d| if *d > 20.0 { *d } else { r(r(*d, f64::exp), f64::ln_1p) }).collect();
            (step.iter().map(|s| sixteen(*s)).collect(), step.iter().zip(&v[0]).map(|(s, a)| sixteen(r(-s * r(*a, f64::exp), f64::exp))).collect())
        };
        if scale.len() != self.h || decay.len() != self.h { bail!("the loop's weights do not fit a width of {}", self.h); }
        m.data("loop.scale", &scale);
        m.data("loop.decay", &decay);
        if own && st.has(&format!("{pre}initial_state.weight")) { m.table("loop.first", "own", &[&format!("{pre}initial_state.weight")], None); }
        else if let Some(p) = &f.first { m.file("first", p, &[], &[]); m.table("loop.first", "first", &["initial_state"], None); }
        else { m.part("normals", "loop.first", json!({"rows": CONTEXT, "wide": self.h})); }
        let mut out: Vec<(usize, bool)> = (0..layout[0]).map(|l| (l, false)).collect();
        for _ in 0..times { out.extend((layout[0]..layout[0] + layout[1]).map(|l| (l, l == layout[0]))); }
        out.extend((layout[0] + layout[1]..self.layers).map(|l| (l, false)));
        Ok(out)
    }

    pub fn width(&self) -> usize { self.h }
    pub fn song(&self) -> Option<Among> { self.song }
    pub fn visits(&self) -> usize { self.visits.len() }
    /// The first n tokens of the vocabulary, or the run the model was loaded for.
    pub fn among(&self, lo: usize, n: usize) -> Result<Among> {
        if lo == 0 && n <= self.vocab { return Ok(Among { lo, n, a: 0, wide: self.vocab.next_multiple_of(32), whole: true }); }
        self.song.filter(|s| (s.lo, s.n) == (lo, n)).ok_or_else(|| korat_plugin::Error::new(format!("tokens {lo} to {} of a planner that was loaded for others", lo + n)))
    }
    fn counts(&self) -> (usize, usize) { (self.visits.iter().filter(|v| v.attn.is_some()).count(), self.visits.iter().filter(|v| v.lin.is_some()).count()) }
}

/// What reads along with a sequence's passes (`draft.rs`): behind which visits, through which matrices, into what.
#[derive(Clone, Debug, Default)]
pub struct Taps { pub at: Vec<usize>, pub of: Vec<String>, pub n: usize }

/// The rows a pass reads.
pub enum Input<'a> { Words(&'a [u32]), /** 16-bit values by twos, `[rows][h]` */ Rows(&'a [u32], usize) }

/// What of a pass is asked for: the best `k` of the tokens `among` behind some of its rows, or (k 0) these rows' numbers as they are.
#[derive(Clone, Copy, Debug)]
pub struct Best {
    pub among: Among,
    pub k: usize,
    /// of the run's tokens alone, whose places then count from its first on (else those of its first tile may stand among them)
    pub within: bool,
}
/// Numbers a head gives at a time (256 MB of them).
const HEAD: usize = 64 << 20;

/// A sequence of the planner's: its tokens so far, its pages and states on the card.
pub struct Sequence<'a> {
    pub engine: &'a Engine<'a>,
    pub lm: &'a Planner,
    pub m: &'a Model,
    /// tells its memory from that of another one of the call
    name: String,
    pub len: usize,
    kv: Pages,
    step: Option<(Best, Turn)>,
    /// steps that draw their tokens by themselves, by how many a plan has
    many: BTreeMap<usize, Several>,
    pub taps: Option<Taps>,
    /// a pass of several tokens of which some may be taken back: where it began, how many
    trial: Option<(usize, usize)>,
    /// there is memory for steps that draw by themselves
    draws: bool,
}
struct Turn { made: Made, id: At, pos: At, len: At, cs: At, table: At }
struct Several { best: Best, rule: Rule, made: Made, at: Vec<[At; 4]>, table: At, fed: Vec<[At; 2]>, theirs: At }
/// How a token is drawn on the engine's side (`writer.rs` has the rule).
#[derive(Clone, Debug, PartialEq)]
pub struct Rule { pub from: u32, pub to: u32, pub stops: Vec<u32>, pub top_k: usize, pub temperature: f32, pub top_p: f32, pub penalty: f32, pub window: usize }
/// The rows of a pass, as its ops are told of them.
struct Places { rows: usize, slot: At, pos: At, len: At, cs: At, table: At, runs: Option<[At; 2]>, x: At }

/// Of each row asked for: the best and where they stand among the head's outputs, or all numbers.
pub struct Scores { pub k: usize, pub val: Vec<f32>, pub idx: Vec<i32> }

impl Scores {
    /// The best of rows and behind them where they stand, as [`Rows::best_rows`] was told to lay them.
    pub fn of(mut val: Vec<f32>, b: &Best) -> Scores {
        if b.k == 0 { return Scores { k: b.among.wide, val, idx: Vec::new() }; }
        let k = b.k;
        let idx = val.split_off(val.len() / 2).iter().map(|v| v.to_bits() as i32).collect();
        Scores { k, val, idx }
    }
}

impl<'a> Sequence<'a> {
    /// ahead: tokens it is likely to have in all.
    pub fn new(engine: &'a Engine<'a>, lm: &'a Planner, m: &'a Model, name: &str, ahead: usize, taps: Option<Taps>) -> Result<Sequence<'a>> {
        let (attn, lin) = lm.counts();
        let net = Net { layers: attn, kv: HK, d: HD, ..Net::default() };
        let kv = Pages::new(&format!("{name}.kv"), &net, 1, CONTEXT, ahead.clamp(1, CONTEXT).div_ceil(64));
        let mut p = Plan::new();
        for (k, n) in [("conv", CONV_STATE), ("rec", STATE)] {
            let to = p.kept(&format!("{name}.{k}"), lin * n);
            p.zeros(&to, lin * n);
        }
        if let Some(t) = &taps { p.kept(&format!("{name}.taps"), PASS * t.n); }
        if taps.is_some() {
            for (k, n) in [("conv", CONV_STATE), ("rec", STATE), ("y", half(TRIAL * (CHANNELS + WIDE))), ("g", TRIAL * HEADS)] { p.kept(&format!("{name}.t{k}"), lin * n); }
        }
        engine.send(m, p)?;
        Ok(Sequence { engine, lm, m, name: name.into(), len: 0, kv, step: None, many: BTreeMap::new(), taps, trial: None, draws: false })
    }
    /// Gives its memory back.
    pub fn gone(mut self) -> Result {
        let mut p = Plan::new();
        let mut l = vec!["conv", "rec"];
        if self.taps.is_some() { l.extend(["taps", "tconv", "trec", "ty", "tg"]); }
        if self.draws { l.push("last"); }
        for k in l { p.let_go(&format!("{}.{k}", self.name)); }
        self.kv.gone(&mut p);
        self.engine.send(self.m, p)
    }
    fn at(&self, k: &str) -> At { At::from(format!("{}.{k}", self.name).as_str()) }
    /// What reads along read of the last pass, `[rows][n]` in fp32.
    pub fn tapped(&self) -> At { self.at("taps") }

    /// Plans that were made for a loop are to be made again.
    pub fn anew(&mut self) {
        self.step = None;
        self.many.clear();
    }
    /// From nothing again.
    pub fn restart(&mut self) -> Result {
        let mut p = Plan::new();
        let (_, lin) = self.lm.counts();
        for (k, n) in [("conv", CONV_STATE), ("rec", STATE)] { p.zeros(&self.at(k), lin * n); }
        self.engine.send(self.m, p)?;
        self.kv.drop(0);
        (self.len, self.trial) = (0, None);
        Ok(())
    }
    fn grow(&mut self, n: usize) -> Result {
        if self.len + n > CONTEXT { bail!("{} tokens do not fit the planner's context of {CONTEXT}", self.len + n); }
        self.kv.take(0, self.len + n);
        if !self.kv.grown() { return Ok(()); }
        let mut p = Plan::new();
        self.kv.ready(&mut p);
        self.anew();
        self.engine.send(self.m, p)
    }

    /// All visits over the rows x.
    fn layers(&self, p: &mut Plan, r: &Places, trial: bool) {
        let (lm, m) = (self.lm, r.rows);
        let (h, eps) = (lm.h, lm.eps);
        let x = &r.x;
        let g = Gated { rows: m, heads: HQ, kv: HK, turned: HD / 4, eps, cs: r.cs.clone(), slot: r.slot.clone(), pos: r.pos.clone(), len: r.len.clone(), runs: r.runs.as_ref().map(|r| (r[0].clone(), 1)) };
        let w = p.buffer(m * h);
        let mut first = true;
        for (i, v) in lm.visits.iter().enumerate() {
            let of = format!("lm.{}", v.l);
            let n = |k: &str| format!("{of}.{k}");
            if v.enter {
                let q = first.then(|| { let q = p.buffer(m * h); p.linear_full(x, "loop.proj", &q, m, false); q });
                p.loop_enter(x, q.as_ref(), &w, &r.pos, [m, h, CONTEXT], lm.ortho.unwrap_or(0.0));
                first = false;
            }
            if let Some(s) = v.lin {
                let (y, gates) = if trial { (self.at("ty").at(s * half(TRIAL * (CHANNELS + WIDE))), self.at("tg").at(s * TRIAL * HEADS)) } else { (p.buffer(half(m * (CHANNELS + WIDE))), p.buffer(m * HEADS)) };
                p.gdn_rows(x, &of, eps, &y, &gates, m);
                let d = Delta { of: &of, conv_state: self.at("conv").at(s * CONV_STATE), state: self.at("rec").at(s * STATE), slots: 1, eps };
                p.gdn(&d, &y, &gates, Some(x), m, r.runs.as_ref().map_or(Of::Steps(r.slot.clone(), m), |r| Of::Runs(r[1].clone(), 1)));
            } else if let Some(a) = v.attn {
                let (y, q) = (p.buffer(half(m * (2 * HQ + 2 * HK) * HD)), p.buffer(half(m * HQ * HD)));
                let pages = self.kv.layer(a, &r.table);
                p.linear(x, Some((At::from(n("n1").as_str()), eps)), &n("qkv"), &y, m, To::Half(0));
                p.keep_gated(&y, &of, &g, &q, &pages);
                p.attend_gated(&q, &y, &n("o"), x, &g, &pages);
            }
            p.mlp(x, Some((At::from(n("n2").as_str()), eps)), [&n("up"), &n("down")], x, m);
            if let Some(t) = &self.taps && let Some(k) = t.at.iter().position(|v| *v == i) { p.linear_full(x, &t.of[k], &self.tapped(), m, k > 0); }
        }
    }
    /// The head over n rows xl, which are fp32: their numbers `[n][wide]`.
    fn head(&self, p: &mut Plan, xl: &At, n: usize, a: &Among) -> At {
        let logits = p.buffer(n * a.wide);
        p.linear(xl, Some(("lm.norm".into(), self.lm.eps)), if a.whole { "head" } else { "run" }, &logits, n, To::Full(0));
        logits
    }
    /// ... the best of n of these rows and where they stand, or (k 0) the rows as they are.
    fn best(p: &mut Plan, logits: &At, n: usize, b: &Best, pass: usize) -> At {
        if b.k == 0 { return logits.clone(); }
        // (one behind the other: one copy brings both)
        let (val, a) = (p.buffer(2 * n * b.k), b.among);
        let (from, v) = if b.within { (a.a, a.n) } else { (0, a.a + a.n) };
        p.best_rows(&logits.at(from), [n, v, a.wide], b.k, &val, &val.at(n * b.k), pass);
        val
    }
    fn read(p: &mut Plan, at: &At, n: usize, b: &Best) { p.read(at, n * if b.k == 0 { b.among.wide } else { 2 * b.k }); }
    /// What a pass that was sent says of its rows.
    pub fn scores(&self, r: Running, b: &Best) -> Result<Scores> { Ok(Scores::of(self.engine.end(r)?.remove(0), b)) }

    /// One token.
    pub fn step(&mut self, token: u32, best: &Best) -> Result<Running> {
        self.trial = None;
        self.grow(1)?;
        let (at, cs) = (self.len as i32, turns(std::iter::once(self.len)));
        self.len += 1;
        if self.step.as_ref().is_none_or(|(b, _)| (b.among, b.k) != (best.among, best.k)) {
            let mut p = Plan::new();
            let (id, pos, len, turned, table, slot) = (p.input(&[0i32]), p.input(&[0i32]), p.input(&[1i32]), p.input(&cs), p.input(self.kv.table()), p.input(&[0i32]));
            let last = p.input(&[0i32]);
            let h = self.lm.h;
            let mut out = None;
            p.pass(1, Pass::Step, true, |p| {
                let (x, xl) = (p.buffer(h), p.buffer(h));
                p.word_rows("words", &id, &x, 1, true);
                self.layers(p, &Places { rows: 1, slot, pos: pos.clone(), len: len.clone(), cs: turned.clone(), table: table.clone(), runs: None, x: x.clone() }, false);
                p.take_rows(&x, &last, &xl, 1, h, 1);
                let l = self.head(p, &xl, 1, &best.among);
                out = Some(Self::best(p, &l, 1, best, 1));
            });
            Self::read(&mut p, out.as_ref().expect("a head"), 1, best);
            self.step = Some((*best, Turn { made: self.engine.made(self.m, p), id, pos, len, cs: turned, table }));
        }
        let t = &mut self.step.as_mut().expect("made just now").1;
        t.made.set(&t.id, &[token as i32]);
        t.made.set(&t.pos, &[at]);
        t.made.set(&t.len, &[at + 1]);
        t.made.set(&t.cs, &cs);
        t.made.set(&t.table, self.kv.table());
        self.engine.again(&mut t.made)
    }

    /// What comes before steps that draw by themselves: the token they begin with, and the last ones of the stage.
    pub fn begin(&mut self, token: u32, recent: &[u32], rule: &Rule) -> Result {
        let mut p = Plan::new();
        // (the last tokens, then the row of the one that is read next)
        let last = self.at("last");
        if !std::mem::replace(&mut self.draws, true) { p.kept(&format!("{}.last", self.name), LAST + half(self.lm.h)); }
        let id = p.input(&[token as i32]);
        p.word_rows("words", &id, &last.at(LAST), 1, false);
        let v = p.input(&lately(recent, rule.window));
        p.copy(&v, &last, LAST);
        self.engine.send(self.m, p)
    }
    /// As many tokens as there are numbers u, one behind the other: each step reads what the one before drew, so that nobody has to be asked in between, and the next such plan can stand behind this one.
    /// draft: what reads along with them.
    pub fn steps(&mut self, u: &[f64], best: &Best, rule: &Rule, mut draft: Option<&mut Drafter<'a>>) -> Result<Running> {
        let (n, h, a) = (u.len(), self.lm.h, best.among);
        if n == 0 || n > LAST || rule.window > LAST || best.k == 0 { bail!("{n} steps"); }
        self.trial = None;
        self.grow(n)?;
        if let Some(d) = &mut draft { d.beside(self, n)?; }
        let from = self.len;
        self.len += n;
        if self.many.get(&n).is_none_or(|s| (s.best.among, s.best.k) != (a, best.k) || s.rule != *rule) {
            let mut p = Plan::new();
            let (last, slot, first) = (self.at("last"), p.input(&[0i32]), p.input(&[0i32]));
            let row = last.at(LAST);
            let how = Drawn::of(&mut p, best, rule);
            let (table, theirs) = (p.input(self.kv.table()), p.input(draft.as_ref().map_or(&[0][..], |d| d.table())));
            let (mut at, mut fed) = (Vec::new(), Vec::new());
            for _ in 0..n {
                let (pos, len, cs, u) = (p.input(&[0i32]), p.input(&[1i32]), p.input(&[0f32; HD / 4]), p.input(&[0i32; 2]));
                let mut got = None;
                p.pass(1, Pass::Step, true, |p| {
                    let (x, xl) = (p.buffer(h), p.buffer(h));
                    p.wide_rows(&row, &x, [1, h]);
                    self.layers(p, &Places { rows: 1, slot: slot.clone(), pos: pos.clone(), len: len.clone(), cs: cs.clone(), table: table.clone(), runs: None, x: x.clone() }, false);
                    p.take_rows(&x, &first, &xl, 1, h, 1);
                    let l = self.head(p, &xl, 1, &a);
                    got = Some(Self::best(p, &l, 1, best, 1));
                });
                let val = got.expect("a head");
                let idx = val.at(best.k);
                if let Some(d) = &draft { fed.push(d.behind(&mut p, self, &theirs)); }
                how.draw(&mut p, [&val, &idx], &u, &last, "words");
                at.push([pos, len, cs, u]);
            }
            p.read(&last.at(LAST - n), n);
            self.many.insert(n, Several { best: *best, rule: rule.clone(), made: self.engine.made(self.m, p), at, table, fed, theirs });
        }
        let s = self.many.get_mut(&n).expect("made just now");
        for (i, ([pos, len, cs, at], u)) in s.at.iter().zip(u).enumerate() {
            let k = (from + i) as i32;
            s.made.set(pos, &[k]);
            s.made.set(len, &[k + 1]);
            s.made.set(cs, &turns(std::iter::once(from + i)));
            s.made.set(at, &bits(*u));
        }
        s.made.set(&s.table, self.kv.table());
        if let Some(d) = draft {
            s.made.set(&s.theirs, d.table());
            d.set(&mut s.made, &s.fed);
        }
        self.engine.again(&mut s.made)
    }

    /// Several rows, one behind the other. asked: runs of rows, one behind the other too, whose best are wanted, or whose numbers are. What is given comes in pieces: the first row of each, how many, what.
    /// trial: some of the rows may be taken back ([`Sequence::keep`]).
    pub fn rows(&mut self, input: Input, asked: &[(std::ops::Range<usize>, Best)], trial: bool) -> Result<Option<(Running, Vec<(usize, usize, Best)>)>> {
        let m = match &input { Input::Words(t) => t.len(), Input::Rows(_, n) => *n };
        if m == 0 || m > PASS || asked.iter().any(|a| a.0.end > m || a.0.is_empty()) || asked.windows(2).any(|a| a[0].0.end != a[1].0.start) || (trial && (m > TRIAL || self.taps.is_none())) { bail!("a pass of {m} rows"); }
        self.trial = None;
        self.grow(m)?;
        let (h, from) = (self.lm.h, self.len);
        let mut p = Plan::new();
        if trial {
            let (_, lin) = self.lm.counts();
            for (k, n) in [("conv", CONV_STATE), ("rec", STATE)] { p.copy(self.at(k), self.at(&format!("t{k}")), lin * n); }
            self.trial = Some((from, m));
        }
        let list = |a: usize, n: usize| (a as i32..(a + n) as i32).collect::<Vec<_>>();
        let (slot, pos, len, cs, table) = (p.input(&vec![0i32; m]), p.input(&list(from, m)), p.input(&list(from + 1, m)), p.input(&turns(from..from + m)), p.input(self.kv.table()));
        let runs = (m > 1).then(|| [p.input(&[0i32, 0, m as i32, from as i32]), p.input(&[0i32, 0, m as i32])]);
        let (first, all) = asked.first().zip(asked.last()).map_or((0, 0), |(a, b)| (a.0.start, b.0.end - a.0.start));
        let which = p.input(&if all > 0 { list(first, all) } else { vec![0] });
        let (ids, given) = match input { Input::Words(t) => (Some(p.input(&t.iter().map(|t| *t as i32).collect::<Vec<_>>())), None), Input::Rows(r, _) => (None, Some(p.input(r))) };
        let x = p.buffer(m * h);
        let mut out: Vec<(At, (usize, usize, Best))> = Vec::new();
        // (one row is a step, whose head stands in it)
        let step = m == 1;
        p.pass(m, if step { Pass::Step } else { Pass::Prompt }, true, |p| {
            if let Some(ids) = &ids { p.word_rows("words", ids, &x, m, true); }
            if let Some(g) = &given { p.wide_rows(g, &x, [m, h]); }
            self.layers(p, &Places { rows: m, slot, pos, len, cs, table, runs, x: x.clone() }, trial);
            if let (true, Some((_, b))) = (step, asked.first()) {
                let xl = p.buffer(h);
                p.take_rows(&x, &which, &xl, 1, h, 1);
                let l = self.head(p, &xl, 1, &b.among);
                out.push((Self::best(p, &l, 1, b, 1), (0, 1, *b)));
            }
        });
        self.len += m;
        if let (false, Some((_, b))) = (step, asked.first()) {
            // (the head reads all of them at once, or by nearly equal parts: how many rows a product has decides how it sums)
            let a = b.among;
            let per = all.div_ceil(all.div_ceil(HEAD.div_ceil(a.wide).max(256)));
            for from in (0..all).step_by(per) {
                let n = per.min(all - from);
                let xl = p.buffer(n * h);
                p.take_rows(&x, &which.at(from), &xl, n, h, m);
                let mut some = |p: &mut Plan| {
                    let l = self.head(p, &xl, n, &a);
                    for (r, b) in asked {
                        let (f, e) = (r.start.max(first + from), r.end.min(first + from + n));
                        if f < e { out.push((Self::best(p, &l.at((f - first - from) * a.wide), e - f, b, if n <= FEW { n } else { m }), (f, e - f, *b))); }
                    }
                };
                if n <= FEW { p.pass(n, Pass::Part, false, some); } else { some(&mut p); }
            }
        }
        if out.is_empty() { self.engine.send(self.m, p)?; return Ok(None); }
        for (o, (_, n, b)) in &out { Self::read(&mut p, o, *n, b); }
        Ok(Some((self.engine.start(self.m, p)?, out.into_iter().map(|o| o.1).collect())))
    }
    /// Of the last pass, a trial, the first n rows are the sequence's; the others were never there.
    pub fn keep(&mut self, n: usize) -> Result {
        let Some((from, all)) = self.trial.take().filter(|t| n > 0 && n <= t.1) else { bail!("{n} rows of a trial") };
        if n == all { return Ok(()); }
        self.len = from + n;
        let mut p = Plan::new();
        let (_, lin) = self.lm.counts();
        for (k, w) in [("conv", CONV_STATE), ("rec", STATE)] { p.copy(self.at(&format!("t{k}")), self.at(k), lin * w); }
        // (what goes into the states was kept: the rows that stay go in again, no layer is computed twice)
        let runs = p.input(&[0i32, 0, n as i32]);
        for v in &self.lm.visits {
            let Some(s) = v.lin else { continue };
            let d = Delta { of: &format!("lm.{}", v.l), conv_state: self.at("conv").at(s * CONV_STATE), state: self.at("rec").at(s * STATE), slots: 1, eps: self.lm.eps };
            p.gdn(&d, &self.at("ty").at(s * half(TRIAL * (CHANNELS + WIDE))), &self.at("tg").at(s * TRIAL * HEADS), None, n, Of::Runs(runs.clone(), 1));
        }
        self.engine.send(self.m, p)
    }
}
/// The two halves of an fp64 number.
pub fn bits(u: f64) -> [u32; 2] { [u.to_bits() as u32, (u.to_bits() >> 32) as u32] }
/// The last tokens as `draw_words` has them, [`LAST`] of them; -1: none.
pub fn lately(recent: &[u32], window: usize) -> Vec<i32> {
    let some = &recent[recent.len().saturating_sub(window)..];
    std::iter::repeat_n(-1, LAST - some.len()).chain(some.iter().map(|t| *t as i32)).collect()
}
/// A rule in a plan, for tokens that are drawn there.
pub struct Drawn { how: At, stops: Option<At>, n: usize, window: usize, k: usize, v: usize }
impl Drawn {
    pub fn of(p: &mut Plan, best: &Best, rule: &Rule) -> Drawn {
        let (f, a) = (|v: f32| v.to_bits() as i32, best.among);
        let how = p.input(&[a.lo as i32, a.a as i32, a.n as i32, rule.from as i32, rule.to as i32, rule.top_k as i32, f(rule.temperature), f(rule.top_p), f(rule.penalty)]);
        let stops = (!rule.stops.is_empty()).then(|| p.input(&rule.stops.iter().map(|t| *t as i32).collect::<Vec<_>>()));
        Drawn { how, stops, n: rule.stops.len(), window: rule.window, k: best.k, v: a.a + a.n }
    }
    /// A token of the best [val, idx] by the number u, behind the last ones in `to`; behind these then its row of a table.
    pub fn draw(&self, p: &mut Plan, [val, idx]: [&At; 2], u: &At, to: &At, table: &str) {
        p.op("draw_words", &[
            ("val", val.into()), ("idx", idx.into()), ("u", u.into()), ("rule", (&self.how).into()), ("stops", self.stops.clone().into()), ("to", to.into()), ("table", table.into()), ("k", self.k.into()), ("v", self.v.into()), ("last", LAST.into()),
            ("window", self.window.into()), ("stops_n", self.n.into()),
        ]);
    }
}
/// Tokens a penalty looks back at the most, and a plan of steps makes.
pub const LAST: usize = 128;
/// Rows of a trial at the most.
pub const TRIAL: usize = 8;
