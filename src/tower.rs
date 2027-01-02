//! The transformer all networks of ACE-Music V1 Flash but its decoder and its planner are made of: Qwen3.5's layers (three with a Gated DeltaNet, one with gated attention of eight query heads of 256
//! on two key heads, a quarter of a head turned; SwiGLU) over one whole sequence that starts from nothing. Two ways to run it:
//!   * causal: the two text encoders;
//!   * both ways: the DiT. Every row sees every row in the attention; the Gated DeltaNet layers 1, 5, 9 .. go over the rows from the last to the first; and the last six layers read 16 learned keys
//!     and values a head for the rows from `audio` on, with the mixer's own query: turned and normed, or behind the convolution.
//!
//! After acemusic/backend/pytorch/dit_tower.py. The engine's own code does the same with `models/ace_flash_tower.cpp`.

use korat_plugin::model::{At, Engine, Maker, Ops, PAGE, Plan, Tensors, To};
use korat_plugin::{Result, bail, json};
use serde::{Deserialize, Serialize};

use crate::ops::{CHANNELS, CONV_STATE, Delta, HEADS, Laid, Of, Parts, Refine, Rows, STATE, WIDE, half};

/// Attention: heads of queries, of keys, their width, the pairs of a head that turn.
const HQ: usize = 8;
const HK: usize = 2;
const HD: usize = 256;
const TURN: usize = 32;
const DQ: usize = HQ * HD;
const DK: usize = HK * HD;
/// Learned keys of a head, and how many of the last layers read them.
const KEYS: usize = 16;
const REFINED: usize = 6;
/// Rows the feed-forward takes at a time: the gated rows of a long song would take gigabytes.
const CHUNK: usize = 8192;

/// Where value d of a head's q and k lies: the model turns the pairs (d, d + 32) for d < 32, the kernels the pairs (d, d + 128): the same head with its values in another order.
fn perm(d: usize) -> usize {
    if d < TURN { d } else if d < 2 * TURN { HD / 2 + d - TURN } else if d < HD / 2 + TURN { d - TURN } else { d }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Tower {
    name: String,
    pub d: usize,
    f: usize,
    both: bool,
    /// of every layer: a Gated DeltaNet, or attention
    scan: Vec<bool>,
    /// how much of what it reads of its learned keys goes onto a layer's rows
    refined: Vec<Option<f32>>,
    eps: f32,
}

impl Tower {
    pub fn name(&self) -> &str { &self.name }
    /// names: what stands in front of `layers.N.` in the file, which `m` knows as `file`. one: what a norm's weights lack.
    #[allow(clippy::too_many_arguments)]
    pub fn load(engine: &Engine, m: &mut Maker, st: &Tensors, file: &str, name: &str, names: &str, both: bool) -> Result<Tower> {
        let pre = |l: usize| format!("{names}layers.{l}.");
        let layers = (0..).take_while(|l| st.has(&format!("{}input_layernorm.weight", pre(*l)))).count();
        if layers == 0 { bail!("{names}layers.0 is not there: another file than ACE-Music V1 Flash's"); }
        let (d, f) = (st.shape(&format!("{}input_layernorm.weight", pre(0)))?.iter().product::<usize>(), st.shape(&format!("{}mlp.gate_proj.weight", pre(0)))?[0]);
        if d % 256 > 0 || f % 64 > 0 { bail!("{name}: layers of {d} and {f}"); }
        // the rows of [q_proj | k_proj | v_proj] in [q | k | v | gate]; q_proj: a head's 256 of q, then of its gate
        let mut to: Vec<i32> = Vec::new();
        for h in 0..HQ {
            to.extend((0..HD).map(|d| (h * HD + perm(d)) as i32));
            to.extend((0..HD).map(|d| (DQ + 2 * DK + h * HD + d) as i32));
        }
        for h in 0..HK { to.extend((0..HD).map(|d| (DQ + h * HD + perm(d)) as i32)); }
        to.extend((0..DK).map(|i| (DQ + DK + i) as i32));
        let mut t = Tower { name: name.into(), d, f, both, scan: Vec::new(), refined: Vec::new(), eps: 1e-6 };
        // (norms of a head and learned keys: their values in the kernels' order. All that is asked of the file, at once)
        let mut small: Vec<(String, String, usize)> = Vec::new();
        for l in 0..layers {
            let (p, n) = (pre(l), |k: &str| format!("{name}.{l}.{k}"));
            let scan = st.has(&format!("{p}linear_attn.A_log"));
            m.plus(&n("n1"), file, &format!("{p}input_layernorm.weight"), 1.0);
            m.plus(&n("n2"), file, &format!("{p}post_attention_layernorm.weight"), 1.0);
            if scan {
                let q = |k: &str| format!("{p}linear_attn.{k}");
                m.laid(&n("qkvz"), file, &[&q("in_proj_qkv"), &q("in_proj_z")], true, Laid::default());
                m.laid(&n("ab"), file, &[&q("in_proj_a"), &q("in_proj_b")], true, Laid { half: true, ..Laid::default() });
                m.laid(&n("o"), file, &[&q("out_proj")], true, Laid::default());
                for (k, of) in [("conv", "conv1d.weight"), ("decay", "A_log"), ("step", "dt_bias"), ("out", "norm.weight")] { m.vector(&n(k), file, &q(of), 0); }
            } else {
                let q = |k: &str| format!("{p}self_attn.{k}");
                m.laid(&n("qkvg"), file, &[&q("q_proj"), &q("k_proj"), &q("v_proj")], true, Laid { to: Some(&to), ..Laid::default() });
                m.laid(&n("o"), file, &[&q("o_proj")], true, Laid::default());
                small.extend([(n("qn"), q("q_norm.weight"), l), (n("kn"), q("k_norm.weight"), l)]);
            }
            m.laid(&n("up"), file, &[&format!("{p}mlp.gate_proj"), &format!("{p}mlp.up_proj")], true, Laid { glu: true, ..Laid::default() });
            m.laid(&n("down"), file, &[&format!("{p}mlp.down_proj")], true, Laid::default());
            if both && st.has(&format!("{p}refiner_scale")) { small.extend([(n("rkey"), format!("{p}refiner_key"), l), (n("rval"), format!("{p}refiner_value"), l), (String::new(), format!("{p}refiner_scale"), l)]); }
            else if both && l + REFINED >= layers { bail!("the weights have no refiner (layer {l}): an older file, whose sound is wrong; download them again"); }
            t.scan.push(scan);
            t.refined.push(None);
        }
        let got = engine.values(st, &small.iter().map(|s| s.1.as_str()).collect::<Vec<_>>())?;
        for ((name, of, l), v) in small.iter().zip(got) {
            if name.is_empty() {
                t.refined[*l] = v.first().copied();
                continue;
            }
            let norm = name.ends_with('n');
            if v.len() != if norm { HD } else { KEYS * WIDE } { bail!("{of}: {} values", v.len()); }
            let mut o = v.clone();
            if norm { for (d, x) in v.iter().enumerate() { o[perm(d)] = 1.0 + x; } }
            else if name.ends_with("rkey") && !t.scan[*l] { for (i, x) in v.iter().enumerate() { o[i / HD * HD + perm(i % HD)] = *x; } }
            m.data(name, &o);
        }
        Ok(t)
    }

    /// Every layer over the fp32 rows x `[rows][d]`, which are written over; -> where the rows lie then. audio: the refiner's first row; cs: [`turns`] of so many rows.
    pub fn run(&self, p: &mut Plan, x: At, rows: usize, audio: usize, cs: &At) -> At {
        let (m, d) = (rows, self.d);
        let pages = m.div_ceil(PAGE);
        let list = |n: usize| (0..n as i32).collect::<Vec<_>>();
        let (slot, pos, table) = (p.input(&vec![0i32; m]), p.input(&list(m)), p.input(&list(pages)));
        let back_ = p.input(&(0..m as i32).rev().collect::<Vec<_>>());
        let runs = p.input(&[0i32, 0, m as i32]);
        // (the last row a row sees: all; then of every sixteen the least and the largest)
        let hi = self.both.then(|| {
            let whole = m.div_ceil(16) * 16;
            p.input(&(0..whole + whole / 8).map(|i| if i >= m && i < whole { i } else { m - 1 } as i32).collect::<Vec<_>>())
        });
        let scans = self.scan.iter().filter(|s| **s).count();
        let state = p.buffer(scans * (CONV_STATE + STATE));
        p.zeros(&state, scans * (CONV_STATE + STATE));
        let mut at = [x, p.buffer(m * d)];
        let (y, g) = (p.buffer(half(m * (CHANNELS + WIDE))), p.buffer(m * HEADS));
        let (q, k, v, o) = (p.buffer(half(m * DQ)), p.buffer(half(pages * PAGE * DK)), p.buffer(half(pages * PAGE * DK)), p.buffer(half(m * DQ)));
        let (mut back, mut seen) = (false, 0);
        let turn = |p: &mut Plan, at: &mut [At; 2], back: &mut bool| {
            let [a, b] = at.clone();
            p.take_rows(&a, &back_, &b, m, d, m);
            *at = [b, a];
            *back = !*back;
        };
        for (l, scan) in self.scan.iter().enumerate() {
            let of = format!("{}.{l}", self.name);
            let n = |k: &str| format!("{of}.{k}");
            if back != (self.both && *scan && l % 2 == 1) { turn(p, &mut at, &mut back); }
            let x = at[0].clone();
            if *scan {
                p.gdn_rows(&x, &of, self.eps, &y, &g, m);
                let s = state.at(seen * (CONV_STATE + STATE));
                p.gdn(&Delta { of: &of, state: s.at(CONV_STATE), conv_state: s, slots: 1, eps: self.eps }, &y, &g, Some(&x), m, Of::Runs(runs.clone(), 1));
                seen += 1;
                if let Some(scale) = self.refined[l] {
                    // (the rows of the sound come first in a scan from the end)
                    let first = if back { 0 } else { audio };
                    p.refine_rows(x.at(first * d), y.clone(), CHANNELS + WIDE, &Refine { of: &of, scale, h: WIDE, d: 128, conv: true, before: first }, m - audio);
                }
            } else {
                p.linear(&x, Some((At::from(n("n1").as_str()), self.eps)), &n("qkvg"), &y, m, To::Half(0));
                self.attend(p, &of, m, [&y, cs, &slot, &pos, &table, &k, &v, &q, &o], hi.as_ref());
                p.linear(&o, None, &n("o"), &x, m, To::Onto(0));
                if let Some(scale) = self.refined[l] { p.refine_rows(x.at(audio * d), q.at(half(audio * DQ)), DQ, &Refine { of: &of, scale, h: DQ, d: HD, conv: false, before: 0 }, m - audio); }
            }
            for r in (0..m).step_by(CHUNK) {
                let to = x.at(r * d);
                p.mlp(&to, Some((At::from(n("n2").as_str()), self.eps)), [&n("up"), &n("down")], &to, CHUNK.min(m - r));
            }
        }
        if back { turn(p, &mut at, &mut back); }
        at[0].clone()
    }
    fn attend(&self, p: &mut Plan, of: &str, m: usize, [x, cs, slot, pos, table, k, v, q, y]: [&At; 9], hi: Option<&At>) {
        let norm = |k: &str| At::from(format!("{of}.{k}").as_str());
        p.op("attend_whole", &[
            ("x", x.into()), ("q_norm", norm("qn").into()), ("k_norm", norm("kn").into()), ("cs", cs.into()), ("slot", slot.into()), ("pos", pos.into()), ("table", table.into()), ("hi", hi.cloned().into()), ("k", k.into()), ("v", v.into()), ("q", q.into()), ("y", y.into()),
            ("rows", m.into()), ("heads", HQ.into()), ("kv_heads", HK.into()), ("d", HD.into()), ("pairs", TURN.into()), ("gate", true.into()), ("eps", self.eps.into()), ("scale", (1.0f32 / 16.0).into()),
        ]);
    }
}

/// What the rows of a sequence turn a head by, (cos, sin) times [`TURN`] a row.
pub fn turns(at: impl Iterator<Item = usize>) -> Vec<f32> {
    let freq: Vec<f32> = (0..TURN).map(|i| 1.0f32 / 1e7f64.powf(f64::from((2 * i) as f32 / (2 * TURN) as f32)) as f32).collect();
    at.flat_map(|r| freq.iter().map(move |f| f64::from(r as f32 * f)).flat_map(|a| [a.cos() as f32, a.sin() as f32]).collect::<Vec<_>>()).collect()
}

/// A linear of a chain ([`Parts::chain`](crate::ops::Parts::chain)).
pub fn part(w: &str, b: Option<&str>) -> korat_plugin::Json { json!({"w": w, "b": b}) }
