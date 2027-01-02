//! The ops this model has beside the kit's: rows of networks whose layers are Gated DeltaNets and gated attention in turns, and images of a sound (`engine/src/pipeline/row_ops_ace.cpp`,
//! `engine/src/kernels/sound_2d.cpp`).

use korat_plugin::model::{At, Field, Maker, Ops, Paged};
use korat_plugin::{Json, json};

/// Values of 16 bits by twos.
pub fn half(n: usize) -> usize { n.div_ceil(2) }

/// A Gated DeltaNet's numbers and its states: 16 heads of 128.
pub struct Delta<'a> { pub of: &'a str, pub conv_state: At, pub state: At, pub slots: usize, pub eps: f32 }
/// Its heads; the channels its convolution goes over, those of one of q, k, v and z; values of its two states.
pub const HEADS: usize = 16;
pub const WIDE: usize = HEADS * 128;
pub const CHANNELS: usize = 3 * WIDE;
pub const CONV_STATE: usize = 3 * CHANNELS;
pub const STATE: usize = HEADS * 128 * 128;

/// The rows of a pass: steps, one of a sequence each, or runs of a sequence's.
pub enum Of { Steps(At, usize), Runs(At, usize) }

/// What a row reads of 16 learned keys and values a head.
pub struct Refine<'a> { pub of: &'a str, pub scale: f32, pub h: usize, pub d: usize, pub conv: bool, pub before: usize }

/// A convolution over an image, and what goes with it.
#[derive(Clone, Default)]
pub struct Picture { pub t: usize, pub bins: usize, pub apart: usize, pub top: usize, pub left: usize, pub resid: Option<At>, pub snake: Option<At>, pub raw: Option<At>, pub y: Option<At> }

pub trait Rows: Ops {
    fn gdn_rows(&mut self, x: &At, of: &str, eps: f32, y: &At, g: &At, rows: usize) {
        let n = |k: &str| format!("{of}.{k}");
        self.op("gdn_rows", &[("x", x.into()), ("norm", At::from(n("n1").as_str()).into()), ("w", n("qkvz").as_str().into()), ("gates", n("ab").as_str().into()), ("y", y.into()), ("g", g.into()), ("rows", rows.into()), ("eps", eps.into())]);
    }
    /// x: where what comes of it goes; none: the states alone go on.
    fn gdn(&mut self, d: &Delta, y: &At, g: &At, x: Option<&At>, rows: usize, of: Of) {
        let n = |k: &str| format!("{}.{k}", d.of);
        let (slot, runs, steps, runs_n) = match of { Of::Steps(s, n) => (Some(s), None, n, 0), Of::Runs(r, n) => (None, Some(r), 0, n) };
        let part = |k: &str| Field::At(At::from(n(k).as_str()));
        let o = n("o");
        self.op("gdn", &[
            ("y", y.into()), ("g", g.into()), ("conv", part("conv")), ("decay", part("decay")), ("step", part("step")), ("norm", part("out")), ("conv_state", (&d.conv_state).into()), ("state", (&d.state).into()), ("slot", slot.into()), ("runs", runs.into()),
            ("w", if x.is_some() { o.as_str().into() } else { Field::None }), ("x", x.map_or(Field::None, Field::from)), ("rows", rows.into()), ("steps", steps.into()), ("runs_n", runs_n.into()), ("slots", d.slots.into()), ("keys", HEADS.into()),
            ("values", HEADS.into()), ("eps", d.eps.into()),
        ]);
    }
    fn refine_rows(&mut self, x: At, q: At, ldq: usize, r: &Refine, rows: usize) {
        let n = |k: &str| At::from(format!("{}.{k}", r.of).as_str());
        self.op("refine_rows", &[
            ("x", x.into()), ("q", q.into()), ("conv", r.conv.then(|| n("conv")).into()), ("key", n("rkey").into()), ("value", n("rval").into()), ("rows", rows.into()), ("ldq", ldq.into()), ("h", r.h.into()), ("d", r.d.into()), ("before", r.before.into()),
            ("scale", r.scale.into()), ("sharp", (1.0 / (r.d as f32).sqrt()).into()),
        ]);
    }
    /// Rows of x `[tall][h]` by their numbers.
    fn take_rows(&mut self, x: impl Into<At>, at: &At, y: &At, n: usize, h: usize, tall: usize) {
        self.op("take_rows", &[("x", x.into().into()), ("at", at.into()), ("y", y.into()), ("n", n.into()), ("h", h.into()), ("tall", tall.into())]);
    }
    /// Rows of a table that stays in its file, of 16-bit values, or these in fp32.
    fn word_rows(&mut self, table: &str, ids: &At, y: &At, n: usize, full: bool) {
        self.op("word_rows", &[("table", table.into()), ("ids", ids.into()), ("y", y.into()), ("n", n.into()), ("full", full.into())]);
    }
    fn linear_full(&mut self, x: &At, w: &str, y: &At, rows: usize, onto: bool) {
        self.op("linear_full", &[("x", x.into()), ("w", w.into()), ("y", y.into()), ("rows", rows.into()), ("onto", onto.into())]);
    }
    /// `y [rows][n] = (y +) x [rows][k] w' + b`, all in fp32.
    fn product(&mut self, x: impl Into<At>, w: &str, b: bool, y: impl Into<At>, [rows, n, k]: [usize; 3], onto: bool) {
        self.op("product", &[("x", x.into().into()), ("w", At::from(w).into()), ("b", b.then(|| At::from(format!("{w}.b").as_str())).into()), ("y", y.into().into()), ("rows", rows.into()), ("n", n.into()), ("k", k.into()), ("onto", onto.into())]);
    }
    #[allow(clippy::too_many_arguments)]
    fn snake_rows(&mut self, x: &At, x2: Option<&At>, ab: &str, raw: Option<&At>, y: &At, [rows, n]: [usize; 2], half: bool) {
        self.op("snake_rows", &[("x", x.into()), ("x2", x2.cloned().into()), ("ab", At::from(ab).into()), ("raw", raw.cloned().into()), ("y", y.into()), ("rows", rows.into()), ("n", n.into()), ("half", half.into())]);
    }
    /// A convolution over the image x `[t][bins][apart]` in fp16; back: a transposed one.
    fn picture(&mut self, x: At, w: &str, back: bool, p: Picture) {
        let b = At::from(format!("{w}.b").as_str());
        let mut f: Vec<(&str, Field)> = vec![("x", x.into()), ("w", w.into()), ("b", b.into()), ("resid", p.resid.into()), ("snake", p.snake.into()), ("raw", p.raw.into()), ("y", p.y.into()), ("t", p.t.into()), ("bins", p.bins.into()), ("ldc", p.apart.into())];
        if !back { f.extend([("top", p.top.into()), ("left", p.left.into())]); }
        self.op(if back { "spec_conv_transpose" } else { "spec_conv" }, &f);
    }
    /// Where a round of layers that run several times begins: `first`: p, the rows through a matrix, and the table of first states `[tall][h]`; else what the round before left.
    #[allow(clippy::too_many_arguments)]
    fn loop_enter(&mut self, x: &At, p: Option<&At>, w: &At, pos: &At, [rows, h, tall]: [usize; 3], eps: f32) {
        let n = |k: &str| At::from(format!("loop.{k}").as_str());
        self.op("loop_enter", &[
            ("x", x.into()), ("p", p.cloned().into()), ("w", w.into()), ("scale", n("scale").into()), ("decay", n("decay").into()), ("table", n("first").into()), ("pos", pos.into()), ("rows", rows.into()), ("h", h.into()), ("tall", tall.into()), ("eps", eps.into()),
        ]);
    }
    fn zeros(&mut self, y: &At, n: usize) { self.op("zeros", &[("y", y.into()), ("n", n.into())]); }
    /// The k best of the first v values of each row of x `[n][wide]`, in no order, and where they stand. pass: rows of the step they come from.
    fn best_rows(&mut self, x: &At, [n, v, wide]: [usize; 3], k: usize, val: &At, idx: &At, pass: usize) {
        self.op("best_rows", &[("x", x.into()), ("val", val.into()), ("idx", idx.into()), ("n", n.into()), ("v", v.into()), ("k", k.into()), ("ld", wide.into()), ("pass", pass.into())]);
    }
    /// The pages of [`Gated`] and the queries of rows `[q | gate][k | v]`.
    #[allow(clippy::too_many_arguments)]
    fn keep_gated(&mut self, x: &At, of: &str, r: &Gated, q: &At, p: &Paged) {
        let n = |k: &str| At::from(format!("{of}.{k}").as_str());
        self.op("keep_gated", &[
            ("x", x.into()), ("q_norm", n("qn").into()), ("k_norm", n("kn").into()), ("cs", (&r.cs).into()), ("slot", (&r.slot).into()), ("pos", (&r.pos).into()), ("table", (&p.table).into()), ("k", (&p.k).into()), ("v", (&p.v).into()), ("q", q.into()),
            ("rows", r.rows.into()), ("heads", r.heads.into()), ("kv_heads", r.kv.into()), ("turned", r.turned.into()), ("pages", p.pages.into()), ("slots", p.slots.into()), ("most", p.most.into()), ("eps", r.eps.into()),
        ]);
    }
    fn attend_gated(&mut self, q: &At, qkv: &At, w: &str, x: &At, r: &Gated, p: &Paged) {
        let step = r.runs.is_none();
        self.op("attend_gated", &[
            ("q", q.into()), ("qkv", qkv.into()), ("k", (&p.k).into()), ("v", (&p.v).into()), ("table", (&p.table).into()), ("slot", step.then(|| r.slot.clone()).into()), ("len", step.then(|| r.len.clone()).into()), ("runs", r.runs.as_ref().map(|x| x.0.clone()).into()),
            ("w", w.into()), ("x", x.into()), ("steps", if step { r.rows } else { 0 }.into()), ("runs_n", r.runs.as_ref().map_or(0, |x| x.1).into()), ("rows", r.rows.into()), ("heads", r.heads.into()), ("kv_heads", r.kv.into()), ("pages", p.pages.into()),
            ("slots", p.slots.into()), ("most", p.most.into()),
        ]);
    }
}
impl<T: Ops> Rows for T {}

/// The rows of a pass of gated attention: a step, or runs of (sequence, first row, rows, position).
pub struct Gated { pub rows: usize, pub heads: usize, pub kv: usize, pub turned: usize, pub eps: f32, pub cs: At, pub slot: At, pub pos: At, pub len: At, pub runs: Option<(At, usize)> }

/// The parts of a model that are the engine's to make, beside the kit's (`engine/src/pipeline/plan_parts.h`).
pub trait Parts {
    /// A matrix, or several one behind the other, of a network over whole sequences (`whole`) or of a language model's; to[r]: where row r goes.
    fn laid(&mut self, name: &str, file: &str, of: &[&str], whole: bool, how: Laid);
    /// A vector plus a number.
    fn plus(&mut self, name: &str, file: &str, of: &str, plus: f32);
    /// Linears without anything between them as one in fp32, the last one first; its bias, if one of them has any, is `<name>.b`.
    fn chain(&mut self, name: &str, file: &str, of: &[Json], rows: Option<&[i32]>);
    fn picture(&mut self, name: &str, file: &str, of: &str, back: Option<[usize; 2]>, bins: usize);
}
#[derive(Default)]
pub struct Laid<'a> { pub to: Option<&'a [i32]>, pub glu: bool, pub half: bool }
impl Parts for Maker {
    fn laid(&mut self, name: &str, file: &str, of: &[&str], whole: bool, how: Laid) {
        let mut j = json!({"file": file, "of": of, "use": if whole { "dit" } else { "llm" }, "glu": how.glu, "as": if how.half { "bf16" } else { "" }});
        if let Some(r) = how.to { j["rows"] = self.numbers(r); }
        self.part("laid", name, j);
    }
    fn plus(&mut self, name: &str, file: &str, of: &str, plus: f32) { self.part("sums", name, json!({"file": file, "of": of, "plus": plus})); }
    fn chain(&mut self, name: &str, file: &str, of: &[Json], rows: Option<&[i32]>) {
        let mut j = json!({"file": file, "of": of});
        if let Some(r) = rows { j["rows"] = self.numbers(r); }
        self.part("chains", name, j);
    }
    fn picture(&mut self, name: &str, file: &str, of: &str, back: Option<[usize; 2]>, bins: usize) {
        self.part("images", name, json!({"file": file, "of": of, "back": back.is_some(), "stride": back.unwrap_or([1, 1]), "bins": bins}));
    }
}
