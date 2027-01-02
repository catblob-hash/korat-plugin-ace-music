//! Every op of this model's with memory of just the size it says it needs, then with one value less for one of its fields: the first runs, the others are refused with words, and the engine goes on.
//!
use ace_music::decoder::Decoder;
use ace_music::dit::Dit;
use ace_music::encoder::Encoder;
use ace_music::lm::{Files, Planner};
use ace_music::ops::Rows;
use korat_plugin::Json;
use korat_plugin::line::Line;
use korat_plugin::model::{At, Engine, Field, Model, Ops, Plan};

#[derive(Clone)]
enum F { /** n numbers given */ In(usize), /** n values to write */ Out(usize), /** whole numbers */ Tab(Vec<i32>), /** a vector of the model's */ Own(&'static str), /** its matrix */ Mat(&'static str), N(usize), R(f32) }
use F::*;
/// An op, its fields, and tables that are wrong in themselves: (field, instead).
struct Try(&'static str, Vec<(&'static str, F)>, Vec<(&'static str, F)>);

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let d = &a[2];
    let line = Line::new(&a[1]).unwrap();
    let engine = Engine::new(Box::new(&line));
    let read = |p: &str| -> Json { serde_json::from_slice(&std::fs::read(format!("{d}/{p}")).unwrap()).unwrap() };
    let (mut ran, mut wrong) = (0, 0);
    let mut go = |m: &Model, all: Vec<Try>| {
        for Try(op, fields, bad) in all {
            let run = |fields: &[(&'static str, F)], off: Option<&str>| {
                let mut p = Plan::new();
                let mut f: Vec<(&str, Field)> = Vec::new();
                for (k, v) in fields {
                    let less = usize::from(off == Some(*k));
                    f.push((*k, match v {
                        In(n) => { let b = p.buffer(n - less); let x = p.input(&vec![0.25f32; n - less]); p.copy(&x, &b, n - less); b.into() }
                        Out(n) => p.buffer(n - less).into(),
                        Tab(t) => p.input(&t[..t.len() - less]).into(),
                        Own(w) => At::from(*w).at(less).into(),
                        Mat(w) => (*w).into(),
                        N(n) => (*n).into(),
                        R(x) => (*x).into(),
                    }));
                }
                p.op(op, &f);
                engine.run(m, p)
            };
            let mut said = |what: &str, good: bool, r: korat_plugin::Result<Vec<Vec<f32>>>| {
                ran += 1;
                if r.is_ok() != good { wrong += 1; }
                if r.is_ok() != good || good { println!("{} {op} {what}: {}", if r.is_ok() == good { "  " } else { "!!" }, r.map_or_else(|e| e.words().to_owned(), |_| "runs".into())); }
            };
            said("", true, run(&fields, None));
            for (k, v) in &fields { if matches!(v, In(_) | Out(_) | Tab(_) | Own(_)) { said(&format!("with a short {k}"), false, run(&fields, Some(k))); } }
            for (k, v) in bad {
                let f: Vec<_> = fields.iter().map(|x| if x.0 == k { (k, v.clone()) } else { x.clone() }).collect();
                said(&format!("with another {k}"), false, run(&f, None));
            }
        }
    };
    let list = |n: usize| (0..n as i32).collect::<Vec<_>>();
    let test = |e: korat_plugin::Error| -> ! { panic!("{e:?}") };

    // ---- the planner: rows of 512, 16 heads of 128 (state) and 8 of 256 (attention), 3088 words
    let f = Files { model: format!("{d}/lm/model.safetensors"), config: read("lm/config.json"), ring: read("lm/loop/config.json"), weights: Some(format!("{d}/lm/loop/weights.safetensors")), first: None, draft: None };
    let (_, m) = Planner::load(&engine, "planner", &f, Json::Null, &[], 2, Some((1040, 2048))).unwrap_or_else(|e| test(e));
    let (h, rows, wide, heads) = (512usize, 5usize, 4 * 2048usize, 16usize);
    let (conv, state) = (3 * 3 * 2048usize, 16 * 128 * 128usize);
    let t = &f.config["text_config"];
    let (hq, hk) = (t["num_attention_heads"].as_u64().unwrap() as usize, t["num_key_value_heads"].as_u64().unwrap() as usize);
    let (qkv, pool) = ((2 * hq + 2 * hk) * 128, 64 * hk * 128);
    let attn = |k: &'static str| -> &'static str { Box::leak(format!("lm.3.{k}").into_boxed_str()) };
    let rule = |to: i32| vec![1040, 0, 2048, 1040, to, 30, 1f32.to_bits() as i32, 0.9f32.to_bits() as i32, 1.1f32.to_bits() as i32];
    go(&m, vec![
        Try("gdn_rows", vec![("x", In(rows * h)), ("norm", Own("lm.0.n1")), ("w", Mat("lm.0.qkvz")), ("gates", Mat("lm.0.ab")), ("y", Out(rows * wide / 2)), ("g", Out(rows * heads)), ("rows", N(rows))], vec![("w", Mat("lm.0.o")), ("gates", Mat("words"))]),
        Try("gdn", vec![("y", In(rows * wide / 2)), ("g", In(rows * heads)), ("conv", Own("lm.0.conv")), ("decay", Own("lm.0.decay")), ("step", Own("lm.0.step")), ("norm", Own("lm.0.out")), ("conv_state", In(conv)), ("state", In(state)), ("runs", Tab(vec![0, 0, rows as i32])),
            ("w", Mat("lm.0.o")), ("x", In(rows * h)), ("rows", N(rows)), ("runs_n", N(1)), ("keys", N(heads)), ("values", N(heads))], vec![("runs", Tab(vec![1, 0, 5])), ("runs", Tab(vec![-1, 0, 5])), ("runs", Tab(vec![0, 1, 4])), ("runs", Tab(vec![0, 0, 6])), ("w", Mat("lm.0.down"))]),
        Try("keep_gated", vec![("x", In(rows * qkv)), ("q_norm", Own(attn("qn"))), ("k_norm", Own(attn("kn"))), ("cs", In(rows * 64)), ("slot", Tab(vec![0; rows])), ("pos", Tab(list(rows))), ("table", Tab(vec![0, -1])), ("k", In(pool)), ("v", In(pool)), ("q", Out(rows * hq * 128)),
            ("rows", N(rows)), ("heads", N(hq)), ("kv_heads", N(hk)), ("turned", N(64)), ("pages", N(1)), ("slots", N(1)), ("most", N(2))], vec![("pos", Tab(vec![0, 1, 2, 3, 64])), ("pos", Tab(vec![0, 1, 2, 3, -1])), ("slot", Tab(vec![0, 0, 0, 0, 1])), ("table", Tab(vec![1, -1])), ("table", Tab(vec![-1, 0]))]),
        Try("attend_gated", vec![("q", In(rows * hq * 128)), ("qkv", In(rows * qkv)), ("k", In(pool)), ("v", In(pool)), ("table", Tab(vec![0, -1])), ("runs", Tab(vec![0, 0, rows as i32, 0])), ("w", Mat(attn("o"))), ("x", In(rows * h)), ("runs_n", N(1)), ("rows", N(rows)), ("heads", N(hq)),
            ("kv_heads", N(hk)), ("pages", N(1)), ("slots", N(1)), ("most", N(2))], vec![("runs", Tab(vec![0, 0, 5, 60])), ("runs", Tab(vec![0, 0, 5, -1])), ("runs", Tab(vec![1, 0, 5, 0])), ("runs", Tab(vec![0, 0, 4, 0])), ("table", Tab(vec![3, -1])), ("w", Mat("lm.0.down"))]),
        Try("take_rows", vec![("x", In(7 * h)), ("at", Tab(vec![6, 0, 3])), ("y", Out(3 * h)), ("n", N(3)), ("h", N(h)), ("tall", N(7))], vec![("at", Tab(vec![0, 7, 0])), ("at", Tab(vec![0, -1, 0]))]),
        Try("word_rows", vec![("table", Mat("words")), ("ids", Tab(vec![0, 3087])), ("y", Out(h)), ("n", N(2))], vec![("ids", Tab(vec![0, 3088])), ("ids", Tab(vec![-1, 0])), ("table", Mat("lm.0.o"))]),
        Try("word_rows", vec![("table", Mat("words")), ("ids", Tab(vec![0, 3087])), ("y", Out(2 * h)), ("n", N(2)), ("full", N(1))], vec![]),
        Try("linear_full", vec![("x", In(rows * h)), ("w", Mat("loop.proj")), ("y", In(rows * h)), ("rows", N(rows)), ("onto", N(1))], vec![("w", Mat("words"))]),
        Try("loop_enter", vec![("x", Out(rows * h)), ("p", In(rows * h)), ("w", Out(rows * h)), ("scale", Own("loop.scale")), ("decay", Own("loop.decay")), ("table", Own("loop.first")), ("pos", Tab(list(rows))), ("rows", N(rows)), ("h", N(h)), ("tall", N(ace_music::lm::CONTEXT)), ("eps", R(1e-6))],
            vec![("pos", Tab(vec![0, 1, 2, 3, ace_music::lm::CONTEXT as i32])), ("pos", Tab(vec![0, 1, -2, 3, 4]))]),
        Try("best_rows", vec![("x", In(2 * 2048)), ("val", Out(2 * 40)), ("idx", Out(2 * 40)), ("n", N(2)), ("v", N(2048)), ("k", N(40)), ("ld", N(2048))], vec![("k", N(2049)), ("ld", N(2047))]),
        Try("zeros", vec![("y", Out(77)), ("n", N(77))], vec![]),
    ]);
    // (numbers that nobody vouches for are no places in a row)
    let draw = |best: bool, rule: Vec<i32>, last: usize| {
        let mut p = Plan::new();
        let (x, val, idx) = (p.input(&(0..2048).map(|i| (i * 37 % 2048) as f32 * 0.01).collect::<Vec<_>>()), p.buffer(40), p.buffer(40));
        if best { p.op("best_rows", &[("x", x.into()), ("val", (&val).into()), ("idx", (&idx).into()), ("n", 1usize.into()), ("v", 2048usize.into()), ("k", 40usize.into()), ("ld", 2048usize.into())]); }
        else { p.copy(&x, &val, 40); p.copy(&x.at(40), &idx, 40); }
        let (u, r, to) = (p.input(&[0i32, 0x3fd0_0000]), p.input(&rule), p.buffer(128 + h / 2));
        p.zeros(&to, last);
        p.op("draw_words", &[("val", val.into()), ("idx", idx.into()), ("u", u.into()), ("rule", r.into()), ("to", to.into()), ("table", "words".into()), ("k", 40usize.into()), ("v", 2048usize.into()), ("last", 128usize.into()), ("window", 50usize.into())]);
        engine.run(&m, p).is_ok()
    };
    let drawn = [draw(true, rule(3088), 128), !draw(false, rule(3088), 128), !draw(true, rule(3088)[..8].to_vec(), 128), { let mut r = rule(3088); r[0] = 1041; !draw(true, r, 128) }, { let mut r = rule(3088); r[2] = 2049; !draw(true, r, 128) }];
    println!("   draw_words: {drawn:?}");

    // ---- the networks over whole sequences
    let (_, m) = Dit::load(&engine, "dit", &format!("{d}/dit/weights.safetensors"), Json::Null, &[]).unwrap_or_else(|e| test(e));
    let (hq, hk, hd) = (8usize, 2usize, 256usize);
    let (ld, pool, seen) = ((2 * hq + 2 * hk) * hd, 64 * hk * hd / 2, [rows as i32 - 1; 5].into_iter().chain((5..16).chain([4, 4])).collect::<Vec<i32>>());
    let hi = seen.len();
    let mut over = seen.clone();
    over[2] = 16;
    go(&m, vec![
        Try("attend_whole", vec![("x", In(rows * ld / 2)), ("q_norm", Own("dit.3.qn")), ("k_norm", Own("dit.3.kn")), ("cs", In(rows * 64)), ("slot", Tab(vec![0; rows])), ("pos", Tab(list(rows))), ("table", Tab(vec![0])), ("k", In(pool)), ("v", In(pool)), ("q", Out(rows * hq * hd / 2)),
            ("y", Out(rows * hq * hd / 2)), ("rows", N(rows)), ("heads", N(hq)), ("kv_heads", N(hk)), ("d", N(hd)), ("pairs", N(32)), ("gate", N(1))], vec![("pos", Tab(vec![0, 1, 2, 3, 64])), ("table", Tab(vec![1])), ("slot", Tab(vec![0, 0, 1, 0, 0]))]),
        Try("attend_whole", vec![("x", In(rows * ld / 2)), ("q_norm", Own("dit.3.qn")), ("k_norm", Own("dit.3.kn")), ("cs", In(rows * 64)), ("slot", Tab(vec![0; rows])), ("pos", Tab(list(rows))), ("table", Tab(vec![0])), ("hi", Tab(seen)), ("k", In(pool)), ("v", In(pool)),
            ("q", Out(rows * hq * hd / 2)), ("y", Out(rows * hq * hd / 2)), ("rows", N(rows)), ("heads", N(hq)), ("kv_heads", N(hk)), ("d", N(hd)), ("pairs", N(32)), ("gate", N(1))], vec![("hi", Tab(over)), ("hi", Tab(vec![-1; hi]))]),
        Try("refine_rows", vec![("x", In(rows * 2048)), ("q", In((rows + 3) * 1024)), ("conv", In(4 * 2048)), ("key", In(16 * 2048)), ("value", In(16 * 2048)), ("rows", N(rows)), ("ldq", N(2048)), ("h", N(2048)), ("d", N(128)), ("before", N(3)), ("scale", R(0.3)), ("sharp", R(0.1))], vec![("ldq", N(2046))]),
        Try("mix", vec![("a", In(99)), ("b", In(99)), ("by", Tab(vec![0x3f80_0000, 0x3f00_0000])), ("y", Out(99)), ("n", N(99))], vec![]),
        Try("product", vec![("x", In(rows * 64)), ("w", In(48 * 64)), ("b", In(48)), ("y", In(rows * 48)), ("rows", N(rows)), ("n", N(48)), ("k", N(64)), ("onto", N(1))], vec![]),
    ]);

    // ---- images of a sound
    let (_, m) = Decoder::load(&engine, "decoder", &format!("{d}/decoder/weights.safetensors")).unwrap_or_else(|e| test(e));
    go(&m, vec![
        Try("snake_rows", vec![("x", In(rows * 128)), ("x2", In(rows * 128)), ("ab", In(256)), ("raw", Out(rows * 128)), ("y", Out(rows * 128)), ("rows", N(rows)), ("n", N(128))], vec![]),
        Try("linear_half", vec![("x", In(rows * 8192 / 2)), ("w", Mat("w2")), ("y", Out(rows * 8192)), ("rows", N(rows))], vec![]),
        Try("spec_conv", vec![("x", In(2 * 64 * 128 / 2)), ("w", Mat("out")), ("b", Own("out.b")), ("raw", Out(2 * 64 * 16 / 2)), ("t", N(2)), ("bins", N(64)), ("top", N(3))], vec![("w", Mat("7.up")), ("w", Mat("w2"))]),
        Try("spec_conv_transpose", vec![("x", In(2 * 64 * 128 / 2)), ("w", Mat("7.up")), ("b", Own("7.up.b")), ("resid", In(2 * 64 * 128 / 2)), ("y", Out(2 * 2 * 64 * 128 / 2)), ("t", N(2)), ("bins", N(64))], vec![("w", Mat("out"))]),
        Try("spec_fold", vec![("p", In(3 * 16 * 8)), ("y", Out(3 * 16)), ("b0", R(0.0)), ("b1", R(0.0)), ("t", N(3)), ("bins", N(16))], vec![]),
        Try("spec_ifft", vec![("l", In(4 * 2048)), ("r", In(4 * 2048)), ("turns", Own("turns")), ("window", Own("window")), ("y", Out(4 * 4096 * 2)), ("t", N(4))], vec![]),
        Try("overlap_add", vec![("y", In(4 * 4096 * 2)), ("inv", In(1920)), ("out", Out(2 * 1920)), ("t", N(4)), ("hop", N(480)), ("n", N(1920))], vec![]),
        Try("knee_sound", vec![("x", In(2 * 4800)), ("h", In(271)), ("y", Out(2 * 960)), ("n", N(4800)), ("from", N(960)), ("count", N(960)), ("half", N(135)), ("gain", R(0.5))], vec![("from", N(3841))]),
    ]);
    let (_, m) = Encoder::load(&engine, "encoder", &format!("{d}/ms2.safetensors")).unwrap_or_else(|e| test(e));
    go(&m, vec![
        Try("group_norm", vec![("x", In(24 * 96)), ("w", Own("d0.g1")), ("b", Own("d0.g1.b")), ("y", Out(24 * 96)), ("pixels", N(24)), ("channels", N(96)), ("groups", N(8)), ("silu", N(1))], vec![("groups", N(7))]),
        Try("conv_full", vec![("x", In(24 * 96)), ("w", Own("d0.w3")), ("b", Own("d0.w3.b")), ("y", Out(24 * 96)), ("t", N(3)), ("bins", N(8)), ("in", N(96)), ("out", N(96))], vec![("in", N(95))]),
        Try("host_rows", vec![("x", In(rows * 2048)), ("w", Mat("proj")), ("y", Out(rows * 640)), ("rows", N(rows)), ("act", N(1))], vec![("act", N(3))]),
    ]);
    println!("{ran} plans, {} wrong", wrong + drawn.iter().filter(|d| !**d).count());
}
