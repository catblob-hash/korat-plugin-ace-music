//!
use ace_music::dit::{Dit, Texts, Z};
use korat_plugin::line::Line;
use korat_plugin::model::{Engine, Plan};
use korat_plugin::{Json, json};

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (d, n) = (&a[2], a[3].parse::<usize>().unwrap());
    let line = Line::new(&a[1]).unwrap();
    let engine = Engine::new(Box::new(&line));
    let precision = a.get(4).filter(|p| p.contains('/')).map_or(Json::Null, |p| { let (w, a) = p.split_once('/').unwrap(); json!({"w": w, "a": a}) });
    let t: f32 = a.get(5).map_or(0.7, |t| t.parse().unwrap());
    let times: usize = a.get(6).map_or(0, |t| t.parse().unwrap());
    let ids = |f: &str| -> Vec<u32> { serde_json::from_slice(&std::fs::read(format!("{d}/{f}.json")).unwrap()).unwrap() };
    let floats = |f: &str| -> Vec<f32> { std::fs::read(format!("{d}/{f}.f32")).unwrap().chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect() };
    let write = |f: &str, v: &[f32]| std::fs::write(format!("{d}/p_{f}.f32"), v.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
    let file = std::env::var("AF_FILE").unwrap_or(format!("{d}/dit/weights.safetensors"));
    let loras: Vec<(String, f32)> = std::env::var("AF_LORA").ok().map(|l| (l, std::env::var("AF_LORA_BY").map_or(1.0, |s| s.parse().unwrap()))).into_iter().collect();
    let go = || -> korat_plugin::Result {
        let (texts, tm) = Texts::load(&engine, "texts", &file, precision.clone())?;
        let states = texts.encode(&engine, &tm, [&ids("prompt"), &ids("lyrics")])?;
        let (dit, m) = Dit::load(&engine, "dit", &file, precision.clone(), &loras)?;
        let (codes, x) = (ids("codes"), floats("x"));
        let text = dit.front(&engine, &m, &states)?;
        let mut p = Plan::new();
        p.read(&"front".into(), text * 2048);
        write("cond", &engine.run(&m, p)?[0]);
        let time = dit.times(&engine, &m, &[t])?;
        let (_, other) = dit.base(&engine, &m, n)?;
        let mut p = Plan::new();
        dit.room(&mut p, text, n);
        engine.send(&m, p)?;
        let mut p = Plan::new();
        let w = dit.window(&mut p, text, &codes[..n], n, &other)?;
        engine.send(&m, p)?;
        let mut s = dit.step(&engine, &m, &w);
        let r = s.start(&engine, &x[..n * Z], &time[0])?;
        let (v, took) = engine.timed(r)?;
        write("v", &v[0]);
        println!("{} ops in {} launches, {:.2} ms, {:.0} MB", took.ops, took.launches, took.ms, took.peak_mb);
        let mut p = Plan::new();
        let w = dit.window(&mut p, text, &codes[..n - 1], n, &other)?;
        engine.send(&m, p)?;
        let mut s = dit.step(&engine, &m, &w);
        let odd = [&x[..(n - 1) * Z], dit.silence(&m, n - 1)].concat();
        write("v_odd", &{ let r = s.start(&engine, &odd, &time[0])?; engine.end(r)?.remove(0) });
        if times > 0 {
            line.turn();
            let text = dit.front(&engine, &m, &states)?;
            dit.base(&engine, &m, n)?;
            let mut p = Plan::new();
            dit.room(&mut p, text, n);
            engine.send(&m, p)?;
            let mut p = Plan::new();
            let w = dit.window(&mut p, text, &codes[..n], n, &other)?;
            engine.send(&m, p)?;
            let mut s = dit.step(&engine, &m, &w);
            let r = s.start(&engine, &x[..n * Z], &time[0])?;
            engine.end(r)?;
            let since = std::time::Instant::now();
            for _ in 0..times { let r = s.start(&engine, &x[..n * Z], &time[0])?; engine.end(r)?; }
            println!("{:.2} ms an evaluation", since.elapsed().as_secs_f64() * 1e3 / times as f64);
        }
        Ok(())
    };
    go().unwrap_or_else(|e| panic!("{e:?}"));
}
