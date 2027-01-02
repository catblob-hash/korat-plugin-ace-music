//! The planner against the engine's own jobs (command "music" with "flash", "op": "write" and "song"): plan ENGINE JOB.json OUT.json [times]: the tokens go to OUT.json. A "write" with "until" is not tried.
use std::time::Instant;

use ace_music::draft::Drafter;
use ace_music::lm::{Files, Planner, Sequence};
use ace_music::writer::{How, Stage, Writer, music};
use korat_plugin::line::Line;
use korat_plugin::model::Engine;
use korat_plugin::{Json, Result, json};

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let line = Line::new(&a[1]).unwrap();
    let engine = Engine::new(Box::new(&line));
    let read = |p: &str| -> Json { std::fs::read(p).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or(Json::Null) };
    let j = read(&a[2]);
    let ids = |v: &Json| -> Vec<u32> { v.as_array().into_iter().flatten().map(|i| i.as_u64().unwrap() as u32).collect() };
    let go = || -> Result<Vec<u32>> {
        line.turn();
        let f = &j["flash"];
        let d = f["lm"].as_str().unwrap();
        let there = |p: String| std::path::Path::new(&p).exists().then_some(p);
        let files = Files {
            model: format!("{d}/model.safetensors"), config: read(&format!("{d}/config.json")), ring: read(&format!("{d}/loop/config.json")), weights: there(format!("{d}/loop/weights.safetensors")), first: there(format!("{d}/loop/initial_state.safetensors")),
            draft: f["drafter"].as_str().map(|d| (format!("{d}/model.safetensors"), read(&format!("{d}/config.json")))),
        };
        let write = j["op"] == "write";
        let (first, count, s) = (j["first"].as_u64().unwrap_or(0) as u32, j["codes"].as_u64().unwrap_or(0) as u32, &j["sampling"]);
        let n = |k: &str, d: f64| s[k].as_f64().unwrap_or(d);
        let (from, to) = if write { let r = ids(&j["ids"]); (r[0], r[1]) } else { (first, first + count) };
        let how = How { temperature: n("temperature", 1.0) as f32, top_k: n("top_k", if write { 30.0 } else { 100.0 }) as usize, top_p: n("top_p", if write { 0.9 } else { 0.95 }) as f32, penalty: n("penalty", if write { 1.0 } else { 1.2 }) as f32, window: n("window", if write { 0.0 } else { 50.0 }) as usize };
        let stage = Stage { prefix: ids(&j["tokens"]), done: ids(&j["done"]), limit: j["limit"].as_u64().unwrap() as usize, from, to, stops: ids(&j["stops"]), how, seed: j["seed"].as_u64().unwrap_or(0) };
        let loras: Vec<(String, f32)> = f["lm_loras"].as_array().into_iter().flatten().map(|l| (l["path"].as_str().unwrap().to_owned(), l["strength"].as_f64().unwrap_or(1.0) as f32)).collect();
        let run = stage.run();
        let (lm, m) = Planner::load(&engine, "planner", &files, j["precision"]["lm"].clone(), &loras, j["loops"].as_u64().unwrap_or(0) as usize, (!write).then_some(run))?;
        let since = Instant::now();
        let ahead = stage.prefix.len() + stage.limit.min(2000);
        let mut seq = Sequence::new(&engine, &lm, &m, "lm", ahead, lm.draft.as_ref().map(|d| d.taps()))?;
        let mut draft = match &lm.draft { Some(d) => Some(Drafter::new(&engine, &m, d, ahead)), None => None };
        let mut w = Writer::new(&mut seq, stage, draft.as_mut())?;
        let out = if write { while w.next()?.is_some() {} w.tokens().to_vec() } else { music(&mut w, first, &mut |_, _| Ok(()))? };
        let (ms, k) = (since.elapsed().as_secs_f64() * 1e3, w.stats);
        println!("{} tokens in {ms:.1} ms, {:.3} ms a pass, {k:?}, ended by {:?}; {:?}", out.len(), ms / k.steps as f64, w.stopped(), line.runs());
        Ok(out)
    };
    let mut out = Vec::new();
    for _ in 0..a.get(4).map_or(1, |n| n.parse().unwrap()) { out = go().unwrap_or_else(|e| panic!("{e:?}")); }
    std::fs::write(&a[3], json!(out).to_string()).unwrap();
}
