//! Songs out of their tokens, against the engine's own job (command "music" with "flash", "op": "song", "music": tokens): render ENGINE JOB.json OUT, where the job is the engine's; its sound goes to
//! OUT.f32, its latent to OUT.latent. JOB.json may have several, each run in turn, the last one's numbers printed.
use std::time::Instant;

use ace_music::decoder::Decoder;
use ace_music::dit::{Dit, Texts};
use ace_music::render::{Heard, Renderer, whole};
use ace_music::sample::Sampler;
use ace_music::song::{CONTEXT, Kind, Solver, Timeline, WINDOW};
use korat_plugin::line::Line;
use korat_plugin::model::Engine;
use korat_plugin::{Json, Result};

struct Out { all: Vec<f32>, since: Instant, first: Option<f64> }
impl Heard for Out {
    fn step(&mut self, _: usize, _: usize) -> Result { Ok(()) }
    fn sound(&mut self, p: &[f32]) -> Result { self.first.get_or_insert(self.since.elapsed().as_secs_f64() * 1e3); self.all.extend_from_slice(p); Ok(()) }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let line = Line::new(&a[1]).unwrap();
    let engine = Engine::new(Box::new(&line));
    let j: Json = serde_json::from_slice(&std::fs::read(&a[2]).unwrap()).unwrap();
    let floats = |f: &str| -> Vec<f32> { std::fs::read(f).unwrap().chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect() };
    let write = |f: &str, v: &[f32]| std::fs::write(f, v.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
    let ids = |v: &Json| -> Vec<u32> { v.as_array().unwrap().iter().map(|i| i.as_u64().unwrap() as u32).collect() };
    let go = |last: bool| -> Result {
        line.turn();
        let since = Instant::now();
        let mut out = Out { all: Vec::new(), since, first: None };
        let (f, p) = (&j["flash"], &j["precision"]);
        let s = |v: &Json| v.as_str().unwrap().to_owned();
        let (texts, tm) = Texts::load(&engine, &format!("texts{}", p["text"]), &s(&f["dit"]), p["text"].clone())?;
        let states = texts.encode(&engine, &tm, [&ids(&j["prompt"]), &ids(&j["lyrics"])])?;
        let loras: Vec<(String, f32)> = f["dit_loras"].as_array().into_iter().flatten().map(|l| (s(&l["path"]), l["strength"].as_f64().unwrap_or(1.0) as f32)).collect();
        let (dit, m) = Dit::load(&engine, &format!("dit{}{loras:?}", p["dit"]), &s(&f["dit"]), p["dit"].clone(), &loras)?;
        let (dec, dm) = Decoder::load(&engine, "decoder", &s(&f["decoder"]))?;
        let codes = ids(&j["music"]);
        let solver = Solver { kind: match j["solver"].as_str() { Some("euler") => Kind::Euler, Some("ab3") => Kind::Ab3, _ => Kind::Midpoint }, steps: j["steps"].as_u64().unwrap_or(16) as usize, shift: j["shift"].as_f64().unwrap_or(1.0) as f32, from: 1.0 };
        let (seed, n) = (j["seed"].as_u64().unwrap_or(0), |k: &str, d: usize| j[k].as_u64().map_or(d, |v| v as usize));
        let latent = if j["streaming"] == false {
            let mut sampler = Sampler::new(&engine, &dit, &m, &states, codes.len() + 1)?;
            whole(&engine, &mut sampler, (&dec, &dm), &solver, &codes, seed, &mut out)?
        } else {
            let sampler = Sampler::new(&engine, &dit, &m, &states, WINDOW)?;
            let mut r = Renderer::new(&engine, sampler, (&dec, &dm), solver, Timeline::new(n("redo", 16), n("first_window", WINDOW), n("hold", CONTEXT)), seed);
            r.windows(&codes, true, &mut out)?;
            r.line.latent().to_vec()
        };
        println!("{} frames in {:.1} ms, the first sound after {:.1}: {:?}", codes.len(), since.elapsed().as_secs_f64() * 1e3, out.first.unwrap_or(0.0), line.runs());
        if last { write(&format!("{}.f32", a[3]), &out.all); write(&format!("{}.latent", a[3]), &latent); }
        let _ = floats;
        Ok(())
    };
    for last in [false, false, true] { go(last).unwrap_or_else(|e| panic!("{e:?}")); }
}
