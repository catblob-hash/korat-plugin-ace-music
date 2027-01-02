//! ear ENGINE DIR WINDOW STRIDE EDGE -> DIR/p_listen.i32
use ace_music::ear::{Windows, listen, projector};
use ace_music::lm::{Files, Planner};
use korat_plugin::line::Line;
use korat_plugin::model::Engine;
use korat_plugin::Json;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (d, n) = (&a[2], |i: usize| a[i].parse::<usize>().unwrap());
    let line = Line::new(&a[1]).unwrap();
    let engine = Engine::new(Box::new(&line));
    let read = |p: &str| -> Json { serde_json::from_slice(&std::fs::read(format!("{d}/{p}")).unwrap()).unwrap() };
    let ids: Vec<u32> = read("ids.json").as_array().unwrap().iter().map(|i| i.as_u64().unwrap() as u32).collect();
    let z: Vec<f32> = std::fs::read(format!("{d}/z_listen.f32")).unwrap().chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let go = || -> korat_plugin::Result {
        let f = Files { model: format!("{d}/lm/model.safetensors"), config: read("lm/config.json"), ring: read("lm/loop/config.json"), weights: Some(format!("{d}/lm/loop/weights.safetensors")), first: None, draft: None };
        let (lm, m) = Planner::load(&engine, "ear", &f, Json::Null, &[(format!("{d}/listen/lora.safetensors"), 1.0)], 2, Some((1040, 2048)))?;
        let p = projector(&engine, "projector", &format!("{d}/listen/projector.safetensors"), lm.width())?;
        let since = std::time::Instant::now();
        let t = listen(&engine, &lm, &m, &p, &z, &ids[..23], &ids[23..30], Windows { frames: n(3), apart: n(4), edge: n(5) })?;
        println!("{} frames heard in {:.0} ms", t.len(), since.elapsed().as_secs_f64() * 1e3);
        std::fs::write(format!("{d}/p_listen.i32"), t.iter().flat_map(|t| t.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
        Ok(())
    };
    go().unwrap_or_else(|e| panic!("{e:?}"));
}
