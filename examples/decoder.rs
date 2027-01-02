//! decoder ENGINE DIR FRAMES [times]: DIR/p_pcm.f32, p_pieces.f32 (all of
//! z.f32's first FRAMES through chunks), with DIR/z_low.f32 p_low.f32
use ace_music::decoder::{Decoder, SAMPLES};
use ace_music::dit::Z;
use korat_plugin::line::Line;
use korat_plugin::model::Engine;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (d, n) = (&a[2], a[3].parse::<usize>().unwrap());
    let times: usize = a.get(4).map_or(0, |t| t.parse().unwrap());
    let line = Line::new(&a[1]).unwrap();
    let engine = Engine::new(Box::new(&line));
    let floats = |f: &str| -> Option<Vec<f32>> { Some(std::fs::read(format!("{d}/{f}.f32")).ok()?.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()) };
    let write = |f: &str, v: &[f32]| std::fs::write(format!("{d}/p_{f}.f32"), v.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
    let file = std::env::var("AF_FILE").unwrap_or(format!("{d}/decoder/weights.safetensors"));
    let go = || -> korat_plugin::Result {
        let (dec, m) = Decoder::load(&engine, "decoder", &file)?;
        let z = floats("z").unwrap();
        let z = &z[..n * Z];
        let few = &z[..n.min(128) * Z];
        let r = dec.chunk(&engine, &m, few, [0, few.len() / Z * SAMPLES])?;
        let (v, took) = engine.timed(r)?;
        write("pcm", &v[0]);
        println!("{} ops in {} launches, {:.2} ms, {:.0} MB", took.ops, took.launches, took.ms, took.peak_mb);
        let mut all = Vec::new();
        let since = std::time::Instant::now();
        dec.pieces(&engine, &m, z, 0, &mut |p| { all.extend(p); Ok(()) })?;
        println!("{n} frames in {:.2} ms", since.elapsed().as_secs_f64() * 1e3);
        write("pieces", &all);
        for _ in 0..times {
            let since = std::time::Instant::now();
            for _ in 0..10 { let r = dec.chunk(&engine, &m, few, [0, few.len() / Z * SAMPLES])?; engine.end(r)?; }
            println!("{:.2} ms a chunk", since.elapsed().as_secs_f64() * 1e2);
        }
        if let Some(z) = floats("z_low") { write("low", &dec.low(&engine, &m, &z)?); }
        Ok(())
    };
    go().unwrap_or_else(|e| panic!("{e:?}"));
}
