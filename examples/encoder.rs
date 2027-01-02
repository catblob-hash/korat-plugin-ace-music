//! encoder ENGINE DIR: DIR/p_ms2.f32, p_low.f32
use ace_music::decoder::Decoder;
use ace_music::encoder::Encoder;
use korat_plugin::line::Line;
use korat_plugin::model::Engine;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let d = &a[2];
    let line = Line::new(&a[1]).unwrap();
    let engine = Engine::new(Box::new(&line));
    let floats = |f: &str| -> Vec<f32> { std::fs::read(format!("{d}/{f}.f32")).unwrap().chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect() };
    let write = |f: &str, v: &[f32]| std::fs::write(format!("{d}/p_{f}.f32"), v.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
    let go = || -> korat_plugin::Result {
        let (dec, dm) = Decoder::load(&engine, "decoder", &format!("{d}/decoder/weights.safetensors"))?;
        let (enc, m) = Encoder::load(&engine, "encoder", &format!("{d}/ms2.safetensors"))?;
        write("low", &dec.low(&engine, &dm, &floats("z_low"))?);
        let x = floats("sound");
        for _ in 0..2 {
            let since = std::time::Instant::now();
            write("ms2", &enc.encode(&engine, &m, (&dec, &dm), &x)?);
            println!("{:.2} s of sound encoded in {:.0} ms", x.len() as f64 / 96000.0, since.elapsed().as_secs_f64() * 1e3);
        }
        Ok(())
    };
    go().unwrap_or_else(|e| panic!("{e:?}"));
}
