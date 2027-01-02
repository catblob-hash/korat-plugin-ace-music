//!
use ace_music::decoder::SAMPLES;
use ace_music::dit::Z;
use ace_music::song::{Kind, Solver, Timeline, WINDOW, denoise, noise};

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let n = |i: usize| a[i].parse::<usize>().unwrap();
    let solver = Solver { kind: match a[3].as_str() { "midpoint" => Kind::Midpoint, "euler" => Kind::Euler, _ => Kind::Ab3 }, steps: n(4), shift: a[5].parse().unwrap(), from: 1.0 };
    let (tokens, first, redo, keep, hold) = (n(2), n(6), n(7), n(8), n(9));
    let token = |i: usize| ((i * 7919 + 13) % 32768) as f64;
    let song = |l: &mut Timeline, pcm: &mut Vec<f32>| {
        while let Some(w) = l.next(tokens, true) {
            let m = w.end - w.start;
            let z = &noise(WINDOW, 0x123456789ab)[..m * Z];
            let known = l.reference(&w).to_vec();
            let x = denoise(&solver, &known, w.locked(), z, &[], &mut |x, t| {
                (0..m * Z).map(|k| 0.3f32 * x[k] + 0.1f32 * (1.0 + t) * token(w.start + k / Z).cos() as f32 + if k >= Z { 0.05f32 * x[k - Z] } else { 0.0 }).collect()
            });
            let mut y = Vec::new();
            let (last, mut at, mut c0) = (m.saturating_sub(128), l.given() - w.start * SAMPLES, 0);
            loop {
                let e = m.min(c0 + 128);
                let end = SAMPLES * if c0 == last { e } else { e - 16 };
                while at < end {
                    let (i, j) = (at / SAMPLES - c0, at % SAMPLES);
                    let q = x[at / SAMPLES * Z + j % Z] * (1.0 + j as f32 / 4000.0) + 0.01f32 * i as f32;
                    y.extend([q, 0.5 * q]);
                    at += 1;
                }
                if c0 == last { break; }
                c0 = last.min(c0 + 96);
            }
            let from = l.given();
            pcm.extend(l.accept(&w, &x, y, from).unwrap());
        }
        pcm.extend(l.finish());
    };
    let mut l = Timeline::new(redo, first, hold);
    let mut pcm = Vec::new();
    song(&mut l, &mut pcm);
    let mut latent = l.latent().to_vec();
    if keep > 0 {
        let after = pcm.split_off(keep * SAMPLES * 2);
        let mut b = Timeline::new(redo, first, hold);
        b.branch(latent[..keep * Z].to_vec(), after);
        song(&mut b, &mut pcm);
        latent = b.latent().to_vec();
    }
    for (f, v) in [("latent", latent), ("pcm", pcm)] { std::fs::write(format!("{}/p_line_{f}.f32", a[1]), v.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).unwrap(); }
}
