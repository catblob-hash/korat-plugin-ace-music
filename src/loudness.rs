//! What ACE-Music's own program does to a finished song before it saves or plays it (acemusic/audio_output.py of github.com/ACE-Music/ACE-Music-V1-Flash, Apache-2.0): one gain to
//! -16 LUFS (BS.1770, gated) and a knee that keeps peaks below full scale, worked out at four times the rate. 48 kHz stereo, samples one beside the other.
use korat_plugin::model::{Engine, Model, Ops, Plan};
use korat_plugin::{Result, bail};

const HOP: usize = 4800;
const TARGET: f64 = -16.0;
/// The two sections of the K-weighting at 48 kHz: b0 b1 b2, a1 a2.
const K_WEIGHT: [[f64; 5]; 2] = [[1.53512485958697, -2.69169618940638, 1.19839281085285, -1.69065929318241, 0.73248077421585], [1.0, -2.0, 1.0, -1.99004745483398, 0.99007225036621]];
/// Louder than this no decoder's sound is: such samples (and those that are no numbers) are bridged, up to a tenth of a second in a row.
const MOST: f32 = 32.0;
const HALF: usize = 135;

/// Runs of broken samples of a channel, made straight between their neighbours.
fn mend(x: &mut [f32]) -> Result<()> {
    let n = x.len() / 2;
    for c in 0..2 {
        let mut i = 0;
        while i < n {
            if x[2 * i + c].abs() <= MOST {
                i += 1;
                continue;
            }
            let from = i;
            while i < n && !(x[2 * i + c].abs() <= MOST) {
                i += 1;
            }
            if i - from > HOP || i - from == n {
                bail!("the decoder's sound is broken from {:.3} to {:.3} s", from as f64 / 48e3, i as f64 / 48e3);
            }
            let (a, b) = (if from > 0 { f64::from(x[2 * (from - 1) + c]) } else { 0.0 }, if i < n { f64::from(x[2 * i + c]) } else { 0.0 });
            for k in from..i {
                x[2 * k + c] = (a + (b - a) * (k + 1 - from) as f64 / (i + 1 - from) as f64) as f32;
            }
        }
    }
    Ok(())
}

/// The gain that brings a song to -16 LUFS; 1 for silence.
pub fn track_gain(x: &[f32]) -> f64 {
    if x.len() < 2 {
        return 1.0;
    }
    let mut state = [[[0f64; 2]; 2]; 2];
    let (mut energies, mut sum, mut k) = (vec![], 0f64, 0);
    let n = (x.len() / 2).max(4 * HOP);
    for i in 0..n / HOP * HOP {
        let mut p = 0f64;
        if 2 * i + 1 < x.len() {
            for c in 0..2 {
                let mut v = f64::from(x[2 * i + c]);
                for (s, z) in K_WEIGHT.iter().zip(state.iter_mut()) {
                    let y = s[0] * v + z[c][0];
                    z[c] = [s[1] * v - s[3] * y + z[c][1], s[2] * v - s[4] * y];
                    v = y;
                }
                p += v * v;
            }
        }
        sum += p;
        k += 1;
        if k == HOP {
            energies.push(sum / HOP as f64);
            (sum, k) = (0.0, 0);
        }
    }
    let audible: Vec<f64> = energies.windows(4).map(|w| w.iter().sum::<f64>() * 0.25).filter(|b| *b > 10f64.powf((-70.0 + 0.691) / 10.0)).collect();
    if audible.is_empty() {
        return 1.0;
    }
    let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
    let least = mean(&audible) * 0.1;
    let gated: Vec<f64> = audible.into_iter().filter(|b| *b >= least).collect();
    10f64.powf((TARGET - (-0.691 + 10.0 * mean(&gated).log10())) / 20.0)
}

/// Four times the rate: a sinc of 32 zero crossings under a cosine's square.
fn taps() -> Vec<f32> {
    (0..=2 * HALF)
        .map(|i| {
            let p = (i as f64 - HALF as f64) * (0.95 / 4.0);
            let sinc = if p == 0.0 { 1.0 } else { (std::f64::consts::PI * p).sin() / (std::f64::consts::PI * p) };
            (sinc * (p.clamp(-32.0, 32.0) * std::f64::consts::PI / 64.0).cos().powi(2) * (0.95 / 4.0)) as f32
        })
        .collect()
}

/// Samples a launch bends.
const PIECE: usize = 1 << 20;

/// The song as it is saved, and the gain it got.
pub fn master(engine: &Engine, m: &Model, mut x: Vec<f32>) -> Result<(Vec<f32>, f32)> {
    mend(&mut x)?;
    let (gain, n) = (track_gain(&x) as f32, x.len() / 2);
    if n == 0 { return Ok((x, gain)); }
    let mut p = Plan::new();
    let (h, sound, y) = (p.input(&taps()), p.input(&x), p.buffer(2 * n));
    for from in (0..n).step_by(PIECE) {
        p.op("knee_sound", &[("x", (&sound).into()), ("h", (&h).into()), ("y", y.at(2 * from).into()), ("n", n.into()), ("from", from.into()), ("count", PIECE.min(n - from).into()), ("half", HALF.into()), ("gain", gain.into())]);
    }
    p.read(&y, 2 * n);
    Ok((engine.run(m, p)?.remove(0), gain))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn broken_samples_are_bridged() {
        let mut x = vec![0.5f32; 2000];
        (x[200], x[202], x[1]) = (f32::NAN, 1e9, -40.0);
        mend(&mut x).unwrap();
        assert!(x[200] == 0.5 && x[202] == 0.5 && x[1] == 0.25);
        assert!(mend(&mut [f32::INFINITY; 20]).is_err());
        assert_eq!(track_gain(&[0.0; 96_000]), 1.0);
    }
}
