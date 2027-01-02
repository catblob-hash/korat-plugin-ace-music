//! What a song leaves for the one that goes on from it: its latent as a text, its sound at the decoder's rate.

use korat_plugin::{Audio, Error, Result, bail};
use korat_speech::pcm;

use crate::dit::Z;

/// The latent `[frames][128]` of a song, what its sound was multiplied with before it was given out, and which prompt it had ([`mark`]; 0: nobody knows).
#[derive(Clone, Debug, PartialEq)]
pub struct Latent { pub values: Vec<f32>, pub gain: f32, pub prompt: u64 }
/// A prompt as a number (FNV-1a): a song that goes on or is sung anew keeps its plan's caption as long as the prompt is the one it was made with.
pub fn mark(prompt: &str) -> u64 { prompt.bytes().fold(0xcbf2_9ce4_8422_2325, |h, b| (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)) }

/// The first word of the text: what it is, 128 values a frame, 25 frames a second.
const HEAD: &str = "ace-music-v1-flash";
const LETTERS: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

impl Latent {
    pub fn frames(&self) -> usize { self.values.len() / Z }
    /// A line that says what it is, then the numbers (fp32, the lowest byte first) in base64.
    pub fn write(&self) -> String {
        let mut s = format!("{HEAD} {} {:08x} {:016x}\n", self.frames(), self.gain.to_bits(), self.prompt);
        let b: Vec<u8> = self.values.iter().flat_map(|v| v.to_le_bytes()).collect();
        s.reserve(b.len().div_ceil(3) * 4);
        for c in b.chunks(3) {
            let n = u32::from(c[0]) << 16 | u32::from(c.get(1).copied().unwrap_or(0)) << 8 | u32::from(c.get(2).copied().unwrap_or(0));
            for k in 0..4 { s.push(if k <= c.len() { char::from(LETTERS[(n >> (18 - 6 * k) & 63) as usize]) } else { '=' }); }
        }
        s
    }
    pub fn read(s: &str) -> Result<Latent> {
        let no = || Error::new("the latent that came in is none of a song of ACE-Music V1 Flash");
        let (head, body) = s.trim().split_once('\n').ok_or_else(no)?;
        let mut w = head.split_whitespace();
        if w.next() != Some(HEAD) { return Err(no()); }
        let frames: usize = w.next().and_then(|n| n.parse().ok()).ok_or_else(no)?;
        let gain = w.next().and_then(|g| u32::from_str_radix(g, 16).ok()).map(f32::from_bits).filter(|g| g.is_finite() && *g > 0.0).ok_or_else(no)?;
        let prompt = w.next().map_or(Ok(0), |p| u64::from_str_radix(p, 16)).map_err(|_| no())?;
        let (mut b, mut n, mut bits) = (Vec::with_capacity(body.len() / 4 * 3), 0u32, 0);
        for c in body.bytes().filter(|c| !c.is_ascii_whitespace() && *c != b'=') {
            let v = match c { b'A'..=b'Z' => c - b'A', b'a'..=b'z' => c - b'a' + 26, b'0'..=b'9' => c - b'0' + 52, b'+' => 62, b'/' => 63, _ => return Err(no()) };
            (n, bits) = (n << 6 | u32::from(v), bits + 6);
            if bits >= 8 { bits -= 8; b.push((n >> bits) as u8); }
        }
        let values: Vec<f32> = b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        if values.len() != frames * Z || frames == 0 || values.iter().any(|v| !v.is_finite()) { return Err(no()); }
        Ok(Latent { values, gain, prompt })
    }
}

/// A sound as two channels side by side (one: twice), at the decoder's rate.
pub fn stereo(a: &Audio, rate: u32) -> Result<Vec<f32>> {
    let c = a.channels.max(1);
    let one = |k: usize| pcm::resample_kept(&a.samples.iter().skip(k).step_by(c).copied().collect::<Vec<_>>(), a.rate, rate);
    let left = one(0);
    let right = if c > 1 { one(1) } else { left.clone() };
    if left.is_empty() || left.iter().chain(&right).all(|v| v.abs() < 1e-6) { bail!("nothing is to be heard in the source sound"); }
    Ok(left.iter().zip(&right).flat_map(|(l, r)| [*l, *r]).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_latent_comes_back() {
        for n in [1, 2, 3] {
            let l = Latent { values: (0..n * Z).map(|i| (i as f32 * 1.7).sin() * 3.0).collect(), gain: 0.37, prompt: mark("a song") };
            assert_eq!(Latent::read(&l.write()).unwrap(), l);
        }
        for bad in ["", "ace-music-v1-flash 1 3f800000", "ace-music-v1-flash 1 3f800000\nAAAA", "x 1 3f800000\nAAAA"] { assert!(Latent::read(bad).is_err(), "{bad}"); }
    }
}
