//! A song's sound out of its music tokens: window by window as they come, or all frames in one pass.

use korat_plugin::{Result, bail};
use korat_plugin::model::{Engine, Model};

use crate::decoder::{Decoder, SAMPLES};
use crate::dit::Z;
use crate::sample::Sampler;
use crate::song::{Solver, Timeline, WINDOW, Window, noise};

/// What hears of a song while it is made: evaluations of a window that are done, and pieces of its sound `[n][2]`, one behind the other.
pub trait Heard {
    fn step(&mut self, done: usize, of: usize) -> Result;
    fn sound(&mut self, piece: &[f32]) -> Result;
}

pub struct Renderer<'a> {
    pub engine: &'a Engine<'a>,
    pub sampler: Sampler<'a>,
    pub decoder: (&'a Decoder, &'a Model),
    pub solver: Solver,
    pub line: Timeline,
    /// the song's latent as it was, for a solver that begins with it
    pub base: Option<Vec<f32>>,
    noise: Vec<f32>,
}

impl<'a> Renderer<'a> {
    /// seed: the noise's. Every window begins with the same.
    pub fn new(engine: &'a Engine<'a>, sampler: Sampler<'a>, decoder: (&'a Decoder, &'a Model), solver: Solver, line: Timeline, seed: u64) -> Renderer<'a> {
        Renderer { engine, sampler, decoder, solver, line, base: None, noise: noise(WINDOW, seed) }
    }

    /// The windows that `codes`, a song's tokens so far, have grown enough for. closed: no more of them come.
    pub fn windows(&mut self, codes: &[u32], closed: bool, to: &mut dyn Heard) -> Result {
        while let Some(w) = self.line.next(codes.len(), closed) { self.window(codes, &w, to)?; }
        if closed {
            let rest = self.line.finish();
            if !rest.is_empty() { to.sound(&rest)?; }
        }
        Ok(())
    }

    fn window(&mut self, codes: &[u32], w: &Window, to: &mut dyn Heard) -> Result {
        let (n, of) = (w.end - w.start, self.solver.evaluations());
        let known = self.line.reference(w).to_vec();
        let base = match &self.base { Some(b) if b.len() >= w.end * Z => Some(&b[w.start * Z..w.end * Z]), Some(_) => bail!("the latent is shorter than the song"), None => None };
        let x = self.sampler.window(&self.solver, &codes[w.start..w.end], n, &known, w.locked(), &self.noise[..n * Z], base, &mut |k| to.step(k, of))?;
        let mut begin = self.line.given();
        // (the song's first samples go out with the decoder's first piece)
        let mut early = self.line.fresh() && w.stable() > 0;
        let mut sound: Vec<f32> = Vec::new();
        let line = &mut self.line;
        self.decoder.0.pieces(self.engine, self.decoder.1, &x, begin - w.start * SAMPLES, &mut |p| {
            if std::mem::take(&mut early) {
                let k = (p.len() / 2).min(w.stable());
                to.sound(&p[..k * 2])?;
                line.early(k);
                begin = k;
                sound = p[k * 2..].to_vec();
            } else { sound.extend(p); }
            Ok(())
        })?;
        let out = self.line.accept(w, &x, sound, begin)?;
        if out.is_empty() { Ok(()) } else { to.sound(&out) }
    }
}

/// All frames in one pass; -> the song's latent.
pub fn whole(engine: &Engine, sampler: &mut Sampler, decoder: (&Decoder, &Model), solver: &Solver, codes: &[u32], seed: u64, to: &mut dyn Heard) -> Result<Vec<f32>> {
    let (n, of) = (codes.len(), solver.evaluations());
    let x = sampler.window(solver, codes, n + n % 2, &[], 0, &noise(n, seed), None, &mut |k| to.step(k, of))?;
    decoder.0.pieces(engine, decoder.1, &x, 0, &mut |p| to.sound(&p))?;
    Ok(x)
}
