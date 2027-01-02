//! ACE-Music V1 Flash as a plugin: songs from a description and words, or sung from a score; a song that goes on, a song's music sung anew. The planner writes a plan (YAML: tempo, description, length,
//! key, language, metre), then, unless told otherwise, a score in ABC, then the music; what the user gave is written into the plan as it is being made. Out of the music tokens come latents, out of
//! these the sound.

pub mod decoder;
pub mod dit;
pub mod draft;
pub mod ear;
pub mod encoder;
pub mod lm;
pub mod loudness;
pub mod ops;
pub mod random;
pub mod render;
pub mod sample;
pub mod song;
pub mod text;
pub mod tower;
pub mod writer;
pub mod yaml;

mod files;
mod old;

use korat_plugin::model::{Engine, Model};
use korat_plugin::{Audio, Call, Error, Json, Result, bail, json, plugin};
use korat_tokens::{Back, Tokenizer};

use decoder::{Decoder, RATE, SAMPLES};
use dit::{Dit, Texts, WORDS, Z};
use draft::Drafter;
use encoder::Encoder;
use files::{Found, Loras, TOKENS, warm};
use lm::{Planner, Sequence};
use old::Latent;
use render::{Heard, Renderer};
use sample::Sampler;
use song::{CONTEXT, Kind, Solver, Timeline, WINDOW};
use text::{FIELDS, LANGUAGES, LETTERS, as_given, before, chat, described, key, of_score, replaced, said, told, user, whole_bars};
use writer::{How, Stage, Writer, music};

plugin!("../plugin.json", { "sing" => sing, "write" => write }, warm: warm);

/// Seconds: of a song at the most, of one whose length the planner chooses at the least; music tokens a second.
const MOST: f64 = 600.0;
const LEAST: f64 = 30.0;
const TOKENS_A_SECOND: f64 = 25.0;
/// Tries for a plan that can be read, and what a seed goes up by for each.
const TRIES: u64 = 5;
const STRIDE: u64 = 1_000_003;
/// How a plan is drawn; and what ends a score.
const PLANNED: How = How { temperature: 1.0, top_k: 30, top_p: 0.9, penalty: 1.0, window: 0 };
const END: &str = "</abc>";
/// Letters of a score's end that are looked through for that: of the last tokens.
const TAIL: usize = 24;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Task { New, On, Again }

/// The tokens the planner is known by.
struct Words { planner: &'static Tokenizer, back: Back<'static>, dit: &'static Tokenizer, first: u32, stops: [u32; 2], think: u32 }
/// Music tokens.
const CODES: u32 = 32768;
impl Words {
    fn of(planner: &'static Tokenizer, dit: &'static Tokenizer) -> Result<Words> {
        let one = |t: &str| planner.id(t).ok_or_else(|| Error::new(format!("the planner's tokenizer does not know {t}: it is not ACE-Music V1 Flash's")));
        let (first, last) = (one("<|00000|>")?, one("<|32767|>")?);
        if last.wrapping_sub(first) != CODES - 1 { bail!("the planner's tokenizer has its music tokens elsewhere"); }
        Ok(Words { first, stops: [one("<|endoftext|>")?, one("<|im_end|>")?], think: one("</think>")?, back: planner.back(), planner, dit })
    }
}

/// What was asked for of a song.
#[derive(Clone, Debug)]
struct Asked {
    caption: String,
    lyrics: String,
    /// (only what was given, in the plan's own words)
    given: Vec<(&'static str, String)>,
    seconds: Option<f64>,
    /// "": none is written; none: the model writes one; a given one
    score: Option<String>,
    /// "": the model writes it
    plan: String,
    seed: u64,
}

/// The planner at work: one sequence for all its stages.
struct Mind<'a> { seq: Sequence<'a>, draft: Option<Drafter<'a>> }
impl<'a> Mind<'a> {
    fn new(engine: &'a Engine<'a>, lm: &'a Planner, m: &'a Model, ahead: usize) -> Result<Mind<'a>> {
        let seq = Sequence::new(engine, lm, m, "lm", ahead, lm.draft.as_ref().map(|d| d.taps()))?;
        let draft = match &lm.draft { Some(d) => Some(Drafter::new(engine, m, d, ahead)), None => None };
        Ok(Mind { seq, draft })
    }
    /// A stage of text: its tokens, what ended it.
    fn write(&mut self, w: &Words, prefix: &str, done: &str, limit: usize, [from, to]: [u32; 2], stops: &[u32], how: How, seed: u64, until: Option<&str>) -> Result<(Vec<u32>, Option<u32>)> {
        let s = Stage { prefix: w.planner.encode(prefix), done: w.planner.encode(done), limit, from, to, stops: stops.to_vec(), how, seed };
        let mut o = Writer::new(&mut self.seq, s, None)?;
        while o.next()?.is_some() {
            if let Some(u) = until {
                let t = o.tokens();
                if w.back.text(&t[t.len().saturating_sub(TAIL)..]).contains(u) { break; }
            }
        }
        let (out, stop) = (o.tokens().to_vec(), o.stopped());
        o.leave()?;
        Ok((out, stop))
    }

    /// The plan and the score ("": none) of a song.
    fn plan(&mut self, w: &Words, a: &Asked, how_score: How) -> Result<(String, String)> {
        let chat = chat(&user(&a.caption, &a.lyrics), a.score.as_deref() != Some(""));
        let (mut attempt, mut fixed) = (0u64, 0usize);
        let start = a.given.iter().find(|g| g.0 == "bpm").map_or(String::new(), |g| format!("<think>\nbpm: {}\n", g.1));
        let mut done = start.clone();
        let mut plan = if !a.plan.is_empty() {
            // (a plan that is there: what is given besides it stands in it)
            FIELDS.iter().try_for_each(|k| said(&a.plan, k).map(|_| ()))?;
            a.given.iter().try_fold(a.plan.clone(), |p, (k, v)| if said(&p, k)? == *v { Ok::<_, Error>(p) } else { replaced(&p, k, v) })?
        } else { loop {
            let (t, stop) = self.write(w, &chat, &done, 1024, [0, w.first], &[w.think, w.stops[0], w.stops[1]], PLANNED, a.seed.wrapping_add(attempt * STRIDE), None)?;
            let closed = stop == Some(w.think);
            let text = w.back.text(&t) + if closed { "</think>" } else { "" };
            let read = || -> Result<Option<String>> {
                if !closed { bail!("the planner did not close the plan"); }
                if let Some(cut) = as_given(&text, &a.given) { return Ok(Some(cut)); }
                if said(&text, "duration")?.parse::<f64>().ok().filter(|d| d.is_finite()).is_none() { bail!("the plan has no length"); }
                FIELDS.iter().try_for_each(|k| said(&text, k).map(|_| ()))?;
                Ok(None)
            };
            match read() {
                Ok(None) => break text,
                Ok(Some(cut)) if fixed < a.given.len() => (done, fixed) = (cut, fixed + 1),
                e => {
                    attempt += 1;
                    if attempt >= TRIES { bail!("the planner's plan cannot be read ({TRIES} tries): {}", e.err().map_or("it does not keep to what was given".to_owned(), |e| e.words().to_owned())); }
                    (done, fixed) = (start.clone(), 0);
                }
            }
        } };
        // (a length the model chose lies between half a minute and the most)
        if a.seconds.is_none() && said(&plan, "duration")?.parse::<f64>().unwrap_or(LEAST) > MOST { plan = replaced(&plan, "duration", &format!("{MOST}"))?; }
        let score = match &a.score {
            Some(s) if s.is_empty() => String::new(),
            Some(s) => format!("{s}\n{END}"),
            None => {
                let (t, _) = self.write(w, &format!("{chat}{plan}\n<abc>\n"), "", 8192, [0, w.stops[0]], &w.stops, how_score, a.seed, Some(END))?;
                let mut s = w.back.text(&t);
                // (it is cut by tokens: what stands behind the mark in the last one goes)
                match s.find(END) { Some(i) => s.truncate(i + END.len()), None => { s.push('\n'); s += END; } }
                // the score's own head decides what the user did not
                for (k, v) in of_score(&s) { if !a.given.iter().any(|g| g.0 == k) && said(&plan, k)? != v { plan = replaced(&plan, k, &v)?; } }
                s
            }
        };
        Ok((plan, score))
    }
}

/// What hears recordings: the encoder of latents (mcnameface's), the planner's LoRA and the projector that read tokens out of those (HoppouAI's). Files of the folder music_models.
struct Ear { encoder: String, lora: String, projector: String }
/// How loud a recording is made for the ear that reads its tokens: as loud as this model's own songs (song_encoder.py: -13 dB below full scale).
const LEVEL: f64 = 0.223_872_113_856_834;
impl Ear {
    fn latent(&self, engine: &Engine, decoder: &(Decoder, Model), x: &[f32], gain: f32) -> Result<Vec<f32>> {
        if self.encoder.is_empty() { bail!("this sound came without its latent. What makes one of a recording is mcnameface/ACE-Music-v1-Flash-MS2-Latent-Encoder (ms2_latent_encoder.safetensors), in the folder music_models"); }
        let (e, m) = Encoder::load(engine, &format!("{}|ms2", self.encoder), &files::at(&self.encoder))?;
        e.encode(engine, &m, (&decoder.0, &decoder.1), &x.iter().map(|v| v * gain).collect::<Vec<_>>())
    }
    /// The music tokens of a recording (audio_tokenizer.py), told what is known of it.
    #[allow(clippy::too_many_arguments)]
    fn codes(&self, engine: &Engine, f: &Found, w: &Words, precision: &Json, decoder: &(Decoder, Model), x: &[f32], [caption, lyrics]: [&str; 2]) -> Result<Vec<u32>> {
        if caption.is_empty() { bail!("describe the source sound: it came without its music tokens, and what it is like guides the new one"); }
        if self.lora.is_empty() || self.projector.is_empty() { bail!("this sound came without its music tokens. Those of other recordings are read by HoppouAI/ACE-Music-v1-Flash-LM-Audio-Tokenizer (its lora and its projector), in the folder music_models"); }
        let power = (x.iter().step_by(2).chain(x.iter().skip(1).step_by(2)).map(|v| f64::from(*v) * f64::from(*v)).sum::<f64>() / x.len() as f64).sqrt();
        let latent = self.latent(engine, decoder, x, if power > 1e-5 { LEVEL / power } else { 1.0 } as f32)?;
        let parts: Vec<String> = [("Caption", caption), ("Lyric", lyrics)].iter().filter(|p| !p.1.is_empty()).map(|(name, text)| format!("# {name}\n{text}\n")).collect();
        let head = format!("<|im_start|>system\n# Instruction\nGenerate audio semantic tokens based on the given conditions:<|im_end|>\n<|im_start|>user\n{}{}# Audio\n", parts.join("\n"), if parts.is_empty() { "" } else { "\n" });
        // (it has two rounds whatever the songs are made with)
        let files = lm::Files { draft: None, ..f.lm.clone() };
        let (lm, m) = Planner::load(engine, &format!("{}|ear|{precision}|{}", f.key, self.lora), &files, precision.clone(), &[(files::at(&self.lora), 1.0)], 2, Some((w.first as usize, CODES as usize)))?;
        let p = ear::projector(engine, &format!("{}|projector", self.projector), &files::at(&self.projector), lm.width())?;
        ear::listen(engine, &lm, &m, &p, &latent, &w.planner.encode(&head), &w.planner.encode("<|im_end|>\n<|im_start|>assistant\n\n"), ear::WINDOWS)
    }
}

/// The song's sound, put together.
#[derive(Default)]
struct Whole(Vec<f32>);
impl Heard for Whole {
    fn step(&mut self, _: usize, _: usize) -> Result { Ok(()) }
    fn sound(&mut self, piece: &[f32]) -> Result { self.0.extend_from_slice(piece); Ok(()) }
}

/// A number within its bounds (not given, or 0: `or`).
fn number(call: &Call, key: &str, or: f64, lo: f64, hi: f64) -> Result<f64> {
    let v = call.number(key).ok().filter(|v| *v != 0.0).unwrap_or(or);
    if !(lo..=hi).contains(&v) { bail!("{key} lies between {lo} and {hi}"); }
    Ok(v)
}
/// How a stage is drawn (options.py SAMPLING_DEFAULTS, SAMPLING_RANGES).
fn sampling(call: &Call, p: &str, d: How) -> Result<How> {
    let k = |s: &str| format!("{p}{s}");
    Ok(How {
        temperature: number(call, &k("temperature"), f64::from(d.temperature), 0.05, 2.0)? as f32, top_k: number(call, &k("top_k"), d.top_k as f64, 1.0, 1000.0)? as usize, top_p: number(call, &k("top_p"), f64::from(d.top_p), 0.01, 1.0)? as f32,
        penalty: number(call, &k("repetition"), f64::from(d.penalty), 1.0, 2.0)? as f32, window: d.window,
    })
}

/// The languages as the node calls them.
const NAMED: [(&str, &str); 50] = [
    ("普通话", "zh"), ("英语", "en"), ("日语", "ja"), ("韩语", "ko"), ("法语", "fr"), ("德语", "de"), ("西班牙语", "es"), ("葡萄牙语", "pt"), ("意大利语", "it"), ("俄语", "ru"), ("乌克兰语", "uk"), ("波兰语", "pl"), ("荷兰语", "nl"), ("瑞典语", "sv"), ("丹麦语", "da"),
    ("挪威语", "no"), ("芬兰语", "fi"), ("冰岛语", "is"), ("希腊语", "el"), ("捷克语", "cs"), ("斯洛伐克语", "sk"), ("匈牙利语", "hu"), ("罗马尼亚语", "ro"), ("保加利亚语", "bg"), ("塞尔维亚语", "sr"), ("克罗地亚语", "hr"), ("立陶宛语", "lt"), ("拉脱维亚语", "lv"),
    ("加泰罗尼亚语", "ca"), ("土耳其语", "tr"), ("阿拉伯语", "ar"), ("希伯来语", "he"), ("波斯语", "fa"), ("乌尔都语", "ur"), ("印地语", "hi"), ("孟加拉语", "bn"), ("旁遮普语", "pa"), ("泰米尔语", "ta"), ("泰卢固语", "te"), ("泰语", "th"), ("越南语", "vi"), ("印尼语", "id"),
    ("马来语", "ms"), ("菲律宾语", "tl"), ("哈萨克语", "kk"), ("阿塞拜疆语", "az"), ("斯瓦希里语", "sw"), ("祖鲁语", "zu"), ("南非语", "af"), ("拉丁语", "la"),
];

/// What of the user's stands in the plan as it is given.
fn given(call: &Call, seconds: Option<f64>) -> Result<Vec<(&'static str, String)>> {
    let word = |k: &str| { let t = call.text(k).unwrap_or_default().trim().to_owned(); if t == "自动" { String::new() } else { t } };
    let bpm = call.number("bpm").unwrap_or(0.0);
    if bpm != 0.0 && !(20.0..=300.0).contains(&bpm) { bail!("bpm lies between 20 and 300"); }
    let language = word("language");
    let language = NAMED.iter().find(|n| n.0 == language).map_or(language.to_lowercase(), |n| n.1.to_owned());
    let language = if matches!(language.as_str(), "auto" | "unknown") { String::new() } else { language };
    if !language.is_empty() && !LANGUAGES.contains(&language.as_str()) { bail!("ACE-Music V1 Flash does not sing in {language:?}; it knows: {}", LANGUAGES.join(", ")); }
    let meter = match word("meter").as_str() {
        "" | "0" | "0.0" => String::new(),
        m => m.split('/').next().filter(|n| n.parse::<u32>().is_ok_and(|n| (1..=16).contains(&n))).ok_or_else(|| Error::new(format!("{m:?} is no time signature: write one as 4/4")))?.to_owned(),
    };
    // (in YAML "no" is a word of its own; the makers' list has Norwegian as nb)
    let all = [
        ("bpm", if bpm > 0.0 { format!("{bpm}") } else { String::new() }), ("duration", seconds.map(|s| format!("{s}")).unwrap_or_default()), ("keyscale", key(&word("key").replace(" 大调", " major").replace(" 小调", " minor"))?),
        ("language", if language == "no" { "nb".into() } else { language }), ("timesignature", meter),
    ];
    Ok(all.into_iter().filter(|g| !g.1.is_empty()).collect())
}

/// A plan as it goes out, and back.
fn bare(plan: &str) -> String { plan.replace("<think>\n", "").replace("</think>", "").trim().to_owned() }
fn dressed(plan: &str) -> String { let p = bare(plan); if p.is_empty() { p } else { format!("<think>\n{p}\n</think>") } }

fn sing(call: &mut Call) -> Result { make(call, false) }
/// A song's plan and its score, and nothing sung.
fn write(call: &mut Call) -> Result { make(call, true) }

fn make(call: &mut Call, alone: bool) -> Result {
    // ---- what is asked for
    let one = |k: &str| { let l = call.texts(k); if l.is_empty() { vec![call.text(k).unwrap_or_default()] } else { l } };
    let blank = |l: &[String]| l.iter().all(|t| t.trim().is_empty());
    let (texts, lyrics, scores, plans, codes, latents) = (one("text"), one("lyrics"), one("score"), one("plan"), call.texts("codes"), call.texts("latent"));
    let task = match call.text("task").unwrap_or_default().as_str() {
        "" | "text" | "文生音乐" | "cover" | "翻唱" => Task::New,
        "continue" | "续写" => Task::On,
        "render" | "重新演绎" => Task::Again,
        t => bail!("ACE-Music V1 Flash has no task {t:?}"),
    };
    let written = match call.text("mode").unwrap_or_default().as_str() { "" | "auto" | "full" | "melody" | "有和弦" => true, "off" | "不写谱" => false, m => bail!("unknown mode {m:?}: full or off") };
    if !blank(&scores) && !written { bail!("a score needs the mode full"); }
    let mut lists: Vec<String> = Vec::new();
    for s in &scores {
        let s = s.replace("\r\n", "\n");
        lists.push(if s.trim().is_empty() { String::new() } else { whole_bars(&(s.trim().to_owned() + "\n")).ok_or_else(|| Error::new("the score needs a line K: with its key and at least one whole bar"))?.to_owned() });
    }
    let seconds = call.number("seconds").ok().filter(|s| *s > 0.0);
    if seconds.is_some_and(|s| !(1.0..=MOST).contains(&s)) { bail!("a song of ACE-Music V1 Flash has 1 to {MOST} seconds"); }
    let switch = |k: &str, or: bool| call.text(k).map_or(or, |t| t == "true");
    // the makers' last step before a song is saved: one loudness for all
    let master = switch("master", true);
    let takes = number(call, "takes", 1.0, 1.0, 16.0)? as u64;
    let kind = match call.text("solver").unwrap_or_default().as_str() { "" | "auto" | "自动" | "midpoint" => Kind::Midpoint, "euler" => Kind::Euler, "ab3" => Kind::Ab3, s => bail!("unknown solver {s:?}: midpoint, euler or ab3") };
    let solver = Solver { kind, steps: number(call, "steps", if kind == Kind::Ab3 { 15.0 } else { 16.0 }, 1.0, 100.0)? as usize, shift: number(call, "shift", 1.0, 0.1, 10.0)? as f32, from: number(call, "denoise", 1.0, 0.01, 1.0)? as f32 };
    let rounds = number(call, "rounds", 2.0, 1.0, 3.0)? as usize;
    let seed = call.number("seed").unwrap_or(0.0).max(0.0) as u64;
    let given = given(call, seconds)?;
    let (how_score, how) = (sampling(call, if alone { "" } else { "score_" }, How { temperature: 0.7, top_k: 30, top_p: 0.9, penalty: 1.005, window: 100 })?, sampling(call, "", How { temperature: 1.0, top_k: 100, top_p: 0.95, penalty: 1.2, window: 50 })?);
    let line = if switch("sooner", false) { [CONTEXT, 48] } else { [WINDOW, CONTEXT] };
    if solver.from < 1.0 && latents.is_empty() { bail!("only a latent that is there can be denoised in part: connect one"); }

    // ---- the files
    let f = Found::find(call, &call.text("model").unwrap_or_default(), switch("drafter", false))?;
    f.warm(call)?;
    let w = Words::of(TOKENS.get(&f.words[0])?, TOKENS.get(&f.words[1])?)?;
    let precision = |k: &str| match call.text(k).unwrap_or_default().as_str() { "" | "自动" | "auto" => Json::Null, p => { let (w, a) = p.split_once('/').unwrap_or((p, p)); json!({"w": w, "a": a}) } };
    let (pl, pd) = (precision("precision_lm"), precision("precision"));

    // ---- the song it goes on from, or sings anew
    let latents = latents.iter().filter(|l| !l.trim().is_empty()).map(|l| Latent::read(l)).collect::<Result<Vec<_>>>()?;
    let codes = codes.iter().filter(|c| !c.trim().is_empty()).map(|c| c.split_whitespace().map(|n| n.parse::<u32>().ok().filter(|n| *n < CODES).ok_or_else(|| Error::new(format!("{n:?} is no music token")))).collect::<Result<Vec<u32>>>()).collect::<Result<Vec<_>>>()?;
    let source = call.audios("source").into_iter().next();
    if task == Task::On && source.is_none() || task == Task::Again && source.is_none() && codes.is_empty() { bail!("connect the source audio of the song"); }
    let ear = Ear { encoder: call.text("ear_encoder").unwrap_or_default(), lora: call.text("ear_lora").unwrap_or_default(), projector: call.text("ear_projector").unwrap_or_default() };

    let engine = call.engine();
    let loras = Loras::of(call, &engine)?;
    let mut out = Vec::new();
    let n = [texts.len(), lyrics.len(), lists.len(), plans.len(), codes.len(), latents.len()].into_iter().max().unwrap_or(1).max(1);
    let nth = |l: &[String], k: usize| l.get(k).or(l.last()).map_or("", |s| s.trim()).to_owned();
    let decoder = if alone { None } else { Some(Decoder::load(&engine, &format!("{}|decoder", f.key), &f.decoder)?) };
    // what is not known of the sound a song goes on from is heard in it
    let sound = if task != Task::New && source.is_some() { Some(old::stereo(source.as_ref().expect("looked at just now"), RATE as u32)?) } else { None };
    let (mut codes, mut latents) = (codes, latents);
    if let (Some(x), Some(decoder)) = (&sound, &decoder) {
        if x.len() < 4 * SAMPLES { bail!("nothing is to be heard in the source sound"); }
        if x.len() / 2 / RATE >= MOST as usize { bail!("the source sound is longer than {MOST} seconds"); }
        if task != Task::New && codes.is_empty() { codes = vec![ear.codes(&engine, &f, &w, &pl, decoder, x, [&nth(&texts, 0), &nth(&lyrics, 0)])?]; }
        if task == Task::On && latents.is_empty() { latents = vec![Latent { values: ear.latent(&engine, decoder, x, 1.0)?, gain: 1.0, prompt: 0 }]; }
    }
    // (a latent alone: what is left is the sound)
    if let (Some(decoder), Task::New, false, true) = (&decoder, task, latents.is_empty(), codes.is_empty()) {
        let mut all = Vec::new();
        for l in &latents {
            let mut x = Vec::new();
            decoder.0.pieces(&engine, &decoder.1, &l.values, 0, &mut |p| { x.extend(p); Ok(()) })?;
            let x = if master { loudness::master(&engine, &decoder.1, x)?.0 } else { x };
            all.push((x, l.clone()));
        }
        drop(engine);
        for (x, l) in all { call.give("audio", Audio { rate: RATE as u32, channels: 2, samples: x }); call.give("latent", l.write()); }
        return Ok(());
    }

    // what is to be planned, song by song; the planner's own work first, since a song's sound comes whole
    let planning = task != Task::Again && !(task == Task::New && codes.len() >= n);
    let mut songs: Vec<Song> = Vec::new();
    {
        let run = Stage { prefix: vec![], done: vec![], limit: 0, from: w.first, to: w.first + CODES, stops: w.stops.to_vec(), how, seed: 0 }.run();
        let lm = if planning { Some(Planner::load(&engine, &format!("{}|planner|{pl}|{rounds}|{:?}|{:?}", f.key, loras.planner, f.lm.draft.is_some()), &f.lm, pl.clone(), &loras.planner, rounds, Some(run))?) } else { None };
        let mut mind = match &lm { Some((lm, m)) => Some(Mind::new(&engine, lm, m, 2048 + seconds.map_or(1500, |s| (s * TOKENS_A_SECOND) as usize))?), None => None };
        for k in 0..n {
            let (caption, lyrics) = (nth(&texts, k), nth(&lyrics, k));
            if caption.is_empty() { bail!("ACE-Music V1 Flash wants a description of the song: its style, instruments, voice, mood"); }
            if caption.chars().count() + lyrics.chars().count() > LETTERS { bail!("the description and the words of a song have {LETTERS} letters at the most together"); }
            let score = lists.get(k).or(lists.last()).cloned().filter(|s| !s.is_empty()).or_else(|| if written { None } else { Some(String::new()) });
            let plan = dressed(&nth(&plans, k));
            let old = codes.get(k).or(codes.last());
            for t in 0..takes {
                let seed = seed.wrapping_add(t);
                let mut s = Song { caption: caption.clone(), lyrics: lyrics.clone(), seed, ..Song::default() };
                let mut limit = (seconds.unwrap_or(MOST) * TOKENS_A_SECOND) as usize;
                let mut known: Vec<u32> = Vec::new();
                match (task, old) {
                    (Task::New, None) => {
                        let mut a = Asked { caption: caption.clone(), lyrics: lyrics.clone(), given: given.clone(), seconds, score: score.clone(), plan: plan.clone(), seed };
                        // (a given score says its tempo, key and metre where the user does not)
                        for g in of_score(score.as_deref().unwrap_or("")) { if !a.given.iter().any(|x| x.0 == g.0) { a.given.push(g); } }
                        // (a song planned once is remembered: another number of steps does not ask for its plan and its score again)
                        let mind = mind.as_mut().expect("a song is planned");
                        let kept = engine.model(&format!("{}|plan|{pl}|{rounds}|{:?}|{a:?}|{how_score:?}", f.key, loras.planner), |m| { m.host(json!(mind.plan(&w, &a, how_score)?), &[]); Ok(()) })?;
                        (s.plan, s.score) = serde_json::from_value(kept.about)?;
                    }
                    (Task::New, _) => {
                        s.plan = if plan.is_empty() { described(&caption, &lyrics, old.map_or(seconds.unwrap_or(LEAST), |o| o.len() as f64 / TOKENS_A_SECOND)) } else { plan.clone() };
                        s.score = score.as_ref().filter(|s| !s.is_empty()).map_or(String::new(), |s| format!("{s}\n{END}"));
                        s.codes = old.cloned().unwrap_or_default();
                    }
                    (_, old) => {
                        let o = old.expect("looked at above");
                        let whole = o.len() as f64 / TOKENS_A_SECOND;
                        let from = call.number("start").ok().filter(|s| *s > 0.0 && task == Task::On).unwrap_or(whole).min(whole);
                        let end = if task == Task::Again { whole } else { call.number("more").ok().filter(|m| *m > 0.0).map(|m| from + m).or(seconds).unwrap_or(0.0).min(MOST) };
                        if task == Task::On && end > 0.0 && end <= from { bail!("the source sound up to where it goes on is {from:.1} s long: ask for more seconds in all"); }
                        // (left to the model: at least another half minute in its plan)
                        let told = if end > 0.0 { end } else { (from + LEAST).max(said(&plan, "duration").ok().and_then(|d| d.parse().ok()).unwrap_or(0.0)).min(MOST) };
                        s.plan = if plan.is_empty() { described(&caption, &lyrics, told) } else { plan.clone() };
                        if !plan.is_empty() && task == Task::On { s.plan = replaced(&s.plan, "duration", &format!("{}", told.round()))?; }
                        // (another prompt than that song had is told in its plan)
                        let had = latents.get(k).or(latents.last()).map_or(0, |l| l.prompt);
                        if !plan.is_empty() && had != 0 && had != old::mark(&caption) { s.plan = replaced(&s.plan, "caption", yaml::scalar(&caption.split_whitespace().collect::<Vec<_>>().join(" "), 8).trim_start())?; }
                        // (the score that song was made with, as it was)
                        let own = nth(&scores, k);
                        s.score = if own.is_empty() { own } else { format!("{own}\n{END}") };
                        limit = (if end > 0.0 { end } else { MOST } * TOKENS_A_SECOND) as usize;
                        if task == Task::Again { s.codes = o.clone(); } else {
                            let n = o.len().min(sound.as_ref().map_or(0, |x| x.len() / 2 / SAMPLES)).min(latents[k.min(latents.len() - 1)].frames());
                            s.keep = call.number("start").ok().filter(|s| *s > 0.0).map_or(n, |s| ((s * TOKENS_A_SECOND) as usize).min(n)) / 2 * 2;
                            if s.keep < 2 { bail!("the source sound is too short to go on from"); }
                            known = o[..s.keep].to_vec();
                        }
                    }
                }
                if alone { songs.push(s); continue; }
                s.length = match (task, seconds) {
                    (Task::New, Some(s)) => s,
                    (Task::New, None) if s.codes.is_empty() => said(&s.plan, "duration")?.parse::<f64>().unwrap_or(LEAST).clamp(LEAST, MOST),
                    _ => said(&s.plan, "duration")?.parse::<f64>().unwrap_or(limit as f64 / TOKENS_A_SECOND),
                };
                if s.codes.is_empty() {
                    let mind = mind.as_mut().expect("a song is planned");
                    let stage = Stage { prefix: w.planner.encode(&before(&caption, &lyrics, &s.plan, &s.score)), done: known.iter().map(|c| w.first + c).collect(), limit, from: w.first, to: w.first + CODES, stops: w.stops.to_vec(), how, seed: seed.wrapping_add(1) };
                    let mut o = Writer::new(&mut mind.seq, stage, mind.draft.as_mut())?;
                    s.codes = music(&mut o, w.first, &mut |_, _| Ok(()))?;
                    o.leave()?;
                }
                songs.push(s);
            }
        }
        if let Some(m) = mind { m.seq.gone()?; }
    }

    let Some(decoder) = decoder else {
        drop(engine);
        for s in songs { call.give("score", s.score.trim_end_matches(END).trim().to_owned()); call.give("plan", bare(&s.plan)); }
        return Ok(());
    };

    // ---- the sounds
    let mut states = Vec::new();
    {
        let (texts, tm) = Texts::load(&engine, &format!("{}|texts", f.key), &f.dit, Json::Null)?;
        for s in &songs {
            let (about, sing) = told(&s.plan, &s.caption, &s.lyrics, s.length)?;
            let mut ids = [w.dit.encode(&about), w.dit.encode(&sing)];
            for (i, most) in ids.iter_mut().zip(WORDS) { i.truncate(most); }
            states.push(texts.encode(&engine, &tm, [&ids[0], &ids[1]])?);
        }
    }
    let (dit, dm) = Dit::load(&engine, &format!("{}|dit|{pd}|{:?}", f.key, loras.dit), &f.dit, pd, &loras.dit)?;
    for (k, s) in songs.iter().enumerate() {
        let sampler = Sampler::new(&engine, &dit, &dm, &states[k], WINDOW)?;
        let mut timeline = Timeline::new(16, line[0], line[1]);
        let mut whole = Whole::default();
        let base = latents.get(k / takes as usize).or(latents.last());
        if let Some(l) = base.filter(|_| task == Task::On) {
            // (as the decoder made it: the whole gets one gain)
            let x: Vec<f32> = sound.as_ref().expect("a song that goes on").iter().map(|v| v * (1.0 / l.gain)).collect();
            let at = s.keep * SAMPLES * 2;
            timeline.branch(l.values[..s.keep * Z].to_vec(), x[at..x.len().min(at + CONTEXT * SAMPLES * 2)].to_vec());
            whole.sound(&x[..at])?;
        }
        let mut r = Renderer::new(&engine, sampler, (&decoder.0, &decoder.1), solver, timeline, s.seed);
        if solver.from < 1.0 { r.base = base.map(|l| l.values.clone()); }
        r.windows(&s.codes, true, &mut whole)?;
        let latent = r.line.latent().to_vec();
        r.sampler.gone()?;
        let (x, gain) = if master { loudness::master(&engine, &decoder.1, whole.0)? } else { (whole.0, 1.0) };
        out.push((x, Latent { values: latent, gain, prompt: old::mark(&s.caption) }, s));
    }
    let out: Vec<_> = out.into_iter().map(|(x, l, s)| (x, l.write(), s.score.trim_end_matches(END).trim().to_owned(), bare(&s.plan), s.codes.iter().map(u32::to_string).collect::<Vec<_>>().join(" "))).collect();
    drop(engine);
    for (x, latent, score, plan, codes) in out {
        call.give("audio", Audio { rate: RATE as u32, channels: 2, samples: x });
        call.give("score", score);
        call.give("plan", plan);
        call.give("codes", codes);
        call.give("latent", latent);
    }
    Ok(())
}

/// A song on its way: what it is told, its tokens, how many of them stay from the one before it, its length in the DiT's words.
#[derive(Clone, Debug, Default)]
struct Song { caption: String, lyrics: String, plan: String, score: String, codes: Vec<u32>, keep: usize, length: f64, seed: u64 }
