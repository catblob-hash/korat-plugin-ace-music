//! The parts that go with a DiT: the makers' folder (`lm/` or a smaller one of its kind, `dit/`, `decoder/`, `drafter/`), or ComfyUI's one file with all of it but the drafter.

use std::io::Read;

use korat_plugin::model::Engine;
use korat_plugin::{Call, Error, Json, Listed, Ready, Result, bail};
use korat_tokens::Tokenizer;

use crate::lm;

const LIST: &str = "models/music_models";
const LORAS: &str = "models/loras";
/// The tokenizers in ComfyUI's one file.
const INSIDE: [&str; 2] = ["text_encoders.ace_lm_tokenizer_json", "text_encoders.ace_dit_tokenizer_json"];
/// The planner's folder: the 16-bit one first, every precision is made of it; then those that keep their own.
const PLANNERS: [&str; 5] = ["lm", "lm-fp8", "lm-int8", "lm-mxfp8", "lm-int4"];

pub static TOKENS: Ready<Tokenizer> = Ready::new();

/// Their paths, a key for what they are now, and the two tokenizers' (the planner's, the DiT's): "<path>|<tensor>|<state>".
pub struct Found { pub dit: String, pub decoder: String, pub lm: lm::Files, pub key: String, pub words: [String; 2] }
/// LoRAs with their strengths, by what they change.
#[derive(Default)]
pub struct Loras { pub planner: Vec<(String, f32)>, pub dit: Vec<(String, f32)> }

/// A file of the model's folder, as the engine is told of it.
pub fn at(name: &str) -> String { format!("{LIST}/{name}") }
fn bytes_of(call: &Call, path: &str) -> Result<Vec<u8>> {
    let mut b = Vec::new();
    call.open(path)?.read_to_end(&mut b)?;
    Ok(b)
}
fn json_of(call: &Call, path: &str) -> Result<Json> { Ok(serde_json::from_slice(&bytes_of(call, path)?)?) }

/// Where the tensors of a safetensors file stand: its header, and the byte behind it.
fn header(call: &Call, path: &str) -> Result<(Json, u64)> {
    let f = call.open(path)?;
    let mut n = [0u8; 8];
    f.read_at(&mut n, 0)?;
    let n = u64::from_le_bytes(n);
    if n > f.size().min(256 << 20) { bail!("{path} is no safetensors file"); }
    let mut h = vec![0u8; n as usize];
    f.read_at(&mut h, 8)?;
    Ok((serde_json::from_slice(&h)?, 8 + n))
}

pub fn warm(call: &Call, what: &str) -> Result {
    let mut w = what.split('|');
    let (path, tensor) = (w.next().unwrap_or(""), w.next().unwrap_or(""));
    let b = if tensor.is_empty() { bytes_of(call, path)? } else {
        let (h, at) = header(call, path)?;
        let (Some(a), Some(e)) = (h[tensor]["data_offsets"][0].as_u64(), h[tensor]["data_offsets"][1].as_u64()) else { bail!("{path} has no {tensor}") };
        let mut b = vec![0u8; (e - a) as usize];
        call.open(path)?.read_at(&mut b, at + a)?;
        b
    };
    TOKENS.put(what, Tokenizer::read(&b).map_err(|e| Error::new(format!("{path}: {e:#}")))?);
    Ok(())
}

impl Found {
    pub fn find(call: &Call, model: &str, drafter: bool) -> Result<Found> {
        if model.is_empty() { bail!("no ACE-Music V1 Flash in the folder music_models"); }
        let all = call.list(LIST)?;
        let own = |n: &str| all.iter().find(|f| f.name == n);
        let Some(it) = own(model) else { bail!("{model} is not in the folder music_models") };
        if model.ends_with(".gguf") { bail!("this node reads the makers' folder and ComfyUI's one file, not GGUF files"); }
        let state = |f: &Listed| format!("{}|{}|{}", f.name, f.size, f.modified);
        let root = model.rsplit_once('/').and_then(|x| x.0.rsplit_once('/').map(|x| format!("{}/", x.0)).or(Some(String::new()))).unwrap_or_default();
        let there = |n: &str| own(&format!("{root}{n}"));
        if there("decoder/weights.safetensors").is_none() {
            // (one file with everything)
            let (h, _) = header(call, &at(model))?;
            if INSIDE.iter().any(|k| h[k].is_null()) { bail!("ACE-Music V1 Flash needs its folder whole: decoder/weights.safetensors is not beside {model}"); }
            let lm = lm::Files { model: at(model), ..lm::Files::default() };
            if drafter { bail!("the drafter is a folder of the makers' files: this one has none"); }
            return Ok(Found { dit: at(model), decoder: at(model), lm, key: state(it), words: INSIDE.map(|k| format!("{}|{k}|{}|{}", at(model), it.size, it.modified)) });
        }
        let need = |n: &str| there(n).ok_or_else(|| Error::new(format!("ACE-Music V1 Flash needs its folder whole: {root}{n} is not there")));
        // (a folder's list has its models alone)
        let size = |n: &str| call.open(&at(&format!("{root}{n}"))).ok().map(|f| f.size());
        let whole = |d: &&&str| ["model.safetensors", "loop/weights.safetensors"].iter().all(|f| there(&format!("{d}/{f}")).is_some()) && size(&format!("{d}/tokenizer.json")).is_some();
        let Some(d) = PLANNERS.iter().find(whole) else { bail!("ACE-Music V1 Flash's planner is not there: the folder {root}lm (or lm-fp8 ..), whole with loop/ and tokenizer.json") };
        let full = |n: &str| at(&format!("{root}{n}"));
        let (planner, decoder) = (need(&format!("{d}/model.safetensors"))?, need("decoder/weights.safetensors")?);
        let words = |n: &str| size(n).map(|s| format!("{}||{s}|{}", full(n), planner.modified)).ok_or_else(|| Error::new(format!("ACE-Music V1 Flash needs its folder whole: {root}{n} is not there")));
        let words = [words(&format!("{d}/tokenizer.json"))?, words("dit/tokenizer/tokenizer.json")?];
        let draft = if drafter { need("drafter/model.safetensors")?; Some((full("drafter/model.safetensors"), json_of(call, &full("drafter/config.json"))?)) } else { None };
        let lm = lm::Files {
            model: full(&format!("{d}/model.safetensors")), config: json_of(call, &full(&format!("{d}/config.json")))?, ring: json_of(call, &full(&format!("{d}/loop/config.json")))?, weights: Some(full(&format!("{d}/loop/weights.safetensors"))),
            first: there(&format!("{d}/loop/initial_state.safetensors")).map(|_| full(&format!("{d}/loop/initial_state.safetensors"))), draft,
        };
        Ok(Found { dit: at(model), decoder: full("decoder/weights.safetensors"), lm, key: [it, planner, decoder].map(state).join("|"), words })
    }
    /// The tokenizers take longer to read than a short song to be written: they are made once.
    pub fn warm(&self, call: &Call) -> Result { self.words.iter().try_for_each(|w| call.warm(warm, w)) }
}

impl Loras {
    /// Files of the loras folder: one for the DiT, one for the planner.
    pub fn of(call: &Call, engine: &Engine) -> Result<Loras> {
        let mut out = Loras::default();
        for k in ["lora", "lora_lm"] {
            let (name, s) = (call.text(k).unwrap_or_default(), call.number(&format!("{k}_strength")).unwrap_or(1.0) as f32);
            if name.is_empty() || name == "无" || s == 0.0 { continue; }
            let path = format!("{LORAS}/{name}");
            // (the DiT's layers are below "transformer", the planner's are a language model's)
            let st = engine.tensors(&path, &[])?;
            if !st.shapes.keys().any(|k| k.contains("linear_attn.")) { bail!("{name} is no LoRA for ACE-Music V1 Flash"); }
            if st.shapes.keys().any(|k| k.contains("transformer.layers.")) { &mut out.dit } else { &mut out.planner }.push((path, s));
        }
        Ok(out)
    }
}
