//! What stands around the networks of ACE-Music V1 Flash as its own code has it (github ACE-Music/ACE-Music-V1-Flash, Apache-2.0: acemusic/lm/{contract,conditions,stages,audio_prompt}.py, options.py,
//! cover/encoded.py): the planner's prompt, its plan (YAML: tempo, description, length, key, language, metre) and what the user gave written into it, scores in ABC, the two texts of the DiT.

use korat_plugin::{Error, Result, bail};

use crate::yaml;

/// The fields of a plan in its order.
pub const FIELDS: [&str; 6] = ["bpm", "caption", "duration", "keyscale", "language", "timesignature"];
/// Letters of the description and the words together.
pub const LETTERS: usize = 4096;

/// The languages of its training (conditions.py) by their codes there.
pub const LANGUAGES: &[&str] = &[
    "en", "es", "pt", "ja", "fr", "ru", "ko", "de", "it", "tr", "id", "pl", "th", "hi", "sv", "vi", "ar", "he", "nl", "zh", "no", "uk", "el", "tl", "fi", "hu",
    "cs", "hr", "da", "ca", "ro", "ms", "fa", "sr", "pa", "bn", "af", "ta", "az", "sk", "sw", "zu", "lv", "te", "bg", "lt", "kk", "is", "ur", "la",
];

// ------------------------------------------------------------------ the plan

/// The value of a YAML scalar as it stands behind its key, further lines with it.
fn value(lines: &[&str]) -> Result<String> {
    let mut s = String::new();
    let mut gap = 0;
    for (i, l) in lines.iter().enumerate() {
        let l = l.trim_matches([' ', '\t']);
        if l.is_empty() && i > 0 {
            gap += 1;
            continue;
        }
        if i > 0 && !s.is_empty() {
            if gap > 0 { s.extend(std::iter::repeat_n('\n', gap)) } else { s.push(' ') }
        }
        gap = 0;
        s += l;
    }
    if let Some(q) = s.strip_prefix('\'') {
        let q = q.strip_suffix('\'').ok_or_else(|| Error::new(format!("a quotation without its end")))?;
        return Ok(q.replace("''", "'"));
    }
    if let Some(q) = s.strip_prefix('"') {
        let q = q.strip_suffix('"').ok_or_else(|| Error::new(format!("a quotation without its end")))?;
        let mut out = String::new();
        let mut c = q.chars();
        while let Some(x) = c.next() {
            if x != '\\' {
                out.push(x);
                continue;
            }
            let hex = |c: &mut std::str::Chars<'_>, n: usize| u32::from_str_radix(&c.by_ref().take(n).collect::<String>(), 16).ok().and_then(char::from_u32);
            match c.next() {
                Some('n') => out.push('\n'),
                Some('t') => out.push('\t'),
                Some('x') => out.extend(hex(&mut c, 2)),
                Some('u') => out.extend(hex(&mut c, 4)),
                Some('U') => out.extend(hex(&mut c, 8)),
                Some(' ') | None => {}
                Some(o) => out.push(o),
            }
        }
        return Ok(out);
    }
    if s.contains(": ") || s.ends_with(':') || s.starts_with(['[', '{', '&', '*', '!', '|', '>', '%', '@', '`']) {
        bail!("a value that is no plain text: {s:?}");
    }
    Ok(s.split(" #").next().unwrap_or("").trim_end().to_owned())
}

/// Where a field stands in a plan: its lines from .. to (its further, indented ones with it).
struct Field<'a> {
    key: &'a str,
    from: usize,
    to: usize,
    lines: Vec<&'a str>,
}

/// The plan's fields; an error where it is no flat mapping.
fn fields(plan: &str) -> Result<Vec<Field<'_>>> {
    let begin = plan.find("<think>").map_or(0, |i| i + 7);
    let end = plan[begin..].find("</think>").map_or(plan.len(), |i| begin + i);
    let mut out: Vec<Field<'_>> = Vec::new();
    let mut from = begin;
    for l in plan[begin..end].split_inclusive('\n') {
        let to = from + l.len();
        let text = l.trim_end_matches('\n');
        if text.starts_with([' ', '\t']) || text.is_empty() {
            match out.last_mut() {
                Some(f) => { f.lines.push(text); if !text.is_empty() { f.to = to; } }
                None if text.trim().is_empty() => {}
                None => bail!("a line of no field: {text:?}"),
            }
        } else {
            // (a key is what stands before the first colon with a space or nothing behind it, whatever it is)
            let (key, v) = match (text.find(": "), text.strip_suffix(':')) { (Some(i), _) => (&text[..i], &text[i + 1..]), (None, Some(k)) => (k, ""), _ => bail!("a line that is no field: {text:?}") };
            let key = key.trim_end().trim_matches(['"', '\'']);
            if key.is_empty() || key.starts_with(['-', '?', '[', '{', '#', '&', '*', '!', '|', '>', '%', '@', '`']) {
                bail!("a line that is no field: {text:?}");
            }
            out.push(Field { key, from, to, lines: vec![v] });
        }
        from = to;
    }
    if out.is_empty() {
        bail!("nothing in it");
    }
    Ok(out)
}

/// What a plan says of a field ("": nothing).
pub fn said(plan: &str, key: &str) -> Result<String> {
    let all = fields(plan)?;
    // (as PyYAML: the last of several)
    let Some(f) = all.iter().rev().find(|f| f.key == key) else { return Ok(String::new()) };
    let v = value(&f.lines)?;
    let none = |v: &str| matches!(v, "" | "N/A" | "null" | "Null" | "NULL" | "~") || key == "caption" && matches!(v.trim().to_lowercase().as_str(), "n/a" | "none" | "null");
    Ok(if none(&v) { String::new() } else { v })
}

/// The plan up to where it departs from what was given, with that field as given (`given_plan_prefix`); None: it says all of it.
pub fn as_given(plan: &str, given: &[(&'static str, String)]) -> Option<String> {
    let place = |k: &str| FIELDS.iter().position(|f| *f == k);
    // (lines that begin a field, whatever stands between them)
    let mut all = Vec::new();
    let mut from = 0;
    for l in plan.split_inclusive('\n') {
        if let Some((k, v)) = l.trim_end_matches('\n').split_once(':').filter(|(k, _)| !k.is_empty() && k.chars().all(|c| c.is_ascii_lowercase() || c == '_')) {
            all.push((from, k, v.trim()));
        }
        from += l.len();
    }
    for key in FIELDS {
        let Some((_, want)) = given.iter().find(|g| g.0 == key) else { continue };
        let written = all.iter().find(|f| f.1 == key);
        if written.is_some_and(|f| f.2 == want) {
            continue;
        }
        let cut = match written {
            Some(f) => f.0,
            None => all.iter().filter(|f| place(f.1) > place(key)).map(|f| f.0).min().or_else(|| plan.find("</think>")).unwrap_or(plan.len()),
        };
        return Some(format!("{}{key}: {want}\n", &plan[..cut]));
    }
    None
}

/// A field with another value (`replace_cot_field`).
pub fn replaced(plan: &str, key: &str, v: &str) -> Result<String> {
    let all = fields(plan)?;
    if all.iter().filter(|f| f.key == key).count() > 1 {
        bail!("{key} stands there twice");
    }
    Ok(match all.iter().find(|f| f.key == key) {
        Some(f) => format!("{}{key}: {v}{}{}", &plan[..f.from], if plan[f.from..f.to].ends_with('\n') { "\n" } else { "" }, &plan[f.to..]),
        None => {
            let end = plan.find("</think>").unwrap_or(plan.len());
            format!("{}\n{key}: {v}\n{}", plan[..end].trim_end(), &plan[end..])
        }
    })
}

/// Key, metre and tempo of a score as a plan writes them (`score_metas`).
pub fn of_score(abc: &str) -> Vec<(&'static str, String)> {
    let head = |c: &str| abc.lines().filter_map(|l| l.strip_prefix(c)).map(str::trim).next();
    let mut out = Vec::new();
    if let Some(k) = head("K:") {
        let (note, rest) = k.split_at(k.chars().next().map_or(0, char::len_utf8));
        let (sign, mode) = match rest.chars().next() { Some('#') => ("#", &rest[1..]), Some('b') => ("♭", &rest[1..]), _ => ("", rest) };
        if note.chars().all(|c| ('A'..='G').contains(&c)) && !note.is_empty() {
            match mode.trim() {
                "" | "maj" | "major" => out.push(("keyscale", format!("{note}{sign} major"))),
                "m" | "min" | "minor" => out.push(("keyscale", format!("{note}{sign} minor"))),
                _ => {}
            }
        }
    }
    if let Some((a, b)) = head("M:").and_then(|m| m.split_once('/')) {
        if !a.is_empty() && !b.is_empty() && (a.to_owned() + b).chars().all(|c| c.is_ascii_digit()) {
            out.push(("timesignature", a.to_owned()));
        }
    }
    if let Some(q) = head("Q:") {
        let (unit, n) = q.split_once('=').map_or((1.0, q), |(u, n)| (u.trim().split_once('/').and_then(|(a, b)| Some(4.0 * a.trim().parse::<f64>().ok()? / b.trim().parse::<f64>().ok()?)).unwrap_or(f64::NAN), n));
        if let Some(bpm) = n.trim().parse::<f64>().ok().map(|n| n * unit).filter(|b| b.is_finite() && !n.trim().starts_with(['+', '-', '.'])) {
            out.push(("bpm", if bpm.fract() == 0.0 { format!("{}", bpm as i64) } else { format!("{:.1}", bpm) }));
        }
    }
    out
}

// ------------------------------------------------------------------ texts

fn no_marks(l: &str) -> &str {
    let odd = |c: char| matches!(c, '\u{feff}' | '\u{200b}'..='\u{200f}' | '\u{61c}' | '\u{202a}'..='\u{202e}' | '\u{2066}'..='\u{2069}');
    l.trim().trim_matches(odd).trim()
}

/// Python's str.splitlines (after "\r\n" and "\r" have become "\n").
fn lines(s: &str) -> impl Iterator<Item = &str> {
    let ends = |c: char| matches!(c, '\n' | '\u{b}' | '\u{c}' | '\u{1c}'..='\u{1e}' | '\u{85}' | '\u{2028}' | '\u{2029}');
    s.strip_suffix(ends).unwrap_or(s).split(ends).filter(move |_| !s.is_empty())
}

/// Whether nothing is to be sung: only [marks] (`is_instrumental_lyric`).
pub fn silent(lyrics: &str) -> bool {
    static MARKS: std::sync::LazyLock<onig::Regex> = std::sync::LazyLock::new(|| onig::Regex::new(r"\A(?:\[\s*\*\s*\]|(?:\[\d{1,2}:\d{2}\]\s*)*(?:\[[^\]]+\]\s*)+)\z").unwrap());
    no_marks(lyrics).is_empty() || lines(lyrics).map(no_marks).filter(|l| !l.is_empty()).all(|l| MARKS.is_match(l))
}

/// The user's turn (`prepare_user_prompt`).
pub fn user(caption: &str, lyrics: &str) -> String {
    let lyrics = lyrics.trim_start_matches('\u{feff}').replace("\r\n", "\n").replace('\r', "\n");
    let lyrics = if silent(&lyrics) { "[Instrumental]".to_owned() } else { lines(&lyrics).map(str::trim).collect::<Vec<_>>().join("\n") };
    format!("# Caption\n{}\n\n# Lyric\n{lyrics}\n", caption.trim_start_matches('\u{feff}').trim()).chars().take(LETTERS).collect()
}

pub fn chat(user: &str, score: bool) -> String {
    format!("<|im_start|>system\n# Instruction\nGenerate audio semantic tokens based on the given conditions:<|im_end|>\n<|im_start|>user\n{user}\n\n# Reference\nnone\nuse_abc: {score}<|im_end|>\n<|im_start|>assistant\n")
}

/// The language line of the DiT's text (`dit_language`): zxx where nothing is sung, else the plan's, else by the letters. (Its own code asks a classifier there, langid: a text in Latin
/// letters whose language the plan does not say is taken for English here.)
fn sung(planned: &str, lyrics: &str) -> String {
    let mut words = String::new();
    let mut inside = false;
    for c in lyrics.chars() {
        match c { '[' => inside = true, ']' if inside => inside = false, c if !inside => words.push(c), _ => {} }
    }
    if words.trim().is_empty() {
        return "zxx".into();
    }
    let first = planned.split(',').next().unwrap_or("").trim();
    if !matches!(first, "" | "unknown" | "und" | "zxx" | "None" | "none" | "null" | "N/A") {
        return first.to_owned();
    }
    let any = |a: char, b: char| words.chars().any(|c| (a..=b).contains(&c));
    for (a, b, l) in [('\u{3041}', '\u{30ff}', "ja"), ('\u{ac00}', '\u{d7af}', "ko"), ('\u{4e00}', '\u{9fff}', "zh"), ('\u{0400}', '\u{04ff}', "ru"), ('\u{0600}', '\u{06ff}', "ar"), ('\u{0e00}', '\u{0e7f}', "th"), ('\u{0900}', '\u{097f}', "hi"),
        ('\u{0370}', '\u{03ff}', "el"), ('\u{0590}', '\u{05ff}', "he")]
    {
        if any(a, b) {
            return l.into();
        }
    }
    "en".into()
}

/// The two texts of the DiT (`format_condition`).
pub fn told(plan: &str, caption: &str, lyrics: &str, seconds: f64) -> Result<(String, String)> {
    let or = |v: String| if matches!(v.trim(), "" | "-1" | "None" | "none" | "null" | "N/A") { "N/A".to_owned() } else { v.trim().to_owned() };
    let metre = said(plan, "timesignature")?.replace("time signature", "");
    let own = said(plan, "caption")?;
    Ok((
        format!("# Instruction\nGenerate audio semantic tokens based on the given conditions:\n\n# Caption\n{}\n\n# Metas\n- bpm: {}\n- timesignature: {}\n- keyscale: {}\n- duration: {} seconds\n<|endoftext|>\n",
            if own.trim().is_empty() { caption } else { own.trim() }, or(said(plan, "bpm")?), or(metre), or(said(plan, "keyscale")?), seconds.ceil() as u64),
        format!("# Languages\n{}\n\n# Lyric\n{lyrics}<|endoftext|>\n", sung(&said(plan, "language")?, lyrics)),
    ))
}

/// A plan for a song that came without one: what is known of it, the rest "N/A" (cover/encoded.py).
pub fn described(caption: &str, lyrics: &str, seconds: f64) -> String {
    let line = |k: &str, v: &str| format!("{k}:{}\n", yaml::scalar(v, k.chars().count() + 1));
    let one = caption.split_whitespace().collect::<Vec<_>>().join(" ");
    format!("<think>\nbpm: N/A\n{}duration: {}\nkeyscale: N/A\n{}timesignature: N/A\n</think>", line("caption", &one), seconds.round() as u64, line("language", &sung("", lyrics)))
}

/// A given score up to its last whole bar (`completed_abc_prefix`); None: it has no key or no bar.
pub fn whole_bars(text: &str) -> Option<&str> {
    let mut from = None;
    let mut at = 0;
    let (mut end, mut notes) = (None, false);
    for l in text.split_inclusive('\n') {
        if from.is_none() {
            if l.starts_with("K:") && l.ends_with('\n') {
                from = Some(at + l.len());
            }
        } else {
            let t = l.trim_start();
            let c: Vec<(usize, char)> = l.char_indices().collect();
            // (a remark, a field of its own; chord names in quotes and what stands behind a percent sign are no music)
            let field = t.starts_with('%') || t.as_bytes().first().is_some_and(u8::is_ascii_alphabetic) && t.as_bytes().get(1) == Some(&b':');
            let mut i = 0;
            while !field && i < c.len() {
                match c[i].1 {
                    '%' => break,
                    '"' => match c[i + 1..].iter().position(|x| x.1 == '"') { Some(n) => i += n + 1, None => {} },
                    'A'..='G' | 'a'..='g' | 'z' | 'Z' => notes |= true,
                    '|' => {
                        if matches!(c.get(i + 1).map(|x| x.1), Some('|' | ']' | ':')) {
                            i += 1;
                        }
                        if notes { end = Some(at + c[i].0 + 1); }
                    }
                    ':' if c.get(i + 1).is_some_and(|x| x.1 == '|') => {
                        i += 1;
                        if notes { end = Some(at + c[i].0 + 1); }
                    }
                    _ => {}
                }
                i += 1;
            }
        }
        at += l.len();
    }
    end.map(|e| &text[..e])
}

/// What the planner reads before the music tokens.
pub fn before(caption: &str, lyrics: &str, plan: &str, score: &str) -> String {
    let score_ = if score.is_empty() { "\n\n".to_owned() } else { format!("\n<abc>\n{score}\n\n") };
    chat(&user(caption, lyrics), !score.is_empty()) + plan + &score_
}

/// A key as the plan has them, "B♭ major": "c# min", "Am", "Bb" are read too.
pub fn key(s: &str) -> Result<String> {
    let t = s.trim();
    let mut c = t.chars();
    let Some(note) = c.next().map(|c| c.to_ascii_uppercase()) else { return Ok(String::new()) };
    let bad = || Error::new(format!("{t:?} is not a key: write one as \"C major\" or \"F# minor\""));
    let rest = c.as_str();
    let (sign, rest) = match rest.chars().next() {
        Some('#' | '♯') => ("#", rest.trim_start_matches(['#', '♯'])),
        Some('b' | '♭') => ("♭", &rest[rest.chars().next().map_or(0, char::len_utf8)..]),
        _ => ("", rest),
    };
    let mode = match (rest.trim(), rest.trim().to_lowercase().as_str()) {
        ("" | "M", _) | (_, "major" | "maj") => "major",
        ("m", _) | (_, "minor" | "min") => "minor",
        _ => return Err(bad()),
    };
    if !('A'..='G').contains(&note) {
        return Err(bad());
    }
    Ok(format!("{note}{sign} {mode}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use korat_plugin::{Json as Value, json};

    const PLAN: &str = "<think>\nbpm: 120\ncaption: 'A bright song: it''s fast'\nduration: 95\nkeyscale: B♭ major\nlanguage: en\ntimesignature: 4\n</think>";

    #[test]
    fn a_plan_is_read_as_yaml() {
        assert_eq!(said(PLAN, "caption").unwrap(), "A bright song: it's fast");
        assert_eq!(said(PLAN, "timesignature").unwrap(), "4");
        assert_eq!(said(PLAN, "nothing").unwrap(), "");
        let long = "<think>\nbpm: 90\ncaption: A slow piece for piano that goes on\n  over two lines\nduration: 40\nlanguage: N/A\n</think>";
        assert_eq!(said(long, "caption").unwrap(), "A slow piece for piano that goes on over two lines");
        assert_eq!(said(long, "language").unwrap(), "");
        assert_eq!(said("<think>\ncaption: \"a\\u266d \\\"b\\\"\"\n</think>", "caption").unwrap(), "a♭ \"b\"");
        let twice = "<think>\nbpm: 1\nbpm: 2\n</think>";
        assert_eq!(said(twice, "bpm").unwrap(), "2");
        assert!(replaced(twice, "bpm", "3").is_err());
        for bad in ["<think>\nno field here\n</think>", "<think>\ncaption: a: b\n</think>", "<think>\n</think>", "<think>\ncaption: 'open\n</think>"] {
            assert!(said(bad, "caption").is_err(), "{bad}");
        }
    }

    #[test]
    fn what_was_given_is_written_into_the_plan() {
        let g = |l: &[(&'static str, &str)]| l.iter().map(|(k, v)| (*k, v.to_string())).collect::<Vec<_>>();
        assert_eq!(as_given(PLAN, &g(&[("bpm", "120"), ("duration", "95")])), None);
        assert_eq!(as_given(PLAN, &g(&[("duration", "60")])).unwrap(), "<think>\nbpm: 120\ncaption: 'A bright song: it''s fast'\nduration: 60\n");
        // a field that is not there goes before the first one behind it
        let less = "<think>\nbpm: 90\ncaption: x\ntimesignature: 3\n</think>";
        assert_eq!(as_given(less, &g(&[("keyscale", "C major")])).unwrap(), "<think>\nbpm: 90\ncaption: x\nkeyscale: C major\n");
        assert_eq!(as_given("<think>\nbpm: 90\n</think>", &g(&[("language", "en")])).unwrap(), "<think>\nbpm: 90\nlanguage: en\n");
        assert_eq!(replaced(PLAN, "duration", "600").unwrap(), PLAN.replace("95", "600"));
        assert_eq!(replaced("<think>\nbpm: 90\n</think>", "keyscale", "A minor").unwrap(), "<think>\nbpm: 90\nkeyscale: A minor\n</think>");
    }

    #[test]
    fn a_score_says_its_key_metre_and_tempo() {
        let s = of_score("X:1\nM:3/4\nQ:1/8=180\nK:Bbm\nabc|\n");
        assert_eq!(s, [("keyscale", "B♭ minor".to_owned()), ("timesignature", "3".to_owned()), ("bpm", "90".to_owned())]);
        assert_eq!(of_score("Q:60\nK:D\n"), [("keyscale", "D major".to_owned()), ("bpm", "60".to_owned())]);
        assert_eq!(of_score("K:Dmix\nM:C\n"), []);
    }

    #[test]
    fn a_given_score_ends_with_its_last_bar() {
        let head = "X:1\nM:4/4\nK:C\n";
        for (body, want) in [("abc|def|ga", Some("abc|def|")), ("abc|def||\n", Some("abc|def||")), ("|: abc :|\n% x | y\nV:1\ngg", Some("|: abc :|")), ("\"A|m\"c", None), ("| | |", None), ("abc", None), ("w: la | la\nz4|", Some("w: la | la\nz4|"))] {
            assert_eq!(whole_bars(&format!("{head}{body}")).map(str::to_owned), want.map(|w| format!("{head}{w}")), "{body}");
        }
        assert_eq!(whole_bars("abc|def|"), None);
    }

    #[test]
    fn a_stranger_gets_a_plan_of_what_is_known() {
        let p = described("Slow: a  piano", "la", 61.6);
        assert_eq!(p, "<think>\nbpm: N/A\ncaption: 'Slow: a piano'\nduration: 62\nkeyscale: N/A\nlanguage: en\ntimesignature: N/A\n</think>");
        assert_eq!((said(&p, "caption").unwrap(), said(&p, "bpm").unwrap()), ("Slow: a piano".into(), String::new()));
        assert_eq!((key("c# min").unwrap(), key("Bb").unwrap(), key("F♯ major").unwrap(), key("Am").unwrap()), ("C# minor".into(), "B♭ major".into(), "F# major".into(), "A minor".into()));
        assert!(key("H major").is_err() && key("C dorian").is_err());
    }


    #[test]
    fn texts_as_the_makers_have_them() {
        assert_eq!(user(" Piano ", ""), "# Caption\nPiano\n\n# Lyric\n[Instrumental]\n");
        assert_eq!(user("x", "[Verse]\n[Chorus]"), "# Caption\nx\n\n# Lyric\n[Instrumental]\n");
        assert_eq!(user("x", "[Verse]\r\n  Hello \r\n"), "# Caption\nx\n\n# Lyric\n[Verse]\nHello\n");
        assert!(chat("u\n", true).contains("use_abc: true<|im_end|>\n<|im_start|>assistant\n"));
        assert_eq!((sung("", "[Verse]"), sung("ja, en", "la"), sung("unknown", "你好"), sung("", "la la")), ("zxx".into(), "ja".into(), "zh".into(), "en".into()));
        let (a, b) = told(PLAN, "c", "la", 94.2).unwrap();
        assert_eq!(a, "# Instruction\nGenerate audio semantic tokens based on the given conditions:\n\n# Caption\nA bright song: it's fast\n\n# Metas\n- bpm: 120\n- timesignature: 4\n- keyscale: B♭ major\n- duration: 95 seconds\n<|endoftext|>\n");
        assert_eq!(b, "# Languages\nen\n\n# Lyric\nla<|endoftext|>\n");
    }

    /// Optional reference data in KORAT_FLASH_REF.
    #[test]
    fn plans_as_the_makers_functions_take_them() {
        let Some(p) = std::env::var_os("KORAT_FLASH_REF") else { return };
        let v: Value = serde_json::from_slice(&std::fs::read(p).unwrap()).unwrap();
        let mut n = 0;
        for c in v["plans"].as_array().unwrap() {
            let plan = c["plan"].as_str().unwrap();
            let given: Vec<(&'static str, String)> = c["given"].as_object().unwrap().iter().map(|(k, v)| (*FIELDS.iter().find(|f| *f == k).unwrap(), v.as_str().unwrap().to_owned())).collect();
            assert_eq!(as_given(plan, &given).as_deref(), c["prefix"].as_str(), "{plan} {given:?}");
            for k in FIELDS {
                match c["read"][k].as_str() {
                    Some(want) => assert_eq!(said(plan, k).unwrap(), want, "{k} of {plan}"),
                    None if c["read"].is_null() => assert!(FIELDS.iter().any(|k| said(plan, k).is_err()), "{plan} was read"),
                    None => assert_eq!(said(plan, k).unwrap(), "", "{k} of {plan}"),
                }
            }
            if let Some(want) = c["shorter"].as_str() {
                assert_eq!(replaced(plan, "duration", "600").unwrap(), want);
            }
            n += 1;
        }
        for c in v["scores"].as_array().unwrap() {
            let got: serde_json::Map<String, Value> = of_score(c["abc"].as_str().unwrap()).into_iter().map(|(k, v)| (k.into(), json!(v))).collect();
            assert_eq!(Value::Object(got), c["metas"], "{}", c["abc"]);
        }
        for c in v["described"].as_array().unwrap() {
            assert_eq!(described(c["caption"].as_str().unwrap(), "[x]", 61.0), c["plan"].as_str().unwrap());
        }
        for c in v["bars"].as_array().unwrap() {
            assert_eq!(whole_bars(c["text"].as_str().unwrap()).unwrap_or(""), c["whole"].as_str().unwrap(), "{}", c["text"]);
        }
        for c in v["users"].as_array().unwrap() {
            assert_eq!(chat(&user(c["caption"].as_str().unwrap(), c["lyrics"].as_str().unwrap()), true), c["chat"].as_str().unwrap());
        }
        assert!(n > 100);
    }
}
