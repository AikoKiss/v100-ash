//! Exact Rust port of `hindsight_decision` (`prompt.py`, `schema.py`, `typed.py`, `typed_render.py`).
//! Guarantees 100% token-ID and probability-math parity with `hs-decide-1-flash` v0.6.0!

use crate::ordered_json::OrdVal;
use serde_json::{json, Map, Value};
use std::collections::HashMap;
use tokenizers::{Model, Normalizer, PreTokenizer, Tokenizer};

pub const MAX_CHOICE_OPTIONS: usize = 255;
pub const MIN_SCORE_LEVELS: usize = 2;
pub const MAX_SCORE_LEVELS: usize = 10;
pub const MAX_SCORE_DIGITS: usize = 10;
pub const IM_START: &str = "<|im_start|>";
pub const IM_END: &str = "<|im_end|>";
pub const NOUL_CODES: [&str; 2] = ["no", "yes"];

pub enum RenderError {
    ContextOverflow(String),
    Unanswerable(String),
    BadRequest(String),
}

pub enum QuestionSpec {
    Noul {
        id: String,
        instructions: String,
        false_desc: String,
        true_desc: String,
    },
    Score {
        id: String,
        instructions: String,
        criteria_raw: Vec<Value>,
        descriptions: Vec<String>,
    },
    Choice {
        id: String,
        instructions: String,
        keys: Vec<String>,
        descriptions: Vec<String>,
    },
}

pub struct RenderedQuestion {
    pub spec: QuestionSpec,
    pub slot: usize,
    pub groups: Vec<Vec<usize>>, // indices into classifier_ids!
}

pub struct RenderedRequest {
    pub model: String,
    pub ids: Vec<i32>,
    pub questions: Vec<RenderedQuestion>,
}

pub struct DecideTokenizer {
    pub tok: Tokenizer,
    pub added_strings: Vec<String>,
    pub all_added_have_lt: bool,
    pub single_cache: HashMap<String, Option<u32>>,
    pub pair_codes: Vec<String>,
    pub classifier_ids: Vec<u32>,
    pub col_map: HashMap<u32, usize>,
    pub slot_token_id: u32,
    im_user_state_ids: Vec<i32>,
    sep_questions_ids: Vec<i32>,
    im_end_asst_ids: Vec<i32>,
    colon_sp_ids: Vec<i32>,
    colon_ids: Vec<i32>,
    nl_ids: Vec<i32>,
    code_prefix_ids: HashMap<String, Vec<i32>>,
}

fn spellings(code: &str) -> Vec<String> {
    if code == "no" || code == "yes" {
        let cap = if code == "no" { "No" } else { "Yes" };
        vec![
            code.to_string(),
            cap.to_string(),
            format!(" {code}"),
            format!(" {cap}"),
        ]
    } else {
        vec![code.to_string(), format!(" {code}")]
    }
}

fn single_token_uncached(tok: &Tokenizer, text: &str) -> Option<u32> {
    let enc = tok.encode(text, false).ok()?;
    if enc.get_ids().len() == 1 {
        Some(enc.get_ids()[0])
    } else {
        None
    }
}

impl DecideTokenizer {
    pub fn from_file(path: &std::path::Path) -> Result<Self, String> {
        let tok = Tokenizer::from_file(path).map_err(|e| format!("load tokenizer: {e}"))?;
        let mut added_strings: Vec<String> = tok
            .get_added_vocabulary()
            .get_vocab()
            .keys()
            .cloned()
            .collect();
        added_strings.sort_by(|a, b| b.len().cmp(&a.len()));

        let mut single_cache: HashMap<String, Option<u32>> = HashMap::new();
        let mut get_single = |text: &str| -> Option<u32> {
            if let Some(&v) = single_cache.get(text) {
                return v;
            }
            let v = single_token_uncached(&tok, text);
            single_cache.insert(text.to_string(), v);
            v
        };

        // Build pair_codes (A..Z then AA..ZZ single-token both bare and after space, up to 255)
        let mut pair_codes: Vec<String> = (b'A'..=b'Z').map(|c| (c as char).to_string()).collect();
        for f in b'A'..=b'Z' {
            for s in b'A'..=b'Z' {
                let code = format!("{}{}", f as char, s as char);
                let sp = format!(" {code}");
                if get_single(&code).is_some() && get_single(&sp).is_some() {
                    pair_codes.push(code);
                }
            }
        }
        if pair_codes.len() < MAX_CHOICE_OPTIONS {
            return Err(format!("only {} single-token codes", pair_codes.len()));
        }
        pair_codes.truncate(MAX_CHOICE_OPTIONS);

        // Build classifier_ids in exact order: NOUL_CODES + "0".."9" + pair_codes
        let mut all_codes: Vec<String> = NOUL_CODES.iter().map(|s| s.to_string()).collect();
        for d in 0..MAX_SCORE_DIGITS {
            all_codes.push(d.to_string());
        }
        all_codes.extend(pair_codes.iter().cloned());

        let mut classifier_ids: Vec<u32> = Vec::new();
        let mut col_map: HashMap<u32, usize> = HashMap::new();
        for code in &all_codes {
            for form in spellings(code) {
                if let Some(id) = get_single(&form) {
                    if !col_map.contains_key(&id) {
                        col_map.insert(id, classifier_ids.len());
                        classifier_ids.push(id);
                    }
                }
            }
        }
        let slot_token_id = get_single(":").ok_or("':' is not a single token")?;
        let all_added_have_lt = added_strings.iter().filter(|s| !s.is_empty()).all(|s| s.contains('<'));
        let enc_raw = |s: &str| -> Result<Vec<i32>, String> {
            let e = tok.encode(s, false).map_err(|e| format!("tokenize {s:?}: {e}"))?;
            Ok(e.get_ids().iter().map(|&x| x as i32).collect())
        };
        let mut im_user_state_ids = enc_raw(&format!("{IM_START}user\n"))?;
        im_user_state_ids.extend(enc_raw("State:\n")?);
        let mut sep_questions_ids = enc_raw("\n\n")?;
        sep_questions_ids.extend(enc_raw("Questions:\n")?);
        let im_end_asst_ids = enc_raw(&format!("{IM_END}\n{IM_START}assistant\n"))?;
        let colon_sp_ids = enc_raw(": ")?;
        let colon_ids = enc_raw(":")?;
        let nl_ids = enc_raw("\n")?;
        let mut code_prefix_ids = HashMap::with_capacity(all_codes.len());
        for code in &all_codes {
            code_prefix_ids.insert(code.clone(), enc_raw(&format!("  {code}"))?);
        }

        Ok(Self {
            tok,
            added_strings,
            all_added_have_lt,
            single_cache,
            pair_codes,
            classifier_ids,
            col_map,
            slot_token_id,
            im_user_state_ids,
            sep_questions_ids,
            im_end_asst_ids,
            colon_sp_ids,
            colon_ids,
            nl_ids,
            code_prefix_ids,
        })
    }

    pub fn enc(&self, text: &str) -> Result<Vec<i32>, RenderError> {
        let e = self
            .tok
            .encode(text, false)
            .map_err(|e| RenderError::BadRequest(format!("tokenize: {e}")))?;
        Ok(e.get_ids().iter().map(|&x| x as i32).collect())
    }

    /// Exact port of `prompt.py:plain_ids`: bypasses all added tokens (so literal `<|im_end|>`
    /// or `<think>` inside memory text is tokenized as ordinary characters!).
    pub fn plain_ids(&self, text: &str) -> Result<Vec<i32>, RenderError> {
        if text.is_empty() {
            return Ok(Vec::new());
        }
        let has_added = (!self.all_added_have_lt || text.contains('<'))
            && self.added_strings.iter().any(|s| !s.is_empty() && text.contains(s.as_str()));
        if !has_added {
            return self.enc(text);
        }
        let mut norm = tokenizers::NormalizedString::from(text);
        if let Some(n) = self.tok.get_normalizer() {
            n.normalize(&mut norm)
                .map_err(|e| RenderError::BadRequest(format!("normalize: {e}")))?;
        }
        let mut pre = tokenizers::PreTokenizedString::from(norm);
        if let Some(pt) = self.tok.get_pre_tokenizer() {
            pt.pre_tokenize(&mut pre)
                .map_err(|e| RenderError::BadRequest(format!("pre_tokenize: {e}")))?;
        }
        let model = self.tok.get_model();
        let mut out = Vec::new();
        for (piece, _offsets, _tokens) in pre.get_splits(
            tokenizers::OffsetReferential::Normalized,
            tokenizers::OffsetType::Byte,
        ) {
            let toks = model
                .tokenize(piece)
                .map_err(|e| RenderError::BadRequest(format!("model.tokenize: {e}")))?;
            for t in toks {
                out.push(t.id as i32);
            }
        }
        Ok(out)
    }

    fn alias_groups_cols(&self, codes: &[String]) -> Result<Vec<Vec<usize>>, RenderError> {
        let mut groups = Vec::with_capacity(codes.len());
        for code in codes {
            let mut cols = Vec::new();
            for form in spellings(code) {
                let tid = self
                    .single_cache
                    .get(&form)
                    .copied()
                    .unwrap_or_else(|| single_token_uncached(&self.tok, &form));
                if let Some(id) = tid {
                    if let Some(&col) = self.col_map.get(&id) {
                        if !cols.contains(&col) {
                            cols.push(col);
                        }
                    }
                }
            }
            if cols.is_empty() {
                return Err(RenderError::Unanswerable(format!(
                    "code {code:?} is not a single token"
                )));
            }
            groups.push(cols);
        }
        Ok(groups)
    }

    pub fn render_request(&self, body: &OrdVal, max_request_tokens: usize) -> Result<RenderedRequest, RenderError> {
        let _obj = body
            .as_obj()
            .ok_or_else(|| RenderError::BadRequest("the body must be a JSON object".into()))?;
        if let Some(assets) = body.get("assets") {
            if let Some(am) = assets.as_obj() {
                if !am.is_empty() {
                    return Err(RenderError::Unanswerable("this server reads text only".into()));
                }
            }
        }
        let model = body
            .get("model")
            .and_then(|v| v.as_str())
            .unwrap_or("hs-decide-1-flash")
            .to_string();
        let state = body
            .get("state")
            .ok_or_else(|| RenderError::Unanswerable("missing field 'state'".into()))?;
        let state_str = content_text(Some(state))?;
        let questions_val = body
            .get("questions")
            .and_then(|v| v.as_obj())
            .ok_or_else(|| RenderError::Unanswerable("missing or invalid 'questions'".into()))?;
        if questions_val.is_empty() {
            return Err(RenderError::Unanswerable("questions must be non-empty".into()));
        }
        if questions_val.len() > max_request_tokens {
            return Err(RenderError::ContextOverflow(format!(
                "{} questions cannot fit this model's window of {max_request_tokens} tokens",
                questions_val.len()
            )));
        }

        let mut specs: Vec<QuestionSpec> = Vec::with_capacity(questions_val.len());
        for (name, qv) in questions_val {
            let _qo = qv
                .as_obj()
                .ok_or_else(|| RenderError::Unanswerable(format!("{name}: question must be an object")))?;
            let qtype = qv
                .get("type")
                .and_then(|v| v.as_str())
                .ok_or_else(|| RenderError::Unanswerable(format!("{name}: missing 'type'")))?;
            let instructions = content_text(qv.get("instructions"))?;
            match qtype {
                "noul" => {
                    let (false_desc, true_desc) = match qv.get("criteria") {
                        Some(c) if c.as_obj().is_some() => (
                            content_text(c.get("false"))?,
                            content_text(c.get("true"))?,
                        ),
                        _ => (String::new(), String::new()),
                    };
                    specs.push(QuestionSpec::Noul {
                        id: name.clone(),
                        instructions,
                        false_desc,
                        true_desc,
                    });
                }
                "score" => {
                    let arr = qv
                        .get("criteria")
                        .and_then(|v| v.as_arr())
                        .ok_or_else(|| RenderError::Unanswerable(format!("{name}: score requires list criteria")))?;
                    if arr.len() < MIN_SCORE_LEVELS || arr.len() > MAX_SCORE_LEVELS {
                        return Err(RenderError::Unanswerable(format!(
                            "{name}: {} levels; a score takes 2 to 10 levels",
                            arr.len()
                        )));
                    }
                    let mut descriptions = Vec::with_capacity(arr.len());
                    let mut criteria_raw = Vec::with_capacity(arr.len());
                    for item in arr {
                        descriptions.push(content_text(Some(item))?);
                        criteria_raw.push(item.to_serde());
                    }
                    specs.push(QuestionSpec::Score {
                        id: name.clone(),
                        instructions,
                        criteria_raw,
                        descriptions,
                    });
                }
                "choice" => {
                    let co = qv
                        .get("criteria")
                        .and_then(|v| v.as_obj())
                        .ok_or_else(|| RenderError::Unanswerable(format!("{name}: choice requires object criteria")))?;
                    if co.len() < 2 {
                        return Err(RenderError::Unanswerable(format!(
                            "{name}: a choice needs at least two options"
                        )));
                    }
                    if co.len() > MAX_CHOICE_OPTIONS {
                        return Err(RenderError::Unanswerable(format!(
                            "{name}: {} options; at most {MAX_CHOICE_OPTIONS} options per choice",
                            co.len()
                        )));
                    }
                    let mut keys = Vec::with_capacity(co.len());
                    let mut descriptions = Vec::with_capacity(co.len());
                    for (k, v) in co {
                        keys.push(k.clone());
                        descriptions.push(content_text(Some(v))?);
                    }
                    specs.push(QuestionSpec::Choice {
                        id: name.clone(),
                        instructions,
                        keys,
                        descriptions,
                    });
                }
                other => {
                    return Err(RenderError::Unanswerable(format!(
                        "{name}: unknown question type {other:?}"
                    )));
                }
            }
        }

        // Exact typed_render.py token layout (using pre-tokenized static prompt fragments!)
        let mut ids: Vec<i32> = Vec::with_capacity(256 + state_str.len() / 2);
        ids.extend_from_slice(&self.im_user_state_ids);
        ids.extend(self.plain_ids(&state_str)?);
        ids.extend_from_slice(&self.sep_questions_ids);

        let mut labels = Vec::with_capacity(specs.len());
        let mut codes_per_q: Vec<Vec<String>> = Vec::with_capacity(specs.len());
        for (i, sp) in specs.iter().enumerate() {
            let label = format!("Q{}", i + 1);
            let (kind, instr, codes, keys, descs): (&str, &str, Vec<String>, Vec<String>, Vec<String>) = match sp {
                QuestionSpec::Noul { instructions, false_desc, true_desc, .. } => (
                    "noul",
                    instructions,
                    NOUL_CODES.iter().map(|s| s.to_string()).collect(),
                    vec!["false".into(), "true".into()],
                    vec![false_desc.clone(), true_desc.clone()],
                ),
                QuestionSpec::Score { instructions, descriptions, .. } => (
                    "score",
                    instructions,
                    (0..descriptions.len()).map(|d| d.to_string()).collect(),
                    (0..descriptions.len()).map(|d| d.to_string()).collect(),
                    descriptions.clone(),
                ),
                QuestionSpec::Choice { instructions, keys, descriptions, .. } => (
                    "choice",
                    instructions,
                    self.pair_codes[..keys.len()].to_vec(),
                    keys.clone(),
                    descriptions.clone(),
                ),
            };
            ids.extend(self.plain_ids(&format!("[{label}] ({kind}) "))?);
            ids.extend(self.plain_ids(instr)?);
            ids.extend_from_slice(&self.nl_ids);
            for ((code, key), desc) in codes.iter().zip(keys.iter()).zip(descs.iter()) {
                if let Some(cp) = self.code_prefix_ids.get(code) {
                    ids.extend_from_slice(cp);
                } else {
                    ids.extend(self.enc(&format!("  {code}"))?);
                }
                if kind == "noul" {
                    if !desc.is_empty() {
                        ids.extend_from_slice(&self.colon_sp_ids);
                        ids.extend(self.plain_ids(desc)?);
                    }
                } else if kind == "score" {
                    ids.extend_from_slice(&self.colon_sp_ids);
                    ids.extend(self.plain_ids(desc)?);
                } else {
                    ids.extend_from_slice(&self.colon_sp_ids);
                    ids.extend(self.plain_ids(key)?);
                    if !desc.is_empty() && desc != key {
                        ids.extend_from_slice(&self.colon_sp_ids);
                        ids.extend(self.plain_ids(desc)?);
                    }
                }
                ids.extend_from_slice(&self.nl_ids);
            }
            ids.extend_from_slice(&self.nl_ids);
            labels.push(label);
            codes_per_q.push(codes);
        }

        ids.extend_from_slice(&self.im_end_asst_ids);
        let mut rendered_qs = Vec::with_capacity(specs.len());
        for ((sp, label), codes) in specs.into_iter().zip(labels.iter()).zip(codes_per_q.iter()) {
            let mut line = self.plain_ids(label)?;
            line.extend_from_slice(&self.colon_ids);
            let slot = ids.len() + line.len() - 1;
            let groups = self.alias_groups_cols(codes)?;
            ids.extend_from_slice(&line);
            ids.extend_from_slice(&self.nl_ids);
            rendered_qs.push(RenderedQuestion { spec: sp, slot, groups });
        }

        if ids.len() > max_request_tokens {
            return Err(RenderError::ContextOverflow(format!(
                "{} tokens is over this model's context window of {max_request_tokens} tokens",
                ids.len()
            )));
        }

        Ok(RenderedRequest { model, ids, questions: rendered_qs })
    }
}

fn content_text(val: Option<&OrdVal>) -> Result<String, RenderError> {
    match val {
        None | Some(OrdVal::Null) => Ok(String::new()),
        Some(OrdVal::Str(s)) => Ok(s.clone()),
        Some(other) => Ok(other.to_py_json()),
    }
}

fn softmax_f64(logits: &[f64]) -> Vec<f64> {
    let top = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let exps: Vec<f64> = logits.iter().map(|&x| (x - top).exp()).collect();
    let tot: f64 = exps.iter().sum();
    exps.into_iter().map(|e| e / tot).collect()
}

pub fn build_response(rendered: &RenderedRequest, rows: &[Vec<f32>]) -> Value {
    let mut answers = Map::new();
    for (q, row) in rendered.questions.iter().zip(rows.iter()) {
        let opt_logits: Vec<f64> = q
            .groups
            .iter()
            .map(|grp| {
                grp.iter()
                    .map(|&col| row[col] as f64)
                    .fold(f64::NEG_INFINITY, f64::max)
            })
            .collect();
        let probs = softmax_f64(&opt_logits);
        let sum: f64 = probs.iter().sum();
        let p: Vec<f64> = probs.into_iter().map(|x| x / sum).collect();

        match &q.spec {
            QuestionSpec::Noul { id, .. } => {
                answers.insert(id.clone(), json!({"type": "noul", "noul": p[1]}));
            }
            QuestionSpec::Score { id, criteria_raw, .. } => {
                let n = p.len();
                let expected: f64 = p.iter().enumerate().map(|(i, &pi)| (i as f64) * pi).sum();
                let top_i = p
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
                    .map(|(i, _)| i)
                    .unwrap_or(0);
                let conf = if n == 1 {
                    1.0
                } else {
                    let spread: f64 = p.iter().enumerate().map(|(i, &pi)| pi * ((i as f64) - (top_i as f64)).abs()).sum();
                    let uniform: f64 = (0..n).map(|i| ((i as f64) - ((n - 1) as f64) / 2.0).abs()).sum::<f64>() / (n as f64);
                    (1.0 - spread / uniform).max(0.0)
                };
                let mut legend = Map::new();
                let mut dist = Map::new();
                for (i, c) in criteria_raw.iter().enumerate() {
                    legend.insert(i.to_string(), c.clone());
                    dist.insert(i.to_string(), json!(p[i]));
                }
                answers.insert(
                    id.clone(),
                    json!({
                        "type": "score",
                        "score": expected,
                        "confidence": conf,
                        "legend": legend,
                        "probabilities": dist
                    }),
                );
            }
            QuestionSpec::Choice { id, keys, .. } => {
                let n = p.len();
                let best_i = p
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
                    .map(|(i, _)| i)
                    .unwrap_or(0);
                let max_p = p[best_i];
                let conf = if n == 1 {
                    1.0
                } else {
                    (((n as f64) * max_p - 1.0) / ((n - 1) as f64)).clamp(0.0, 1.0)
                };
                let mut dist = Map::new();
                for (k, &pk) in keys.iter().zip(p.iter()) {
                    dist.insert(k.clone(), json!(pk));
                }
                answers.insert(
                    id.clone(),
                    json!({
                        "type": "choice",
                        "choice": keys[best_i],
                        "confidence": conf,
                        "probabilities": dist
                    }),
                );
            }
        }
    }
    json!({
        "model": rendered.model,
        "answers": answers,
        "usage": {
            "input_tokens": rendered.ids.len(),
            "output_tokens": 0
        }
    })
}
