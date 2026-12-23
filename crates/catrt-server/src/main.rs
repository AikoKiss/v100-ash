//! 100% Pure-Rust OpenAI-compatible HTTP/SSE Inference Server (`catrt-server`).
//! Serves Qwen4-35B-A3B NVFP4 TP=2 + PLE + DFlash2 (`k=5`) + Prefix Cache + Continuous Batching.

mod chat_template;
mod parsers;
mod dflash2_batch;
mod scheduler;

use axum::{
    extract::State,
    http::StatusCode,
    response::{
        sse::{Event, KeepAlive, Sse},
        IntoResponse, Response,
    },
    routing::{get, post},
    Json, Router,
};
use catrt_model::sampler::SamplingParams;
use catrt_model::Tp2Engine;
use chat_template::ChatTemplate;
use futures_util::stream::Stream;
use parsers::{forced_tool_prefix, parse_qwen3_coder_tool_calls, parse_thinking, StreamThinkSplitter};
use scheduler::{run_engine_loop, EngineEvent, GenRequest, SpecMetrics};
use std::sync::atomic::Ordering;
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::convert::Infallible;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};
use tokenizers::Tokenizer;
use tokio::sync::mpsc;
use uuid::Uuid;

const SERVED_MODELS: &[&str] = &["qwen35-35b-a3b", "qwen36-35b-a3b", "qwen4-35b-a3b"];

struct AppState {
    tokenizer: Tokenizer,
    template: ChatTemplate,
    tx: mpsc::UnboundedSender<GenRequest>,
    metrics: Arc<SpecMetrics>,
}

fn unix_now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

fn trim_stop_strings(text: &str, stops: &[String]) -> (String, bool) {
    let mut best: Option<usize> = None;
    for st in stops {
        if st.is_empty() { continue; }
        if let Some(idx) = text.find(st.as_str()) {
            best = Some(best.map_or(idx, |b| b.min(idx)));
        }
    }
    if let Some(idx) = best {
        (text[..idx].to_string(), true)
    } else {
        (text.to_string(), false)
    }
}

fn build_sampling_params(
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<i32>,
    min_p: Option<f32>,
    presence_penalty: Option<f32>,
    frequency_penalty: Option<f32>,
    repetition_penalty: Option<f32>,
    seed: Option<u64>,
    logprobs: Option<usize>,
) -> SamplingParams {
    SamplingParams {
        temperature: temperature.unwrap_or(0.0).max(0.0),
        top_p: top_p.unwrap_or(1.0),
        top_k: top_k.unwrap_or(-1),
        min_p: min_p.unwrap_or(0.0),
        presence_penalty: presence_penalty.unwrap_or(0.0),
        frequency_penalty: frequency_penalty.unwrap_or(0.0),
        repetition_penalty: repetition_penalty.unwrap_or(1.0),
        seed,
        logprobs,
    }
}

fn decode_tok(tok: &Tokenizer, id: i32) -> String {
    tok.decode(&[id as u32], false).unwrap_or_default()
}


struct IncDecoder {
    ids: Vec<i32>,
    prev_single: String,
    prev_full_len: usize,
}

impl IncDecoder {
    fn new() -> Self {
        Self { ids: Vec::new(), prev_single: String::new(), prev_full_len: 0 }
    }

    fn push_and_delta(&mut self, tok: &Tokenizer, id: i32, stops: &[String]) -> (String, bool) {
        self.ids.push(id);
        if !stops.is_empty() {
            let full = decode_all(tok, &self.ids);
            let (trimmed, hit) = trim_stop_strings(&full, stops);
            let piece = if trimmed.len() > self.prev_full_len {
                let p = trimmed[self.prev_full_len..].to_string();
                self.prev_full_len = trimmed.len();
                p
            } else {
                String::new()
            };
            return (piece, hit);
        }
        let n = self.ids.len();
        if n == 1 {
            let s = decode_tok(tok, id);
            self.prev_single = s.clone();
            self.prev_full_len = s.len();
            return (s, false);
        }
        let prev_id = self.ids[n - 2];
        let pair = decode_all(tok, &[prev_id, id]);
        if let Some(suffix) = pair.strip_prefix(&self.prev_single) {
            if !suffix.contains('\u{FFFD}') {
                let out = suffix.to_string();
                self.prev_full_len += out.len();
                self.prev_single = decode_tok(tok, id);
                return (out, false);
            }
        }
        let full = decode_all(tok, &self.ids);
        let piece = if full.len() > self.prev_full_len {
            full[self.prev_full_len..].to_string()
        } else {
            String::new()
        };
        self.prev_full_len = full.len();
        self.prev_single = decode_tok(tok, id);
        (piece, false)
    }
}

fn decode_all(tok: &Tokenizer, ids: &[i32]) -> String {
    let u: Vec<u32> = ids.iter().map(|&x| x as u32).collect();
    tok.decode(&u, false).unwrap_or_default()
}

fn encode_str(tok: &Tokenizer, text: &str) -> Result<Vec<i32>, String> {
    let enc = tok.encode(text, false).map_err(|e| format!("tokenize error: {e}"))?;
    Ok(enc.get_ids().iter().map(|&x| x as i32).collect())
}

async fn health() -> impl IntoResponse {
    (StatusCode::OK, Json(json!({"status": "ok"})))
}

async fn metrics_ep(State(st): State<Arc<AppState>>) -> impl IntoResponse {
    let acc = st.metrics.accepted_tokens.load(Ordering::Relaxed);
    let dr = st.metrics.drafts.load(Ordering::Relaxed);
    let dt = st.metrics.draft_tokens.load(Ordering::Relaxed);
    let body = format!(
        "# TYPE vllm:spec_decode_num_accepted_tokens_total counter\n\
         vllm:spec_decode_num_accepted_tokens_total{{model_name=\"qwen35-35b-a3b\"}} {acc}\n\
         # TYPE vllm:spec_decode_num_drafts_total counter\n\
         vllm:spec_decode_num_drafts_total{{model_name=\"qwen35-35b-a3b\"}} {dr}\n\
         # TYPE vllm:spec_decode_num_draft_tokens_total counter\n\
         vllm:spec_decode_num_draft_tokens_total{{model_name=\"qwen35-35b-a3b\"}} {dt}\n"
    );
    (StatusCode::OK, body)
}

async fn list_models() -> impl IntoResponse {
    let created = unix_now();
    let data: Vec<Value> = SERVED_MODELS
        .iter()
        .map(|m| json!({"id": m, "object": "model", "created": created, "owned_by": "catrt-rs"}))
        .collect();
    Json(json!({"object": "list", "data": data}))
}

#[derive(Deserialize)]
struct TokenizeReq {
    prompt: Option<String>,
}

async fn tokenize_ep(State(st): State<Arc<AppState>>, Json(req): Json<TokenizeReq>) -> Response {
    let text = req.prompt.unwrap_or_default();
    match encode_str(&st.tokenizer, &text) {
        Ok(toks) => (
            StatusCode::OK,
            Json(json!({"tokens": toks, "count": toks.len(), "max_model_len": 131072})),
        )
            .into_response(),
        Err(e) => (StatusCode::BAD_REQUEST, Json(json!({"error": e}))).into_response(),
    }
}

#[derive(Deserialize)]
struct StreamOptions {
    include_usage: Option<bool>,
}

#[derive(Deserialize)]
struct ChatCompletionReq {
    model: Option<String>,
    messages: Vec<Value>,
    tools: Option<Vec<Value>>,
    tool_choice: Option<Value>,
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<i32>,
    min_p: Option<f32>,
    presence_penalty: Option<f32>,
    frequency_penalty: Option<f32>,
    repetition_penalty: Option<f32>,
    seed: Option<u64>,
    max_tokens: Option<usize>,
    max_completion_tokens: Option<usize>,
    stream: Option<bool>,
    stream_options: Option<StreamOptions>,
    stop: Option<Value>,
    stop_token_ids: Option<Vec<i32>>,
    ignore_eos: Option<bool>,
    chat_template_kwargs: Option<Value>,
    response_format: Option<Value>,
}

fn parse_stops(v: Option<&Value>) -> Vec<String> {
    match v {
        Some(Value::String(s)) => vec![s.clone()],
        Some(Value::Array(arr)) => arr.iter().filter_map(|x| x.as_str().map(|s| s.to_string())).collect(),
        _ => Vec::new(),
    }
}

fn strip_markdown_json_fence(s: &str) -> String {
    let t = s.trim();
    if let Some(rest) = t.strip_prefix("```json") {
        if let Some(inner) = rest.strip_suffix("```") {
            return inner.trim().to_string();
        }
    }
    if let Some(rest) = t.strip_prefix("```") {
        if let Some(inner) = rest.strip_suffix("```") {
            return inner.trim().to_string();
        }
    }
    t.to_string()
}

async fn chat_completions(
    State(st): State<Arc<AppState>>,
    Json(req): Json<ChatCompletionReq>,
) -> Response {
    let model = req.model.unwrap_or_else(|| SERVED_MODELS[0].to_string());
    let max_tokens = req.max_completion_tokens.or(req.max_tokens).unwrap_or(1024);
    let enable_thinking = req
        .chat_template_kwargs
        .as_ref()
        .and_then(|o| o.get("enable_thinking"))
        .and_then(|b| b.as_bool());
    let reasoning_effort = req
        .chat_template_kwargs
        .as_ref()
        .and_then(|o| o.get("reasoning_effort"))
        .and_then(|s| s.as_str());
    let preserve_thinking = req
        .chat_template_kwargs
        .as_ref()
        .and_then(|o| o.get("preserve_thinking"))
        .and_then(|b| b.as_bool());

    let mut prompt_str = match st.template.render(
        &req.messages,
        req.tools.as_deref(),
        enable_thinking,
        reasoning_effort,
        preserve_thinking,
        true,
    ) {
        Ok(p) => p,
        Err(e) => return (StatusCode::BAD_REQUEST, Json(json!({"error": {"message": e}}))).into_response(),
    };

    let prompt_opened_think = prompt_str.ends_with("<think>");
    let tool_prefix = if req.tools.as_ref().map_or(false, |t| !t.is_empty()) {
        forced_tool_prefix(req.tool_choice.as_ref())
    } else {
        None
    };
    if let Some(ref pfx) = tool_prefix {
        prompt_str.push_str(pfx);
    }

    let prompt_tokens = match encode_str(&st.tokenizer, &prompt_str) {
        Ok(t) => t,
        Err(e) => return (StatusCode::BAD_REQUEST, Json(json!({"error": {"message": e}}))).into_response(),
    };
    let pt_count = prompt_tokens.len();
    let stops = parse_stops(req.stop.as_ref());
    let want_json = req
        .response_format
        .as_ref()
        .and_then(|v| v.get("type"))
        .and_then(|t| t.as_str())
        == Some("json_object");
    let params = build_sampling_params(
        req.temperature,
        req.top_p,
        req.top_k,
        req.min_p,
        req.presence_penalty,
        req.frequency_penalty,
        req.repetition_penalty,
        req.seed,
        None,
    );
    let (ev_tx, mut ev_rx) = mpsc::unbounded_channel();
    let gen_req = GenRequest {
        prompt_tokens,
        max_tokens,
        params,
        ignore_eos: req.ignore_eos.unwrap_or(false),
        stop_token_ids: req.stop_token_ids.unwrap_or_default(),
        prompt_logprobs: None,
        tx: ev_tx,
    };
    if st.tx.send(gen_req).is_err() {
        return (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error": "engine shut down"}))).into_response();
    }

    let id = format!("chatcmpl-{}", &Uuid::new_v4().simple().to_string()[..24]);
    let created = unix_now();
    let is_stream = req.stream.unwrap_or(false);
    let include_usage = req.stream_options.as_ref().and_then(|o| o.include_usage).unwrap_or(false);

    if is_stream {
        let st_c = st.clone();
        let model_c = model.clone();
        let id_c = id.clone();
        let stops_c = stops.clone();
        let tool_pfx_c = tool_prefix.clone();
        let stream = async_stream(move |out| async move {
            let role_chunk = json!({
                "id": id_c, "object": "chat.completion.chunk", "created": created, "model": model_c,
                "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": null}]
            });
            out.send(Ok(Event::default().data(role_chunk.to_string()))).await;

            let mut splitter = StreamThinkSplitter::new(prompt_opened_think && tool_pfx_c.is_none());
            let mut dec = IncDecoder::new();
            let mut stopped = false;
            let mut finish_reason = "length".to_string();
            let mut comp_tokens = 0usize;

            while let Some(ev) = ev_rx.recv().await {
                match ev {
                    EngineEvent::Delta(d) => {
                        comp_tokens += 1;
                        let (piece, hit_stop) = dec.push_and_delta(&st_c.tokenizer, d.token, &stops_c);
                        if !piece.is_empty() {
                            let (rd, cd) = splitter.push(&piece);
                            if !rd.is_empty() || !cd.is_empty() {
                                let mut delta = serde_json::Map::new();
                                if !rd.is_empty() { delta.insert("reasoning_content".into(), json!(rd)); }
                                if !cd.is_empty() { delta.insert("content".into(), json!(cd)); }
                                let chunk = json!({
                                    "id": id_c, "object": "chat.completion.chunk", "created": created, "model": model_c,
                                    "choices": [{"index": 0, "delta": Value::Object(delta), "finish_reason": null}]
                                });
                                if out.send(Ok(Event::default().data(chunk.to_string()))).await.is_err() {
                                    return;
                                }
                            }
                        }
                        if hit_stop {
                            stopped = true;
                            finish_reason = "stop".to_string();
                            break;
                        }
                    }
                    EngineEvent::Done { finish_reason: fr, completion_tokens: ct, .. } => {
                        if !stopped {
                            finish_reason = fr;
                            comp_tokens = ct;
                        }
                        break;
                    }
                }
            }
            let (rf, cf) = splitter.flush();
            if !rf.is_empty() || !cf.is_empty() {
                let mut delta = serde_json::Map::new();
                if !rf.is_empty() { delta.insert("reasoning_content".into(), json!(rf)); }
                if !cf.is_empty() { delta.insert("content".into(), json!(cf)); }
                let chunk = json!({
                    "id": id_c, "object": "chat.completion.chunk", "created": created, "model": model_c,
                    "choices": [{"index": 0, "delta": Value::Object(delta), "finish_reason": null}]
                });
                let _ = out.send(Ok(Event::default().data(chunk.to_string()))).await;
            }
            let end_chunk = json!({
                "id": id_c, "object": "chat.completion.chunk", "created": created, "model": model_c,
                "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
                "usage": if include_usage { json!({"prompt_tokens": pt_count, "completion_tokens": comp_tokens, "total_tokens": pt_count + comp_tokens}) } else { Value::Null }
            });
            let _ = out.send(Ok(Event::default().data(end_chunk.to_string()))).await;
            let _ = out.send(Ok(Event::default().data("[DONE]"))).await;
        });
        return Sse::new(stream).keep_alive(KeepAlive::default()).into_response();
    }

    // Non-streaming JSON response
    let mut gen_ids = Vec::new();
    let mut finish_reason = "length".to_string();
    let mut comp_tokens = 0usize;
    let mut err_msg: Option<String> = None;
    while let Some(ev) = ev_rx.recv().await {
        match ev {
            EngineEvent::Delta(d) => gen_ids.push(d.token),
            EngineEvent::Done { finish_reason: fr, completion_tokens: ct, error, .. } => {
                finish_reason = fr;
                comp_tokens = ct;
                err_msg = error;
                break;
            }
        }
    }
    if let Some(e) = err_msg {
        return (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error": {"message": e}}))).into_response();
    }
    let mut raw_text = decode_all(&st.tokenizer, &gen_ids);
    if let Some(ref pfx) = tool_prefix {
        raw_text = format!("{pfx}{raw_text}");
    }
    let (raw_text, hit_stop) = trim_stop_strings(&raw_text, &stops);
    if hit_stop { finish_reason = "stop".to_string(); }

    let (reasoning, after_think) = parse_thinking(&raw_text, prompt_opened_think && tool_prefix.is_none());
    let (content_str, tool_calls) = if req.tools.as_ref().map_or(false, |t| !t.is_empty()) {
        parse_qwen3_coder_tool_calls(&after_think)
    } else {
        (after_think, Vec::new())
    };
    let final_content = if want_json && tool_calls.is_empty() {
        strip_markdown_json_fence(&content_str)
    } else {
        content_str
    };
    if !tool_calls.is_empty() {
        finish_reason = "tool_calls".to_string();
    }

    let mut msg = serde_json::Map::new();
    msg.insert("role".into(), json!("assistant"));
    msg.insert("content".into(), if final_content.is_empty() && !tool_calls.is_empty() { Value::Null } else { json!(final_content) });
    if let Some(r) = reasoning {
        msg.insert("reasoning_content".into(), json!(r));
    }
    if !tool_calls.is_empty() {
        msg.insert("tool_calls".into(), json!(tool_calls));
    }
    Json(json!({
        "id": id,
        "object": "chat.completion",
        "created": created,
        "model": model,
        "choices": [{"index": 0, "message": Value::Object(msg), "finish_reason": finish_reason}],
        "usage": {"prompt_tokens": pt_count, "completion_tokens": comp_tokens, "total_tokens": pt_count + comp_tokens}
    }))
    .into_response()
}

#[derive(Deserialize)]
struct CompletionReq {
    model: Option<String>,
    prompt: Value,
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<i32>,
    min_p: Option<f32>,
    presence_penalty: Option<f32>,
    frequency_penalty: Option<f32>,
    repetition_penalty: Option<f32>,
    seed: Option<u64>,
    max_tokens: Option<usize>,
    stream: Option<bool>,
    stream_options: Option<StreamOptions>,
    stop: Option<Value>,
    stop_token_ids: Option<Vec<i32>>,
    ignore_eos: Option<bool>,
    prompt_logprobs: Option<usize>,
}

async fn completions(
    State(st): State<Arc<AppState>>,
    Json(req): Json<CompletionReq>,
) -> Response {
    let model = req.model.unwrap_or_else(|| SERVED_MODELS[0].to_string());
    let prompt_tokens = match &req.prompt {
        Value::String(s) => match encode_str(&st.tokenizer, s) {
            Ok(t) => t,
            Err(e) => return (StatusCode::BAD_REQUEST, Json(json!({"error": e}))).into_response(),
        },
        Value::Array(arr) => arr.iter().filter_map(|x| x.as_i64().map(|v| v as i32)).collect(),
        _ => return (StatusCode::BAD_REQUEST, Json(json!({"error": "invalid prompt"}))).into_response(),
    };
    let pt_count = prompt_tokens.len();
    let max_tokens = req.max_tokens.unwrap_or(16);
    let stops = parse_stops(req.stop.as_ref());
    let params = build_sampling_params(
        req.temperature,
        req.top_p,
        req.top_k,
        req.min_p,
        req.presence_penalty,
        req.frequency_penalty,
        req.repetition_penalty,
        req.seed,
        None,
    );
    let (ev_tx, mut ev_rx) = mpsc::unbounded_channel();
    let gen_req = GenRequest {
        prompt_tokens,
        max_tokens,
        params,
        ignore_eos: req.ignore_eos.unwrap_or(false),
        stop_token_ids: req.stop_token_ids.unwrap_or_default(),
        prompt_logprobs: req.prompt_logprobs,
        tx: ev_tx,
    };
    if st.tx.send(gen_req).is_err() {
        return (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error": "engine shut down"}))).into_response();
    }

    let id = format!("cmpl-{}", &Uuid::new_v4().simple().to_string()[..24]);
    let created = unix_now();
    let is_stream = req.stream.unwrap_or(false);
    let include_usage = req.stream_options.as_ref().and_then(|o| o.include_usage).unwrap_or(false);

    if is_stream {
        let st_c = st.clone();
        let model_c = model.clone();
        let id_c = id.clone();
        let stops_c = stops.clone();
        let stream = async_stream(move |out| async move {
            let mut dec = IncDecoder::new();
            let mut finish_reason = "length".to_string();
            let mut comp_tokens = 0usize;
            while let Some(ev) = ev_rx.recv().await {
                match ev {
                    EngineEvent::Delta(d) => {
                        comp_tokens += 1;
                        let (piece, hit_stop) = dec.push_and_delta(&st_c.tokenizer, d.token, &stops_c);
                        if !piece.is_empty() {
                            let chunk = json!({
                                "id": id_c, "object": "text_completion", "created": created, "model": model_c,
                                "choices": [{"index": 0, "text": piece, "finish_reason": null}]
                            });
                            if out.send(Ok(Event::default().data(chunk.to_string()))).await.is_err() {
                                return;
                            }
                        }
                        if hit_stop { finish_reason = "stop".to_string(); break; }
                    }
                    EngineEvent::Done { finish_reason: fr, completion_tokens: ct, .. } => {
                        finish_reason = fr;
                        comp_tokens = ct;
                        break;
                    }
                }
            }
            let end_chunk = json!({
                "id": id_c, "object": "text_completion", "created": created, "model": model_c,
                "choices": [{"index": 0, "text": "", "finish_reason": finish_reason}],
                "usage": if include_usage { json!({"prompt_tokens": pt_count, "completion_tokens": comp_tokens, "total_tokens": pt_count + comp_tokens}) } else { Value::Null }
            });
            let _ = out.send(Ok(Event::default().data(end_chunk.to_string()))).await;
            let _ = out.send(Ok(Event::default().data("[DONE]"))).await;
        });
        return Sse::new(stream).keep_alive(KeepAlive::default()).into_response();
    }

    let mut gen_ids = Vec::new();
    let mut finish_reason = "length".to_string();
    let mut comp_tokens = 0usize;
    let mut plp_raw: Option<Vec<Option<(i32, f32)>>> = None;
    let mut err_msg: Option<String> = None;
    while let Some(ev) = ev_rx.recv().await {
        match ev {
            EngineEvent::Delta(d) => gen_ids.push(d.token),
            EngineEvent::Done { finish_reason: fr, completion_tokens: ct, prompt_logprobs, error, .. } => {
                finish_reason = fr;
                comp_tokens = ct;
                plp_raw = prompt_logprobs;
                err_msg = error;
                break;
            }
        }
    }
    if let Some(e) = err_msg {
        return (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error": e}))).into_response();
    }
    let text_full = decode_all(&st.tokenizer, &gen_ids);
    let (text, hit_stop) = trim_stop_strings(&text_full, &stops);
    if hit_stop { finish_reason = "stop".to_string(); }

    let plp_json: Value = match plp_raw {
        Some(entries) => {
            let arr: Vec<Value> = entries
                .into_iter()
                .map(|opt| match opt {
                    Some((tid, lp)) => {
                        let mut m = serde_json::Map::new();
                        m.insert(
                            tid.to_string(),
                            json!({"logprob": lp, "rank": 1, "decoded_token": decode_tok(&st.tokenizer, tid)}),
                        );
                        Value::Object(m)
                    }
                    None => Value::Null,
                })
                .collect();
            Value::Array(arr)
        }
        None => Value::Null,
    };

    Json(json!({
        "id": id,
        "object": "text_completion",
        "created": created,
        "model": model,
        "choices": [{
            "index": 0,
            "text": text,
            "finish_reason": finish_reason,
            "prompt_logprobs": plp_json,
        }],
        "usage": {"prompt_tokens": pt_count, "completion_tokens": comp_tokens, "total_tokens": pt_count + comp_tokens}
    }))
    .into_response()
}

fn async_stream<F, Fut>(f: F) -> impl Stream<Item = Result<Event, Infallible>>
where
    F: FnOnce(mpsc::Sender<Result<Event, Infallible>>) -> Fut + Send + 'static,
    Fut: std::future::Future<Output = ()> + Send + 'static,
{
    let (tx, rx) = mpsc::channel(64);
    tokio::spawn(f(tx));
    tokio_stream::wrappers::ReceiverStream::new(rx)
}

fn parse_args() -> HashMap<String, String> {
    let mut map = HashMap::new();
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0usize;
    while i < args.len() {
        if let Some(k) = args[i].strip_prefix("--") {
            let v = args.get(i + 1).cloned().unwrap_or_default();
            map.insert(k.to_string(), v);
            i += 2;
        } else {
            i += 1;
        }
    }
    map
}

#[tokio::main]
async fn main() -> Result<(), String> {
    let args = parse_args();
    let host = args.get("host").cloned().unwrap_or_else(|| "0.0.0.0".to_string());
    let port: u16 = args.get("port").and_then(|s| s.parse().ok()).unwrap_or(8010);
    let model_dir = args
        .get("model-dir")
        .cloned()
        .unwrap_or_else(|| "/opt/serve/models/qwen4-35b-a3b-asi-v2-nvfp4-qat".to_string());
    let dflash_dir = args
        .get("dflash-dir")
        .cloned()
        .unwrap_or_else(|| "/opt/serve/models/qwen4-dflash2-asi-v2".to_string());
    let tok_dir = args
        .get("tokenizer-dir")
        .cloned()
        .unwrap_or_else(|| "/opt/serve/models/qwen4-35b-a3b-nvfp4/tokenizer-compat".to_string());
    let cubin = args
        .get("cubin")
        .cloned()
        .unwrap_or_else(|| "/dev/shm/catrt-rs-cubin/catrt_kernels_sm70.cubin".to_string());
    let kv_blocks: usize = args.get("kv-blocks").and_then(|s| s.parse().ok()).unwrap_or(96);
    let prefix_slots: usize = args.get("prefix-slots").and_then(|s| s.parse().ok()).unwrap_or(32);
    let spec_k: usize = args.get("spec-k").and_then(|s| s.parse().ok()).unwrap_or(5);

    eprintln!("[catrt-server] loading tokenizer & chat template from {tok_dir}...");
    let tokenizer = Tokenizer::from_file(format!("{tok_dir}/tokenizer.json"))
        .map_err(|e| format!("failed to load tokenizer: {e}"))?;
    let template = ChatTemplate::load_file(&format!("{tok_dir}/chat_template.jinja"))?;

    eprintln!("[catrt-server] loading Tp2Engine (kv_blocks={kv_blocks}, prefix_slots={prefix_slots}, spec_k={spec_k})...");
    let mut eng = Tp2Engine::load(&model_dir, &cubin, kv_blocks)?;
    if spec_k > 0 {
        eng.load_dflash(&dflash_dir)?;
    }
    eng.init_prefix_cache(prefix_slots)?;
    eng.r0.ctx.bind()?;
    let (f0, _) = eng.r0.ctx.mem_info()?;
    eng.r1.ctx.bind()?;
    let (f1, _) = eng.r1.ctx.mem_info()?;
    eprintln!(
        "[catrt-server] VRAM free after full init: GPU0={:.2} GiB GPU1={:.2} GiB",
        f0 as f64 / 1e9,
        f1 as f64 / 1e9
    );

    let metrics = Arc::new(SpecMetrics::default());
    let metrics_eng = metrics.clone();
    let (tx, rx) = mpsc::unbounded_channel();
    std::thread::Builder::new()
        .name("catrt-gpu-sched".into())
        .spawn(move || run_engine_loop(eng, spec_k, rx, metrics_eng))
        .map_err(|e| format!("failed to spawn scheduler thread: {e}"))?;

    let state = Arc::new(AppState { tokenizer, template, tx, metrics });
    let app = Router::new()
        .route("/health", get(health))
        .route("/metrics", get(metrics_ep))
        .route("/v1/models", get(list_models))
        .route("/tokenize", post(tokenize_ep))
        .route("/v1/completions", post(completions))
        .route("/v1/chat/completions", post(chat_completions))
        .with_state(state);

    let addr = format!("{host}:{port}");
    let listener = tokio::net::TcpListener::bind(&addr)
        .await
        .map_err(|e| format!("bind {addr} failed: {e}"))?;
    eprintln!("[catrt-server] READY on http://{addr} (models: {SERVED_MODELS:?})");
    axum::serve(listener, app)
        .await
        .map_err(|e| format!("server error: {e}"))
}
