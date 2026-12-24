//! `qwen3` `<think>` reasoning parser and `qwen3_coder` XML `<tool_call>` parser.

use serde::{Deserialize, Serialize};
use serde_json::Value as JsonValue;
use uuid::Uuid;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ToolCallFunction {
    pub name: String,
    pub arguments: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct OpenAiToolCall {
    pub id: String,
    #[serde(rename = "type")]
    pub kind: String,
    pub function: ToolCallFunction,
}

/// Compute forced assistant prefix for `tool_choice` (`"required"` or named function).
pub fn forced_tool_prefix(tool_choice: Option<&JsonValue>) -> Option<String> {
    let tc = tool_choice?;
    if let Some(s) = tc.as_str() {
        if s == "required" {
            return Some("<tool_call>\n".to_string());
        }
        return None;
    }
    if let Some(obj) = tc.as_object() {
        if let Some(name) = obj
            .get("function")
            .and_then(|f| f.get("name"))
            .and_then(|n| n.as_str())
        {
            return Some(format!("<tool_call>\n<function={name}>\n"));
        }
    }
    None
}

/// Split Qwen3/Qwen4 `<think>...</think>` reasoning from final assistant content.
/// `prompt_opened_think` is true when the chat prompt ended with `<think>` (without `</think>`).
pub fn parse_thinking(raw: &str, prompt_opened_think: bool) -> (Option<String>, String) {
    if prompt_opened_think {
        if let Some(idx) = raw.find("</think>") {
            let r = raw[..idx].trim();
            let c = raw[idx + "</think>".len()..].trim_start_matches(['\r', '\n']);
            return (
                if r.is_empty() { None } else { Some(r.to_string()) },
                c.to_string(),
            );
        }
        // No closing tag yet: all text is reasoning
        let r = raw.trim();
        return (if r.is_empty() { None } else { Some(r.to_string()) }, String::new());
    }
    if let Some(s_idx) = raw.find("<think>") {
        let after = &raw[s_idx + "<think>".len()..];
        if let Some(e_idx) = after.find("</think>") {
            let r = after[..e_idx].trim();
            let mut c = String::with_capacity(raw.len());
            c.push_str(&raw[..s_idx]);
            c.push_str(after[e_idx + "</think>".len()..].trim_start_matches(['\r', '\n']));
            return (if r.is_empty() { None } else { Some(r.to_string()) }, c);
        } else {
            let r = after.trim();
            return (
                if r.is_empty() { None } else { Some(r.to_string()) },
                raw[..s_idx].to_string(),
            );
        }
    }
    (None, raw.to_string())
}

/// Parse `qwen3_coder` XML `<tool_call><function=NAME><parameter=K>V</parameter></function></tool_call>` blocks.
pub fn parse_qwen3_coder_tool_calls(text: &str) -> (String, Vec<OpenAiToolCall>) {
    let mut calls = Vec::new();
    let mut content = String::with_capacity(text.len());
    let mut cursor = 0usize;

    while let Some(rel_start) = text[cursor..].find("<tool_call>") {
        let abs_start = cursor + rel_start;
        content.push_str(&text[cursor..abs_start]);
        let body_start = abs_start + "<tool_call>".len();
        let Some(rel_end) = text[body_start..].find("</tool_call>") else {
            // Unclosed tool_call tag: stop stripping, keep remainder
            content.push_str(&text[abs_start..]);
            cursor = text.len();
            break;
        };
        let body = &text[body_start..body_start + rel_end];
        cursor = body_start + rel_end + "</tool_call>".len();

        if let Some(call) = parse_single_xml_call(body) {
            calls.push(call);
        }
    }
    if cursor < text.len() {
        content.push_str(&text[cursor..]);
    }
    (content.trim().to_string(), calls)
}

fn parse_single_xml_call(body: &str) -> Option<OpenAiToolCall> {
    let fn_tag = "<function=";
    let fn_pos = body.find(fn_tag)?;
    let rest = &body[fn_pos + fn_tag.len()..];
    let gt = rest.find('>')?;
    let name = rest[..gt].trim().to_string();
    let after_fn = &rest[gt + 1..];
    let fn_end = after_fn.find("</function>").unwrap_or(after_fn.len());
    let params_body = &after_fn[..fn_end];

    let mut args_map = serde_json::Map::new();
    let mut pcur = 0usize;
    let p_tag = "<parameter=";
    while let Some(p_rel) = params_body[pcur..].find(p_tag) {
        let p_abs = pcur + p_rel + p_tag.len();
        let p_rest = &params_body[p_abs..];
        let Some(p_gt) = p_rest.find('>') else { break };
        let key = p_rest[..p_gt].trim().to_string();
        let val_start = p_abs + p_gt + 1;
        let Some(v_end_rel) = params_body[val_start..].find("</parameter>") else { break };
        let raw_val = &params_body[val_start..val_start + v_end_rel];
        // Strip single optional leading/trailing newline added by XML template while preserving indentation!
        let s1 = raw_val
            .strip_prefix("\r\n")
            .or_else(|| raw_val.strip_prefix('\n'))
            .unwrap_or(raw_val);
        let val_stripped = s1
            .strip_suffix("\r\n")
            .or_else(|| s1.strip_suffix('\n'))
            .unwrap_or(s1);
        let json_val = serde_json::from_str::<JsonValue>(val_stripped.trim())
            .unwrap_or_else(|_| JsonValue::String(val_stripped.to_string()));
        args_map.insert(key, json_val);
        pcur = val_start + v_end_rel + "</parameter>".len();
    }

    let id = format!("call_{}", &Uuid::new_v4().simple().to_string()[..24]);
    let arguments = serde_json::to_string(&JsonValue::Object(args_map)).unwrap_or_else(|_| "{}".to_string());
    Some(OpenAiToolCall {
        id,
        kind: "function".to_string(),
        function: ToolCallFunction { name, arguments },
    })
}

/// Incremental streaming splitter for `<think>...</think>` reasoning vs normal content.
pub struct StreamThinkSplitter {
    in_think: bool,
    strip_leading_newlines: bool,
    buf: String,
}

impl StreamThinkSplitter {
    pub fn new(prompt_opened_think: bool) -> Self {
        Self {
            in_think: prompt_opened_think,
            strip_leading_newlines: false,
            buf: String::new(),
        }
    }

    /// Push a newly decoded text chunk, returning `(reasoning_delta, content_delta)`.
    pub fn push(&mut self, chunk: &str) -> (String, String) {
        self.buf.push_str(chunk);
        let mut r_out = String::new();
        let mut c_out = String::new();

        loop {
            if self.in_think {
                if let Some(idx) = self.buf.find("</think>") {
                    r_out.push_str(&self.buf[..idx]);
                    self.buf.drain(..idx + "</think>".len());
                    self.in_think = false;
                    self.strip_leading_newlines = true;
                } else {
                    // Hold back a potential partial `</think>` suffix
                    let hold = partial_tag_len(&self.buf, "</think>");
                    let emit = self.buf.len() - hold;
                    if emit > 0 {
                        r_out.push_str(&self.buf[..emit]);
                        self.buf.drain(..emit);
                    }
                    break;
                }
            } else {
                if self.strip_leading_newlines {
                    let trimmed_len = self.buf.len() - self.buf.trim_start_matches(['\r', '\n']).len();
                    if trimmed_len > 0 {
                        self.buf.drain(..trimmed_len);
                    }
                    if self.buf.is_empty() {
                        break;
                    }
                    self.strip_leading_newlines = false;
                }
                if let Some(idx) = self.buf.find("<think>") {
                    c_out.push_str(&self.buf[..idx]);
                    self.buf.drain(..idx + "<think>".len());
                    self.in_think = true;
                } else {
                    let hold = partial_tag_len(&self.buf, "<think>");
                    let emit = self.buf.len() - hold;
                    if emit > 0 {
                        c_out.push_str(&self.buf[..emit]);
                        self.buf.drain(..emit);
                    }
                    break;
                }
            }
        }
        (r_out, c_out)
    }

    pub fn flush(&mut self) -> (String, String) {
        if !self.in_think && self.strip_leading_newlines {
            let trimmed_len = self.buf.len() - self.buf.trim_start_matches(['\r', '\n']).len();
            if trimmed_len > 0 {
                self.buf.drain(..trimmed_len);
            }
            self.strip_leading_newlines = false;
        }
        let rem = std::mem::take(&mut self.buf);
        if self.in_think { (rem, String::new()) } else { (String::new(), rem) }
    }
}

fn partial_tag_len(s: &str, tag: &str) -> usize {
    let max_n = (tag.len() - 1).min(s.len());
    for n in (1..=max_n).rev() {
        if s.ends_with(&tag[..n]) {
            return n;
        }
    }
    0
}
