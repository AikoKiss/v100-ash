//! Pure-Rust Jinja2 chat template renderer matching HuggingFace `chat_template.jinja`.

use minijinja::{Environment, Error, ErrorKind, Value};
use serde_json::Value as JsonValue;

pub struct ChatTemplate {
    env: Environment<'static>,
    template_name: &'static str,
}

fn strip_hf_generation_tags(src: &str) -> String {
    let mut out = src.to_string();
    for tag in [
        "{%- generation -%}",
        "{%- endgeneration -%}",
        "{% generation %}",
        "{% endgeneration %}",
        "{%-generation-%}",
        "{%-endgeneration-%}",
    ] {
        out = out.replace(tag, "");
    }
    out
}

fn raise_exception(msg: String) -> Result<String, Error> {
    Err(Error::new(ErrorKind::InvalidOperation, msg))
}

fn filter_items(v: Value) -> Result<Value, Error> {
    let mut out = Vec::new();
    if let Ok(iter) = v.try_iter() {
        for k in iter {
            let val = v.get_item(&k)?;
            out.push(Value::from(vec![k, val]));
        }
    }
    Ok(Value::from(out))
}

#[derive(serde::Serialize)]
struct TemplateCtx<'a> {
    messages: &'a [JsonValue],
    add_generation_prompt: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    tools: Option<&'a [JsonValue]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    enable_thinking: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning_effort: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    preserve_thinking: Option<bool>,
}

impl ChatTemplate {
    pub fn load_file(path: &str) -> Result<Self, String> {
        let raw = std::fs::read_to_string(path)
            .map_err(|e| format!("failed to read chat template {path}: {e}"))?;
        let cleaned = strip_hf_generation_tags(&raw);
        let cleaned_static: &'static str = Box::leak(cleaned.into_boxed_str());
        let mut env = Environment::new();
        env.add_function("raise_exception", raise_exception);
        env.add_filter("items", filter_items);
        env.set_unknown_method_callback(|_state, value, method, args| {
            if method == "get" {
                let key = args.first().cloned().unwrap_or(Value::UNDEFINED);
                let default = args.get(1).cloned().unwrap_or(Value::from(()));
                let got = value.get_item(&key).unwrap_or(Value::UNDEFINED);
                if got.is_undefined() {
                    Ok(default)
                } else if got.is_none() {
                    Ok(if args.len() > 1 { default } else { Value::from(()) })
                } else {
                    Ok(got)
                }
            } else {
                Err(Error::new(ErrorKind::UnknownMethod, format!("unknown method: {method}")))
            }
        });
        env.add_template("chat", cleaned_static)
            .map_err(|e| format!("failed to compile chat template: {e}"))?;
        Ok(Self { env, template_name: "chat" })
    }

    pub fn render(
        &self,
        messages: &[JsonValue],
        tools: Option<&[JsonValue]>,
        enable_thinking: Option<bool>,
        reasoning_effort: Option<&str>,
        preserve_thinking: Option<bool>,
        add_generation_prompt: bool,
    ) -> Result<String, String> {
        let tmpl = self
            .env
            .get_template(self.template_name)
            .map_err(|e| format!("template lookup failed: {e}"))?;
        let tools_opt = tools.filter(|t| !t.is_empty());
        let ctx = TemplateCtx {
            messages,
            add_generation_prompt,
            tools: tools_opt,
            enable_thinking,
            reasoning_effort,
            preserve_thinking,
        };
        tmpl.render(ctx)
            .map_err(|e| format!("chat template render error: {e}"))
    }
}
