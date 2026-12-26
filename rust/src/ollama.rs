//! Native Ollama backend. Ollama's OpenAI-compatible API can't do what smart thinking needs:
//! it switches thinking with `reasoning_effort` rather than `enable_thinking`, documents no
//! raw-prompt mode for /v1/completions, and doesn't list top_k / min_p. The native API has all
//! three: /api/chat with `think`, /api/generate with `raw: true`, and sampling `options`.
//! It also sets `num_ctx`: Ollama's default context is 4,096 tokens (prompt + reply), too
//! small for long reasoning.

use crate::client::{Chat, Completion, strip_think};
use anyhow::Result;
use serde_json::{Map, Value, json};
use std::time::{Duration, Instant};

pub const DEFAULT_NUM_CTX: u64 = 8192;

pub struct OllamaClient {
    pub root: String,
    pub model: String,
    pub num_ctx: u64,
    agent: ureq::Agent,
}

/// http://host:11434/v1 -> http://host:11434
pub fn root_of(base: &str) -> String {
    let b = base.trim_end_matches('/');
    b.strip_suffix("/v1").unwrap_or(b).to_string()
}

/// True if the server answers Ollama's /api/version.
pub fn is_ollama(base: &str) -> bool {
    let agent = ureq::AgentBuilder::new().timeout(Duration::from_secs(2)).build();
    agent.get(&format!("{}/api/version", root_of(base))).call().ok()
        .and_then(|r| r.into_json::<Value>().ok())
        .is_some_and(|v| v.get("version").is_some())
}

impl OllamaClient {
    pub fn new(base: &str, model: &str, timeout_secs: u64, num_ctx: u64) -> Self {
        let agent = ureq::AgentBuilder::new().timeout_connect(Duration::from_secs(5))
            .timeout(Duration::from_secs(timeout_secs)).build();
        OllamaClient { root: root_of(base), model: model.into(), num_ctx, agent }
    }

    /// Sampling fields become native `options`; thinking switches become `think`.
    pub fn body(&self, max_tokens: u64, sampling: &Map<String, Value>) -> (Map<String, Value>, Option<bool>) {
        let mut options = Map::new();
        options.insert("num_predict".into(), json!(max_tokens));
        options.insert("num_ctx".into(), json!(self.num_ctx));
        for k in ["temperature", "top_p", "top_k", "min_p", "presence_penalty", "frequency_penalty", "seed"] {
            if let Some(v) = sampling.get(k).filter(|v| !v.is_null()) {
                options.insert(k.into(), v.clone());
            }
        }
        let think = sampling.get("chat_template_kwargs").and_then(|c| c["enable_thinking"].as_bool());
        (options, think)
    }

    fn post(&self, path: &str, body: Value) -> Result<(Value, f64)> {
        let t0 = Instant::now();
        let v = crate::client::post_json(&self.agent, &format!("{}{}", self.root, path), &body)?;
        Ok((v, t0.elapsed().as_secs_f64()))
    }
}

fn finish(v: &Value) -> String {
    // Ollama: done_reason "stop" | "length"
    v["done_reason"].as_str().unwrap_or("stop").to_string()
}

fn tokens(v: &Value, text: &str) -> u64 {
    v["eval_count"].as_u64().filter(|&t| t > 0).unwrap_or_else(|| text.split_whitespace().count().max(1) as u64)
}

impl Chat for OllamaClient {
    fn chat(&self, messages: &[Value], max_tokens: u64, sampling: &Map<String, Value>) -> Result<Completion> {
        let (options, think) = self.body(max_tokens, sampling);
        let mut body = json!({"model": self.model, "messages": messages, "stream": false, "options": options});
        if let Some(t) = think {
            body["think"] = json!(t);
        }
        let (v, seconds) = self.post("/api/chat", body)?;
        let content = v["message"]["content"].as_str().unwrap_or("");
        let thinking = v["message"]["thinking"].as_str().unwrap_or("");
        let raw = if thinking.is_empty() { content.to_string() } else { format!("<think>{thinking}</think>{content}") };
        Ok(Completion { text: strip_think(content), completion_tokens: tokens(&v, &raw), raw, seconds,
                        finish_reason: finish(&v) })
    }

    fn complete(&self, prompt: &str, max_tokens: u64, sampling: &Map<String, Value>) -> Result<Completion> {
        let (options, _) = self.body(max_tokens, sampling);
        let body = json!({"model": self.model, "prompt": prompt, "raw": true, "stream": false, "options": options});
        let (v, seconds) = self.post("/api/generate", body)?;
        let raw = v["response"].as_str().unwrap_or("").to_string();
        Ok(Completion { text: raw.clone(), completion_tokens: tokens(&v, &raw), raw, seconds, finish_reason: finish(&v) })
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Backend { OpenAi, Ollama, LlamaCpp }

impl Backend {
    /// Asks the server what it is: ports don't tell, since MLX and older llama-servers share 8080.
    pub fn detect(base: &str) -> Self {
        if is_ollama(base) {
            Backend::Ollama
        } else if crate::llamacpp::is_llamacpp(base) {
            Backend::LlamaCpp
        } else {
            Backend::OpenAi
        }
    }

    /// The name to show; `other` for servers that can't be told apart.
    pub fn name(self, other: String) -> String {
        match self {
            Backend::Ollama => "ollama".into(),
            Backend::LlamaCpp => "llamacpp".into(),
            Backend::OpenAi => other,
        }
    }
}

/// The right client for a server: native for Ollama, else OpenAI-compatible.
pub fn connect(base: &str, model: &str, timeout: u64, backend: Backend, num_ctx: u64) -> Box<dyn Chat> {
    if backend == Backend::Ollama {
        return Box::new(OllamaClient::new(base, model, timeout, num_ctx));
    }
    let mut c = crate::client::Client::new(base, model, timeout);
    c.tag_reasoning = backend == Backend::LlamaCpp;
    Box::new(c)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roots() {
        assert_eq!(root_of("http://127.0.0.1:11434/v1"), "http://127.0.0.1:11434");
        assert_eq!(root_of("http://127.0.0.1:11434/"), "http://127.0.0.1:11434");
    }

    #[test]
    fn sampling_becomes_options_and_think() {
        let c = OllamaClient::new("http://x:11434/v1", "qwen3.5:4b", 10, 8192);
        let s = json!({"temperature": 0.7, "top_k": 20, "min_p": 0.0,
                       "chat_template_kwargs": {"enable_thinking": false}}).as_object().cloned().unwrap();
        let (o, think) = c.body(512, &s);
        assert_eq!((o["num_predict"].clone(), o["num_ctx"].clone(), o["top_k"].clone()), (json!(512), json!(8192), json!(20)));
        assert_eq!(think, Some(false));
        assert!(!o.contains_key("chat_template_kwargs"));
    }
}
