//! Minimal OpenAI-compatible chat client (mlx_lm.server, LM Studio, Ollama, llama.cpp).

use anyhow::{Context, Result, anyhow};
use regex::Regex;
use serde_json::{Map, Value, json};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

#[derive(Debug, Clone, Default)]
pub struct Completion {
    /// Visible answer, thinking stripped.
    pub text: String,
    /// Full raw text (reasoning + content).
    pub raw: String,
    pub completion_tokens: u64,
    pub seconds: f64,
    pub finish_reason: String,
}

impl Completion {
    pub fn tokens_per_second(&self) -> f64 {
        if self.seconds > 0.0 { self.completion_tokens as f64 / self.seconds } else { 0.0 }
    }
}

/// Anything that can answer a chat request. The HTTP client implements it;
/// tests implement it with a scripted fake model.
pub trait Chat {
    fn chat(&self, messages: &[Value], max_tokens: u64, sampling: &Map<String, Value>)
        -> Result<Completion>;

    /// Raw text completion (/v1/completions): the caller controls the exact prompt text,
    /// which smart thinking needs to stop and resume inside a <think> block.
    fn complete(&self, _prompt: &str, _max_tokens: u64, _sampling: &Map<String, Value>)
        -> Result<Completion> {
        Err(anyhow!("text completions not supported by this backend"))
    }
}

pub fn strip_think(raw: &str) -> String {
    static RE: OnceLock<Regex> = OnceLock::new();
    let re = RE.get_or_init(|| Regex::new(r"(?s)<think>.*?</think>").unwrap());
    let text = re.replace_all(raw, "").trim().to_string();
    match text.rfind("</think>") {
        Some(i) => text[i + "</think>".len()..].trim().to_string(),
        None => text,
    }
}

pub struct Client {
    pub base_url: String,
    pub model: String,
    /// Put reasoning_content back inside <think> tags in `raw` (llama-server), so it can be told
    /// from the answer.
    pub tag_reasoning: bool,
    agent: ureq::Agent,
}

impl Client {
    pub fn new(base_url: &str, model: &str, timeout_secs: u64) -> Self {
        let agent = ureq::AgentBuilder::new()
            .timeout_connect(Duration::from_secs(5))
            .timeout(Duration::from_secs(timeout_secs))
            .build();
        Client { base_url: base_url.trim_end_matches('/').to_string(), model: model.into(), tag_reasoning: false, agent }
    }
}

impl Chat for Client {
    fn chat(&self, messages: &[Value], max_tokens: u64, sampling: &Map<String, Value>)
        -> Result<Completion> {
        let mut body = json!({"model": self.model, "messages": messages, "stream": false,
                              "max_tokens": max_tokens});
        let obj = body.as_object_mut().unwrap();
        for (k, v) in sampling {
            if !v.is_null() {
                obj.insert(k.clone(), v.clone());
            }
        }
        let t0 = Instant::now();
        let data = post(&self.agent, &format!("{}/chat/completions", self.base_url), body)?;
        let mut c = parse_completion(&data, t0.elapsed().as_secs_f64())?;
        let msg = &data["choices"][0]["message"];
        if let Some(r) = msg["reasoning_content"].as_str().filter(|r| self.tag_reasoning && !r.trim().is_empty()) {
            c.raw = format!("<think>{r}</think>{}", msg["content"].as_str().unwrap_or(""));
        }
        Ok(c)
    }

    fn complete(&self, prompt: &str, max_tokens: u64, sampling: &Map<String, Value>)
        -> Result<Completion> {
        let mut body = json!({"model": self.model, "prompt": prompt, "max_tokens": max_tokens,
                              "stream": false});
        let obj = body.as_object_mut().unwrap();
        for (k, v) in sampling {
            if !v.is_null() && k != "chat_template_kwargs" {
                obj.insert(k.clone(), v.clone());
            }
        }
        let t0 = Instant::now();
        let data = post(&self.agent, &format!("{}/completions", self.base_url), body)?;
        parse_text_completion(&data, t0.elapsed().as_secs_f64())
    }
}

/// POST JSON with one retry on a transient failure (connection error or HTTP 5xx), so a
/// single hiccup doesn't end an agent's whole task. Client errors (4xx) are not retried.
pub fn post_json(agent: &ureq::Agent, url: &str, body: &Value) -> Result<Value> {
    let mut last = anyhow!("no attempt made");
    for attempt in 0..2 {
        if attempt > 0 {
            std::thread::sleep(std::time::Duration::from_millis(retry_delay_ms()));
        }
        match agent.post(url).send_json(body.clone()) {
            Ok(resp) => return resp.into_json().context("server returned invalid JSON"),
            Err(ureq::Error::Status(code, r)) => {
                let detail = r.into_string().unwrap_or_default();
                last = anyhow!("HTTP {code} {}", detail.chars().take(300).collect::<String>());
                if code < 500 {
                    break;
                }
            }
            Err(other) => last = anyhow!(other),
        }
    }
    Err(last)
}

fn retry_delay_ms() -> u64 {
    std::env::var("FULLTHROTTLE_RETRY_MS").ok().and_then(|v| v.parse().ok()).unwrap_or(1000)
}

fn post(agent: &ureq::Agent, url: &str, body: Value) -> Result<Value> {
    post_json(agent, url, &body)
}

pub fn parse_text_completion(data: &Value, seconds: f64) -> Result<Completion> {
    let choice = data["choices"].get(0).ok_or_else(|| anyhow!("no choices in response"))?;
    let raw = choice["text"].as_str().unwrap_or("").to_string();
    let toks = data["usage"]["completion_tokens"].as_u64().filter(|&t| t > 0)
        .unwrap_or_else(|| raw.split_whitespace().count().max(1) as u64);
    Ok(Completion { text: raw.clone(), raw, completion_tokens: toks, seconds,
                    finish_reason: choice["finish_reason"].as_str().unwrap_or("").to_string() })
}

pub fn parse_completion(data: &Value, seconds: f64) -> Result<Completion> {
    let choice = data["choices"].get(0).ok_or_else(|| anyhow!("no choices in response"))?;
    let msg = &choice["message"];
    let content = msg["content"].as_str().unwrap_or("");
    let reasoning = msg["reasoning_content"].as_str()
        .or_else(|| msg["reasoning"].as_str()).unwrap_or("");
    let raw = format!("{reasoning}{content}");
    let toks = data["usage"]["completion_tokens"].as_u64()
        .filter(|&t| t > 0)
        .unwrap_or_else(|| raw.split_whitespace().count().max(1) as u64);
    Ok(Completion {
        text: strip_think(content),
        raw,
        completion_tokens: toks,
        seconds,
        finish_reason: choice["finish_reason"].as_str().unwrap_or("").to_string(),
    })
}

/// GET {base}/models with a short timeout. Returns the model ids, or None if unreachable.
pub fn list_models(base: &str, timeout_secs: u64) -> Option<Vec<String>> {
    let agent = ureq::AgentBuilder::new().timeout(Duration::from_secs(timeout_secs)).build();
    let v: Value = agent.get(&format!("{}/models", base.trim_end_matches('/')))
        .call().ok()?.into_json().ok()?;
    Some(v["data"].as_array().map(|a| a.iter()
        .filter_map(|m| m["id"].as_str().map(String::from)).collect()).unwrap_or_default())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A server that answers each request with the next (status, body) in the list.
    fn scripted(replies: Vec<(u16, &'static str)>) -> (String, std::sync::Arc<std::sync::atomic::AtomicUsize>) {
        let server = tiny_http::Server::http("127.0.0.1:0").unwrap();
        let url = format!("http://{}/x", server.server_addr().to_ip().unwrap());
        let hits = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let h = hits.clone();
        std::thread::spawn(move || {
            for (status, body) in replies {
                let Ok(req) = server.recv() else { return };
                h.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                let _ = req.respond(tiny_http::Response::from_string(body).with_status_code(status));
            }
        });
        (url, hits)
    }

    #[test]
    fn retries_once_on_5xx_but_not_on_4xx() {
        unsafe { std::env::set_var("FULLTHROTTLE_RETRY_MS", "10") };
        let agent = ureq::AgentBuilder::new().build();
        let (url, hits) = scripted(vec![(503, "busy"), (200, "{\"ok\":true}")]);
        assert_eq!(post_json(&agent, &url, &json!({})).unwrap()["ok"], true);
        assert_eq!(hits.load(std::sync::atomic::Ordering::SeqCst), 2);

        let (url, hits) = scripted(vec![(400, "bad request"), (200, "{}")]);
        let e = post_json(&agent, &url, &json!({})).unwrap_err().to_string();
        assert!(e.contains("HTTP 400"), "{e}");
        assert_eq!(hits.load(std::sync::atomic::Ordering::SeqCst), 1);

        let (url, _) = scripted(vec![(500, "boom"), (500, "boom again")]);
        assert!(post_json(&agent, &url, &json!({})).unwrap_err().to_string().contains("boom again"));
    }

    #[test]
    fn strips_think_blocks() {
        assert_eq!(strip_think("<think>Answer: 1</think>Answer: 2"), "Answer: 2");
        assert_eq!(strip_think("partial</think> it is 9"), "it is 9");
    }

    #[test]
    fn parses_reasoning_and_usage() {
        let d = json!({"choices":[{"message":{"content":"Answer: 3","reasoning_content":"hmm "},
                       "finish_reason":"stop"}],"usage":{"completion_tokens":12}});
        let c = parse_completion(&d, 2.0).unwrap();
        assert_eq!(c.text, "Answer: 3");
        assert_eq!(c.raw, "hmm Answer: 3");
        assert_eq!(c.completion_tokens, 12);
        assert_eq!(c.tokens_per_second(), 6.0);
    }
}
