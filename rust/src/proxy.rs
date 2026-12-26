//! OpenAI-compatible proxy: point any local agent at FullThrottle instead of the model
//! server, and it gets smart thinking with no code changes.
//!
//!   agent ──► fullthrottle proxy (:8090) ──► mlx_lm.server / LM Studio / Ollama / llama-server
//!
//! Smart thinking applies to plain chat requests to Qwen-family models. Everything else is
//! passed through untouched: tool calls, requests that set thinking themselves, other models.

use crate::client::list_models;
use crate::llamacpp;
use crate::ollama::{self, Backend};
use crate::presets;
use crate::smart::{self, Cache, SmartConfig, SmartResult};
use anyhow::{Result, anyhow};
use serde_json::{Map, Value, json};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

const SAMPLING_KEYS: [&str; 7] = ["temperature", "top_p", "top_k", "min_p", "presence_penalty",
                                   "frequency_penalty", "seed"];

pub struct ProxyConfig {
    pub upstream: String,
    pub port: u16,
    pub smart: SmartConfig,
    pub cache: bool,
    pub timeout: u64,
    pub num_ctx: u64,
}

/// Why a request skips smart thinking, if it does.
pub fn passthrough_reason(body: &Value, model: &str) -> Option<&'static str> {
    if body["tools"].as_array().is_some_and(|t| !t.is_empty()) {
        return Some("tool calls");
    }
    if !body["chat_template_kwargs"]["enable_thinking"].is_null() || !body["reasoning_effort"].is_null()
        || !body["reasoning"].is_null() || !body["think"].is_null() {
        return Some("request sets thinking itself");
    }
    if !model.to_lowercase().contains("qwen") {
        return Some("not a Qwen-family model");
    }
    None
}

fn sampling_from(body: &Value) -> Map<String, Value> {
    SAMPLING_KEYS.iter().filter_map(|k| body.get(*k).filter(|v| !v.is_null()).map(|v| (k.to_string(), v.clone())))
        .collect()
}

pub fn defaults(mut s: Map<String, Value>, preset: &str) -> Map<String, Value> {
    if !s.contains_key("temperature") {
        for (k, v) in presets::get(preset).unwrap() {
            if k != "chat_template_kwargs" {
                s.entry(k).or_insert(v);
            }
        }
    }
    s
}

fn now() -> u64 { SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0) }

pub fn completion_json(model: &str, r: &SmartResult) -> Value {
    json!({
        "id": format!("chatcmpl-ft-{}", now()), "object": "chat.completion", "created": now(),
        "model": model,
        "choices": [{"index": 0, "finish_reason": if r.cut_off { "length" } else { "stop" },
                     "message": {"role": "assistant", "content": r.content,
                                 "reasoning_content": if r.reasoning.is_empty() { Value::Null } else { json!(r.reasoning) }}}],
        "usage": {"prompt_tokens": 0, "completion_tokens": r.total_tokens(), "total_tokens": r.total_tokens()},
        "fullthrottle": {"route": r.route, "stopped": r.stopped, "think_tokens": r.think_tokens,
                         "answer_tokens": r.answer_tokens, "overhead_tokens": r.overhead_tokens,
                         "probes": r.probes, "cut_off": r.cut_off, "seconds": (r.seconds * 10.0).round() / 10.0}
    })
}

/// A full answer sent as server-sent events, for agents that asked for stream=true.
pub fn sse(full: &Value) -> String {
    let content = full["choices"][0]["message"]["content"].as_str().unwrap_or("");
    let base = json!({"id": full["id"], "object": "chat.completion.chunk", "created": full["created"], "model": full["model"]});
    let chunk = |delta: Value, fin: Value| {
        let mut c = base.clone();
        c["choices"] = json!([{"index": 0, "delta": delta, "finish_reason": fin}]);
        format!("data: {c}\n\n")
    };
    let mut out = chunk(json!({"role": "assistant", "content": content}), Value::Null);
    out += &chunk(json!({}), full["choices"][0]["finish_reason"].clone());
    out + "data: [DONE]\n\n"
}

fn forward(upstream: &str, path: &str, body: Option<Value>, timeout: u64) -> Result<Value> {
    let agent = ureq::AgentBuilder::new().timeout(Duration::from_secs(timeout)).build();
    let url = format!("{}{}", upstream.trim_end_matches('/'), path);
    let resp = match body {
        Some(b) => agent.post(&url).send_json(b),
        None => agent.get(&url).call(),
    }.map_err(|e| anyhow!("upstream: {e}"))?;
    Ok(resp.into_json()?)
}

pub struct Handler {
    cfg: ProxyConfig,
    cache: Cache,
    default_model: Option<String>,
    backend: Backend,
}

impl Handler {
    pub fn new(cfg: ProxyConfig) -> Self {
        let default_model = list_models(&cfg.upstream, 3).and_then(|v| v.into_iter().next());
        let backend = Backend::detect(&cfg.upstream);
        Handler { cfg, cache: Cache::new(256), default_model, backend }
    }

    /// Returns (status, content type, body).
    pub fn handle(&mut self, method: &str, path: &str, body: &str) -> (u16, &'static str, String) {
        let path = path.split('?').next().unwrap_or(path).trim_end_matches('/');
        match (method, path) {
            ("GET", "/v1/models") => match forward(&self.cfg.upstream, "/models", None, 10) {
                Ok(v) => (200, "application/json", v.to_string()),
                Err(e) => err(502, &friendly_error(&format!("{e:#}"), &self.cfg.upstream)),
            },
            ("POST", "/v1/chat/completions") => match serde_json::from_str::<Value>(body) {
                Err(e) => err(400, &format!("invalid JSON: {e}")),
                Ok(b) => match self.chat(b) {
                    Ok((v, stream)) => if stream { (200, "text/event-stream", sse(&v)) }
                                       else { (200, "application/json", v.to_string()) },
                    Err(e) => {
                        let msg = friendly_error(&format!("{e:#}"), &self.cfg.upstream);
                        log(msg.clone());
                        err(502, &msg)
                    }
                },
            },
            ("GET", "/health") | ("GET", "") => (200, "application/json",
                json!({"ok": true, "upstream": self.cfg.upstream}).to_string()),
            _ => err(404, &format!("{method} {path} is not handled by fullthrottle proxy")),
        }
    }

    fn chat(&mut self, mut body: Value) -> Result<(Value, bool)> {
        let stream = body["stream"].as_bool().unwrap_or(false);
        if self.default_model.is_none() && body["model"].as_str().is_none_or(|m| m.is_empty()) {
            // the model server may have started after the proxy: ask again
            match list_models(&self.cfg.upstream, 3) {
                None if llamacpp::loading(&self.cfg.upstream) => return Err(anyhow!("Loading model")),
                None => return Err(anyhow!("upstream not reachable: Connection refused or no answer")),
                Some(v) => self.default_model = v.into_iter().next(),
            }
        }
        let model = body["model"].as_str().map(String::from).filter(|m| !m.is_empty())
            .or_else(|| self.default_model.clone())
            .ok_or_else(|| anyhow!("no model in request and none listed upstream"))?;
        if let Some(why) = passthrough_reason(&body, &model) {
            body["stream"] = json!(false);
            body["model"] = json!(model);
            let v = forward(&self.cfg.upstream, "/chat/completions", Some(body), self.cfg.timeout)?;
            log(format!("passthrough ({why})"));
            return Ok((v, stream));
        }
        let messages = body["messages"].as_array().cloned().ok_or_else(|| anyhow!("missing messages"))?;
        let sampling = sampling_from(&body);
        let mut sc = self.cfg.smart.clone();
        if let Some(m) = body["max_tokens"].as_u64().or_else(|| body["max_completion_tokens"].as_u64()) {
            sc.max_answer = m;
        }
        let key = Cache::key(&model, &messages, &sampling);
        if self.cfg.cache && let Some(mut hit) = self.cache.get(&key) {
            hit.stopped = format!("cache ({})", hit.stopped);
            hit.seconds = 0.0;
            log("cache hit".into());
            return Ok((completion_json(&model, &hit), stream));
        }
        let client = ollama::connect(&self.cfg.upstream, &model, self.cfg.timeout, self.backend, self.cfg.num_ctx);
        let r = smart::answer(client.as_ref(), &messages, &defaults(sampling.clone(), "qwen-nothink"),
                              &defaults(sampling, "qwen-think"), &sc)?;
        log(format!("{} / {}: think {} + answer {} + overhead {} tokens, {:.1}s, probes {:?}",
                  r.route, r.stopped, r.think_tokens, r.answer_tokens, r.overhead_tokens, r.seconds, r.probes));
        if self.cfg.cache {
            self.cache.put(key, r.clone());
        }
        Ok((completion_json(&model, &r), stream))
    }
}

/// Turn a raw upstream error into a message that says what happened and what to do.
pub fn friendly_error(e: &str, upstream: &str) -> String {
    if e.contains("empty prompt") {
        format!("The model server at {upstream} hit a known mlx-lm 0.32 bug (continuing a fully cached reply) \
                 and stopped generating. Restart it with `fullthrottle serve --model <model> --run`, which sets \
                 --prompt-cache-size 0. Details: {e}")
    } else if e.contains("Loading model") {
        format!("llama-server at {upstream} is still loading its model. Try again in a minute. Details: {e}")
    } else if e.contains("exceed_context_size_error") {
        format!("The request doesn't fit llama-server's context at {upstream}. Restart it with a bigger one, e.g. \
                 `-c 8192 -np 1`. Details: {e}")
    } else if e.contains("Connection refused") || e.contains("onnection reset") || e.contains("Connection Failed")
        || e.contains("connection") && e.contains("refused") {
        format!("Can't reach the model server at {upstream}. Start it (`fullthrottle serve --model <model> --run` \
                 for MLX, `ollama serve`, or `llama-server -m <model.gguf> -c 8192 -np 1`) and try again. Details: {e}")
    } else if e.contains("timed out") || e.contains("Timeout") {
        format!("The model server at {upstream} didn't answer in time. Long replies take minutes on small \
                 machines; check it's still running. Details: {e}")
    } else {
        format!("Model server error from {upstream}: {e}")
    }
}

fn log(msg: String) {
    use std::io::Write;
    let _ = writeln!(std::io::stderr(), "[fullthrottle] {msg}");
}

fn err(code: u16, msg: &str) -> (u16, &'static str, String) {
    (code, "application/json", json!({"error": {"message": msg, "type": "fullthrottle_proxy"}}).to_string())
}

pub fn run(cfg: ProxyConfig) -> Result<()> {
    let server = tiny_http::Server::http(("127.0.0.1", cfg.port)).map_err(|e| anyhow!("bind: {e}"))?;
    let port = server.server_addr().to_ip().map(|a| a.port()).unwrap_or(cfg.port);
    {
        // never die because nobody is reading our output
        use std::io::Write;
        let mut out = std::io::stdout();
        let _ = writeln!(out, "fullthrottle proxy listening on http://127.0.0.1:{port}/v1  (upstream {})\n\
                               point your agent's OpenAI base URL here; Ctrl-C to stop", cfg.upstream);
        let _ = out.flush();
    }
    let mut h = Handler::new(cfg);
    if h.backend == Backend::Ollama {
        log(format!("upstream is Ollama: using its native API (think, raw prompts, num_ctx={})", h.cfg.num_ctx));
    }
    for mut req in server.incoming_requests() {
        let mut body = String::new();
        let _ = req.as_reader().read_to_string(&mut body);
        let (code, ctype, out) = h.handle(req.method().as_str(), req.url(), &body);
        let header = tiny_http::Header::from_bytes("Content-Type", ctype).unwrap();
        let _ = req.respond(tiny_http::Response::from_string(out).with_status_code(code).with_header(header));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn passthrough_rules() {
        assert_eq!(passthrough_reason(&json!({"tools": [{"type": "function"}]}), "qwen"), Some("tool calls"));
        assert_eq!(passthrough_reason(&json!({"chat_template_kwargs": {"enable_thinking": true}}), "qwen"),
                   Some("request sets thinking itself"));
        assert_eq!(passthrough_reason(&json!({}), "llama-3"), Some("not a Qwen-family model"));
        assert_eq!(passthrough_reason(&json!({"reasoning_effort": "none"}), "qwen3.5:4b"),
                   Some("request sets thinking itself"));
        assert_eq!(passthrough_reason(&json!({"tools": []}), "Qwen3.5-4B"), None);
    }

    #[test]
    fn sampling_defaults_only_when_unset() {
        let s = defaults(sampling_from(&json!({"temperature": 0.2, "messages": []})), "qwen-think");
        assert_eq!(s["temperature"], json!(0.2));
        assert!(!s.contains_key("top_k"));
        let s = defaults(Map::new(), "qwen-think");
        assert_eq!(s["temperature"], json!(1.0));
        assert!(!s.contains_key("chat_template_kwargs"));
    }

    #[test]
    fn errors_say_what_to_do() {
        let u = "http://127.0.0.1:8080/v1";
        assert!(friendly_error("HTTP 500 ValueError: Sequence 23 has an empty prompt.", u).contains("--prompt-cache-size 0"));
        assert!(friendly_error("upstream: Connection refused (os error 61)", u).contains("Can't reach the model server"));
        assert!(friendly_error("HTTP 503 {\"error\":{\"message\":\"Loading model\"}}", u).contains("still loading"));
        assert!(friendly_error("HTTP 400 {\"type\":\"exceed_context_size_error\"}", u).contains("-c 8192"));
        assert!(friendly_error("something else", u).starts_with("Model server error"));
    }

    #[test]
    fn sse_shape() {
        let r = SmartResult { content: "hi".into(), route: "easy".into(), ..Default::default() };
        let out = sse(&completion_json("m", &r));
        assert!(out.starts_with("data: {") && out.ends_with("data: [DONE]\n\n"));
        assert!(out.contains("\"delta\":{\"content\":\"hi\",\"role\":\"assistant\"}")
                || out.contains("\"delta\":{\"role\":\"assistant\",\"content\":\"hi\"}"));
    }
}
