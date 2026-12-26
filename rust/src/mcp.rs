//! `fullthrottle mcp`: a Model Context Protocol server over stdio, so Claude Code, Claude
//! Desktop and other MCP clients can check and use the user's local model.
//!
//! Protocol: newline-delimited JSON-RPC 2.0 on stdin/stdout. Nothing but protocol messages may
//! go to stdout; logs go to stderr.

use crate::{client, doctor, ollama, presets, proxy, smart};
use anyhow::{Result, anyhow, ensure};
use serde_json::{Map, Value, json};
use std::io::{BufRead, Write};

/// Protocol versions this server can speak, newest first.
pub const VERSIONS: [&str; 4] = ["2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05"];

pub const INSTRUCTIONS: &str = "FullThrottle connects you to a small language model running on the user's own \
computer (MLX, LM Studio, Ollama or llama.cpp). Use ask_local only when the user asks for a local or offline answer, or to compare \
with the local model; it is slower than you, and hard questions can take several minutes. Use local_doctor \
when the user's local model seems slow, weak or broken: it finds setup problems and says how to fix them.";

pub fn tools() -> Value {
    json!([
        {
            "name": "local_models",
            "title": "List local models",
            "description": "List the model servers running on this computer (MLX on :8080, LM Studio on :1234, \
Ollama on :11434, llama.cpp on :9931 or :8080) and the models each one serves.",
            "inputSchema": {"type": "object", "properties": {
                "server": {"type": "string", "description": "Only check this server: mlx, lmstudio, ollama, llamacpp, or a localhost URL ending in /v1"}
            }},
            "annotations": {"readOnlyHint": true, "openWorldHint": false}
        },
        {
            "name": "local_doctor",
            "title": "Check the local model setup",
            "description": "Check this computer and its local model server for the settings that hold small models \
back: thinking switch, sampling fields, memory, power, Ollama's or llama.cpp's context size. Returns each check with a fix. \
Takes about a minute.",
            "inputSchema": {"type": "object", "properties": {
                "server": {"type": "string", "description": "mlx, lmstudio, ollama, llamacpp, or a localhost URL ending in /v1. Default: find one."},
                "model": {"type": "string", "description": "Model id. Default: the server's first model."}
            }},
            "annotations": {"readOnlyHint": true, "openWorldHint": false}
        },
        {
            "name": "ask_local",
            "title": "Ask the local model",
            "description": "Ask the small model on this computer, with FullThrottle's budget rules: answer fast \
without thinking, and give it more room only if the reply is cut off (Qwen models). Other models get one \
plain reply. Easy questions take seconds; hard ones can take several minutes.",
            "inputSchema": {"type": "object", "required": ["prompt"], "properties": {
                "prompt": {"type": "string", "description": "The question or task"},
                "system": {"type": "string", "description": "Optional system prompt"},
                "mode": {"type": "string", "enum": ["auto", "fast", "think"], "default": "auto",
                         "description": "auto: escalate only when cut off; fast: never think; think: always think"},
                "max_total": {"type": "integer", "minimum": 256, "maximum": 32768, "default": 8192,
                              "description": "Most tokens the local model may write in total"},
                "server": {"type": "string", "description": "mlx, lmstudio, ollama, llamacpp, or a localhost URL ending in /v1. Default: find one."},
                "model": {"type": "string", "description": "Model id. Default: the server's first model."}
            }},
            "annotations": {"readOnlyHint": true, "openWorldHint": false}
        }
    ])
}

/// True if the URL points at this computer. Parsed by ureq itself, so the host checked here is
/// the host it connects to (`http://127.0.0.1@example.com` is example.com).
fn is_local(url: &str) -> bool {
    ureq::get(url).request_url().is_ok_and(|u| matches!(u.host(), "localhost" | "127.0.0.1" | "[::1]"))
}

/// The server from the tool call or FULLTHROTTLE_SERVER. Every tool gets it here, so prompts
/// can't be sent to another computer.
fn server_arg(args: &Value) -> Result<Option<String>> {
    let server = args["server"].as_str().map(String::from).or_else(|| std::env::var("FULLTHROTTLE_SERVER").ok())
        .filter(|s| !s.is_empty());
    if let Some(s) = &server {
        ensure!(is_local(&doctor::resolve_server(s)), "Refused server \"{s}\": this MCP server only connects to model \
servers on this computer. Use mlx, lmstudio, ollama, llamacpp, or an http:// URL on localhost, 127.0.0.1 or [::1].");
    }
    Ok(server)
}

fn no_server(server: Option<&str>) -> String {
    if let Some(base) = doctor::loading(server) {
        return format!("No local model server is ready yet: llama-server at {base} is still loading its model. \
Try again in a minute.");
    }
    format!("No local model server found{}. Start one with `fullthrottle serve --model mlx-community/Qwen3.5-4B-4bit --run` \
(MLX), open Ollama, or run `llama-server -m <model.gguf> -c 8192 -np 1`, then try again.",
        server.map_or(" on ports 8080, 1234, 11434 or 9931".to_string(), |s| format!(" at {}", doctor::resolve_server(s))))
}

fn local_models(args: &Value) -> Result<String> {
    let server = server_arg(args)?;
    let cands: Vec<(String, String)> = match &server {
        Some(s) => vec![(s.clone(), doctor::resolve_server(s))],
        None => doctor::SERVERS.iter().map(|(k, u)| (k.to_string(), u.to_string())).collect(),
    };
    let mut out = String::new();
    for (kind, base) in cands {
        if let Some(ids) = client::list_models(&base, 2) {
            let kind = ollama::Backend::detect(&base).name(kind);
            out += &format!("{kind} at {base}: {}\n", if ids.is_empty() { "no models".into() } else { ids.join(", ") });
        }
    }
    if out.is_empty() {
        out = no_server(server.as_deref()) + "\n";
    }
    if let Some(s) = &server {
        out += &format!("Only {s} was checked, because the server argument or FULLTHROTTLE_SERVER limits the check. \
Other model servers on this computer were not checked and may be running.\n");
    }
    Ok(out)
}

fn local_doctor(args: &Value) -> Result<String> {
    let server = server_arg(args)?;
    let a = doctor::DoctorArgs {
        python: None, server: server.as_deref(), model: args["model"].as_str(),
        probe: 0, max_tokens: 4096, // no probe here: it downloads its questions (CLI only)
        sampling: presets::get("qwen-think").unwrap(), json: false, share: false, timeout: 1800,
    };
    let (info, checks, _) = doctor::collect(&a)?;
    Ok(format!("FullThrottle Doctor ({}, {} GB RAM)\n\n{}",
        info.chip.clone().unwrap_or_else(|| info.arch.clone()), info.ram_gb.map_or("?".into(), |r| r.to_string()),
        doctor::report(&checks)))
}

fn ask_local(args: &Value) -> Result<String> {
    let prompt = args["prompt"].as_str().filter(|p| !p.trim().is_empty())
        .ok_or_else(|| anyhow!("prompt is required"))?;
    let server = server_arg(args)?;
    let (_, base, ids) = doctor::discover(server.as_deref()).ok_or_else(|| anyhow!(no_server(server.as_deref())))?;
    let model = args["model"].as_str().map(String::from).or_else(|| ids.first().cloned())
        .ok_or_else(|| anyhow!("the server at {base} lists no models; pass model"))?;
    let max_total = args["max_total"].as_u64().unwrap_or(8192).clamp(256, 32768);
    let mut messages = vec![];
    if let Some(s) = args["system"].as_str().filter(|s| !s.is_empty()) {
        messages.push(json!({"role": "system", "content": s}));
    }
    messages.push(json!({"role": "user", "content": prompt}));
    let c = ollama::connect(&base, &model, 1800, ollama::Backend::detect(&base), ollama::DEFAULT_NUM_CTX);

    if !model.to_lowercase().contains("qwen") {
        let r = c.chat(&messages, max_total, &Map::new())?;
        let cut = if r.finish_reason == "length" { ", cut off: raise max_total" } else { "" };
        return Ok(format!("{}\n\n---\nlocal model {model} at {base}: one plain reply, {} tokens, {:.1}s{cut}",
                          client::strip_think(&r.raw).trim(), r.completion_tokens, r.seconds));
    }
    let mut cfg = smart::SmartConfig { max_total, ..Default::default() };
    cfg.router = match args["mode"].as_str().unwrap_or("auto") {
        "fast" => smart::Router::Never,
        "think" => smart::Router::Always,
        _ => smart::Router::Escalate,
    };
    cfg.max_think = cfg.max_think.min(max_total / 2);
    cfg.fast_budget = cfg.fast_budget.min(max_total);
    let r = smart::answer(c.as_ref(), &messages, &proxy::defaults(Map::new(), "qwen-nothink"),
                          &proxy::defaults(Map::new(), "qwen-think"), &cfg)?;
    let cut = if r.cut_off { "; cut off before finishing: raise max_total" } else { "" };
    Ok(format!("{}\n\n---\nlocal model {model} at {base}: route {} / {}, {} tokens (thinking {}), {:.1}s{cut}",
               r.content.trim(), r.route, r.stopped, r.total_tokens(), r.think_tokens, r.seconds))
}

/// Handle one JSON-RPC message; None for notifications (no reply).
pub fn handle(msg: &Value) -> Option<Value> {
    let id = msg.get("id").cloned();
    let method = msg["method"].as_str().unwrap_or("");
    let id = id?; // notifications (no id) get no reply
    let result: std::result::Result<Value, (i64, String)> = match method {
        "initialize" => {
            let asked = msg["params"]["protocolVersion"].as_str().unwrap_or("");
            let v = if VERSIONS.contains(&asked) { asked } else { VERSIONS[0] };
            Ok(json!({
                "protocolVersion": v,
                "capabilities": {"tools": {"listChanged": false}},
                "serverInfo": {"name": "fullthrottle", "title": "FullThrottle", "version": env!("CARGO_PKG_VERSION")},
                "instructions": INSTRUCTIONS
            }))
        }
        "ping" => Ok(json!({})),
        "tools/list" => Ok(json!({"tools": tools()})),
        "tools/call" => {
            let name = msg["params"]["name"].as_str().unwrap_or("");
            let args = msg["params"].get("arguments").cloned().unwrap_or(json!({}));
            let run = match name {
                "local_models" => Some(local_models(&args)),
                "local_doctor" => Some(local_doctor(&args)),
                "ask_local" => Some(ask_local(&args)),
                _ => None,
            };
            match run {
                None => Err((-32602, format!("unknown tool: {name}"))),
                Some(Ok(text)) => Ok(json!({"content": [{"type": "text", "text": text}], "isError": false})),
                Some(Err(e)) => {
                    let base = server_arg(&args).ok().flatten().map(|s| doctor::resolve_server(&s)).unwrap_or_else(|| "the local server".into());
                    let raw = format!("{e:#}");
                    let text = if raw.starts_with("No local model server") || raw.starts_with("Refused server") || raw.contains("prompt is required") { raw }
                               else { proxy::friendly_error(&raw, &base) };
                    Ok(json!({"content": [{"type": "text", "text": text}], "isError": true}))
                }
            }
        }
        _ => Err((-32601, format!("method not found: {method}"))),
    };
    Some(match result {
        Ok(r) => json!({"jsonrpc": "2.0", "id": id, "result": r}),
        Err((code, m)) => json!({"jsonrpc": "2.0", "id": id, "error": {"code": code, "message": m}}),
    })
}

pub fn run() -> Result<()> {
    eprintln!("fullthrottle mcp {} ready on stdio", env!("CARGO_PKG_VERSION"));
    let stdin = std::io::stdin();
    let mut out = std::io::stdout().lock();
    for line in stdin.lock().lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let reply = match serde_json::from_str::<Value>(&line) {
            Ok(Value::Array(batch)) => { // older clients may batch
                let r: Vec<Value> = batch.iter().filter_map(handle).collect();
                (!r.is_empty()).then_some(Value::Array(r))
            }
            Ok(msg) => handle(&msg),
            Err(e) => Some(json!({"jsonrpc": "2.0", "id": null, "error": {"code": -32700, "message": format!("parse error: {e}")}})),
        };
        if let Some(r) = reply {
            writeln!(out, "{r}")?;
            out.flush()?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn initialize_negotiates_the_version() {
        let r = handle(&json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18"}})).unwrap();
        assert_eq!(r["result"]["protocolVersion"], "2025-06-18");
        assert_eq!(r["result"]["serverInfo"]["name"], "fullthrottle");
        let r = handle(&json!({"jsonrpc":"2.0","id":2,"method":"initialize","params":{"protocolVersion":"1999-01-01"}})).unwrap();
        assert_eq!(r["result"]["protocolVersion"], VERSIONS[0]);
    }

    #[test]
    fn notifications_get_no_reply_and_unknown_methods_error() {
        assert!(handle(&json!({"jsonrpc":"2.0","method":"notifications/initialized"})).is_none());
        let r = handle(&json!({"jsonrpc":"2.0","id":3,"method":"nope"})).unwrap();
        assert_eq!(r["error"]["code"], -32601);
    }

    #[test]
    fn lists_three_tools_with_schemas() {
        let r = handle(&json!({"jsonrpc":"2.0","id":4,"method":"tools/list"})).unwrap();
        let names: Vec<&str> = r["result"]["tools"].as_array().unwrap().iter().map(|t| t["name"].as_str().unwrap()).collect();
        assert_eq!(names, ["local_models", "local_doctor", "ask_local"]);
        assert_eq!(r["result"]["tools"][2]["inputSchema"]["required"], json!(["prompt"]));
    }

    #[test]
    fn only_this_computer_counts_as_local() {
        for url in ["http://localhost:8080/v1", "http://LOCALHOST/v1", "http://127.0.0.1:11434/v1", "http://[::1]:1234/v1",
                    "https://localhost/v1"] {
            assert!(is_local(url), "{url}");
        }
        for url in ["http://example.com/v1", "http://192.168.1.5:11434/v1", "http://0.0.0.0:8080/v1", "http://[::2]/v1",
                    "http://localhost.example.com/v1", "http://127.0.0.1.example.com/v1", "http://127.0.0.1@example.com/v1",
                    "http://localhost:80@example.com/v1", "http://example.com/#@localhost", "http://example.com\\@127.0.0.1/v1",
                    "localhost:8080", "nonsense", ""] {
            assert!(!is_local(url), "{url}");
        }
        for (_, url) in doctor::SERVERS {
            assert!(is_local(url), "{url}");
        }
    }

    #[test]
    fn every_tool_refuses_a_remote_server() {
        for tool in ["local_models", "local_doctor", "ask_local"] {
            let r = handle(&json!({"jsonrpc":"2.0","id":7,"method":"tools/call","params":{"name":tool,
                "arguments":{"prompt":"hi","server":"http://example.com/v1"}}})).unwrap();
            assert_eq!(r["result"]["isError"], true, "{tool}");
            let text = r["result"]["content"][0]["text"].as_str().unwrap();
            assert!(text.starts_with("Refused server \"http://example.com/v1\""), "{tool}: {text}");
        }
    }

    #[test]
    fn the_doctor_tool_has_no_probe() {
        let t = tools();
        assert!(t[1]["inputSchema"]["properties"].get("probe").is_none());
    }

    #[test]
    fn ask_without_prompt_is_a_tool_error() {
        let r = handle(&json!({"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"ask_local","arguments":{}}})).unwrap();
        assert_eq!(r["result"]["isError"], true);
        let r = handle(&json!({"jsonrpc":"2.0","id":6,"method":"tools/call","params":{"name":"zzz","arguments":{}}})).unwrap();
        assert_eq!(r["error"]["code"], -32602);
    }
}
