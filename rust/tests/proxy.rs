//! End-to-end: agent ──HTTP──► fullthrottle proxy (real binary) ──HTTP──► fake model server.

use serde_json::{Value, json};
use std::io::{BufRead, BufReader};
use std::process::{Child, Command, Stdio};
use std::thread;

/// Fake mlx_lm.server: routes like a thinking model would.
fn fake_upstream() -> String {
    let server = tiny_http::Server::http("127.0.0.1:0").unwrap();
    let port = server.server_addr().to_ip().unwrap().port();
    thread::spawn(move || {
        for mut req in server.incoming_requests() {
            let mut s = String::new();
            req.as_reader().read_to_string(&mut s).unwrap();
            let url = req.url().to_string();
            if url.starts_with("/api/") { // not Ollama: like mlx_lm.server, 404 on Ollama paths
                let _ = req.respond(tiny_http::Response::from_string("not found").with_status_code(404));
                continue;
            }
            let body = if url.ends_with("/models") {
                json!({"data": [{"id": "mlx-community/Qwen3.5-4B-4bit"}]})
            } else if url.ends_with("/chat/completions") {
                let v: Value = serde_json::from_str(&s).unwrap();
                let all = v["messages"].to_string();
                let text = if all.contains("Reply with exactly one word") {
                    if all.contains("France") { "EASY" } else { "HARD" }
                } else if v["tools"].is_array() {
                    "tool passthrough"
                } else {
                    "Paris"
                };
                json!({"choices": [{"message": {"content": text}, "finish_reason": "stop"}],
                       "usage": {"completion_tokens": 3}})
            } else {
                // /completions: thinking chunk, probe or final answer, by how the prompt ends
                let v: Value = serde_json::from_str(&s).unwrap();
                let p = v["prompt"].as_str().unwrap();
                let max = v["max_tokens"].as_u64().unwrap();
                let (text, toks, fin) = if p.ends_with("**Final answer:**") {
                    (" 42".to_string(), 3, "length")
                } else if p.ends_with("</think>\n\n") {
                    ("The answer is 42.<|im_end|>".to_string(), 8, "stop")
                } else {
                    ("thinking about it... ".to_string(), max, "length")
                };
                json!({"choices": [{"text": text, "finish_reason": fin}], "usage": {"completion_tokens": toks}})
            };
            let h = "Content-Type: application/json".parse::<tiny_http::Header>().unwrap();
            req.respond(tiny_http::Response::from_string(body.to_string()).with_header(h)).unwrap();
        }
    });
    format!("http://127.0.0.1:{port}/v1")
}

struct Proxy(Child, String, #[allow(dead_code)] BufReader<std::process::ChildStdout>);

impl Drop for Proxy {
    fn drop(&mut self) { let _ = self.0.kill(); }
}

fn start_proxy(upstream: &str, extra: &[&str]) -> Proxy {
    let mut child = Command::new(env!("CARGO_BIN_EXE_fullthrottle"))
        .args(["proxy", "--upstream", upstream, "--port", "0", "--router", "model"]).args(extra)
        .stdout(Stdio::piped()).stderr(Stdio::null()).spawn().unwrap();
    let mut out = BufReader::new(child.stdout.take().unwrap());
    let mut line = String::new();
    out.read_line(&mut line).unwrap();
    let url = line.split_whitespace().find(|w| w.starts_with("http://")).unwrap().to_string();
    Proxy(child, url, out)
}

fn ask(proxy: &str, body: Value) -> String {
    ureq::post(&format!("{proxy}/chat/completions")).send_json(body).unwrap().into_string().unwrap()
}

#[test]
fn easy_question_is_answered_without_thinking() {
    let p = start_proxy(&fake_upstream(), &[]);
    let v: Value = serde_json::from_str(&ask(&p.1, json!({"messages": [
        {"role": "user", "content": "What is the capital of France?"}]}))).unwrap();
    assert_eq!(v["choices"][0]["message"]["content"], "Paris");
    assert_eq!(v["fullthrottle"]["route"], "easy");
    assert_eq!(v["fullthrottle"]["think_tokens"], 0);
}

#[test]
fn hard_question_stops_when_the_answer_settles() {
    let p = start_proxy(&fake_upstream(), &["--chunk", "256", "--stable", "2"]);
    let v: Value = serde_json::from_str(&ask(&p.1, json!({"model": "mlx-community/Qwen3.5-4B-4bit",
        "messages": [{"role": "user", "content": "A tricky puzzle"}]}))).unwrap();
    assert_eq!(v["choices"][0]["message"]["content"], "The answer is 42.");
    assert_eq!(v["fullthrottle"]["route"], "hard");
    assert_eq!(v["fullthrottle"]["stopped"], "stable");
    assert_eq!(v["fullthrottle"]["think_tokens"], 512); // two chunks, then the probes agreed
    assert_eq!(v["fullthrottle"]["probes"], json!(["42", "42"]));
}

#[test]
fn tool_calls_pass_through_untouched() {
    let p = start_proxy(&fake_upstream(), &[]);
    let v: Value = serde_json::from_str(&ask(&p.1, json!({"messages": [{"role": "user", "content": "x"}],
        "tools": [{"type": "function", "function": {"name": "f", "parameters": {}}}]}))).unwrap();
    assert_eq!(v["choices"][0]["message"]["content"], "tool passthrough");
    assert!(v.get("fullthrottle").is_none());
}

#[test]
fn stream_requests_get_server_sent_events() {
    let p = start_proxy(&fake_upstream(), &[]);
    let out = ask(&p.1, json!({"stream": true, "messages": [
        {"role": "user", "content": "What is the capital of France?"}]}));
    assert!(out.starts_with("data: ") && out.contains("Paris") && out.trim_end().ends_with("data: [DONE]"), "{out}");
}

#[test]
fn cache_returns_repeated_answers_instantly() {
    let p = start_proxy(&fake_upstream(), &["--cache"]);
    let body = json!({"messages": [{"role": "user", "content": "What is the capital of France?"}]});
    ask(&p.1, body.clone());
    let v: Value = serde_json::from_str(&ask(&p.1, body)).unwrap();
    assert_eq!(v["fullthrottle"]["stopped"], "cache (direct)");
}

#[test]
fn models_endpoint_is_forwarded() {
    let p = start_proxy(&fake_upstream(), &[]);
    let v: Value = ureq::get(&format!("{}/models", p.1)).call().unwrap().into_json().unwrap();
    assert_eq!(v["data"][0]["id"], "mlx-community/Qwen3.5-4B-4bit");
}

#[test]
fn dead_model_server_gets_a_clear_502() {
    // grab a free port, then close it so nothing is listening there
    let port = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
    let upstream = format!("http://127.0.0.1:{port}/v1");
    let p = start_proxy(&upstream, &[]);
    let r = ureq::post(&format!("{}/chat/completions", p.1))
        .send_json(json!({"messages": [{"role": "user", "content": "hi"}]}));
    match r {
        Err(ureq::Error::Status(502, resp)) => {
            let body = resp.into_string().unwrap();
            assert!(body.contains("Can't reach the model server"), "{body}");
            assert!(body.contains(&upstream), "{body}");
        }
        other => panic!("expected 502, got {other:?}"),
    }
    let r = ureq::post(&format!("{}/chat/completions", p.1)).send_json(json!({
        "model": "mlx-community/Qwen3.5-4B-4bit", "messages": [{"role": "user", "content": "hi"}]}));
    match r {
        Err(ureq::Error::Status(502, resp)) =>
            assert!(resp.into_string().unwrap().contains("Can't reach the model server")),
        other => panic!("expected 502, got {other:?}"),
    }
}
