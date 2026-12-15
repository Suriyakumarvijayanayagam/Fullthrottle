//! End-to-end against a fake Ollama (native API), checking what FullThrottle sends it.

use serde_json::{Value, json};
use std::io::{BufRead, BufReader};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::thread;

type Log = Arc<Mutex<Vec<(String, Value)>>>;

/// Fake Ollama running qwen3.5:4b. Thinks by default unless `think: false`;
/// /api/ps reports the given context length.
fn fake_ollama(ctx: u64) -> (String, Log) {
    let server = tiny_http::Server::http("127.0.0.1:0").unwrap();
    let port = server.server_addr().to_ip().unwrap().port();
    let log: Log = Arc::new(Mutex::new(vec![]));
    let l2 = log.clone();
    thread::spawn(move || {
        for mut req in server.incoming_requests() {
            let mut s = String::new();
            req.as_reader().read_to_string(&mut s).unwrap();
            let url = req.url().to_string();
            let v: Value = serde_json::from_str(&s).unwrap_or(Value::Null);
            l2.lock().unwrap().push((url.clone(), v.clone()));
            let body = match url.as_str() {
                "/api/version" => json!({"version": "0.40.0"}),
                "/v1/models" => json!({"data": [{"id": "qwen3.5:4b"}]}),
                "/api/ps" => json!({"models": [{"name": "qwen3.5:4b", "context_length": ctx}]}),
                "/api/chat" => {
                    let all = v["messages"].to_string();
                    let off = v["think"] == json!(false);
                    let (content, thinking, n) = if all.contains("Reply with exactly one word") {
                        (if all.contains("France") { "EASY" } else { "HARD" }, "", 2)
                    } else if all.contains("17 * 23") {
                        if off { ("391", "", 4) } else { ("391", "hmm let me think step by step...", 312) }
                    } else {
                        ("Paris", "", 3)
                    };
                    json!({"message": {"role": "assistant", "content": content, "thinking": thinking},
                           "done": true, "done_reason": "stop", "eval_count": n})
                }
                "/api/generate" => {
                    let p = v["prompt"].as_str().unwrap();
                    let max = v["options"]["num_predict"].as_u64().unwrap();
                    let (text, n, fin) = if p.ends_with("**Final answer:**") { (" 42".to_string(), 3, "length") }
                        else if p.ends_with("</think>\n\n") { ("The answer is 42.".to_string(), 6, "stop") }
                        else { ("thinking... ".to_string(), max, "length") };
                    json!({"response": text, "done": true, "done_reason": fin, "eval_count": n})
                }
                _ => json!({"error": "not found"}),
            };
            let h = "Content-Type: application/json".parse::<tiny_http::Header>().unwrap();
            req.respond(tiny_http::Response::from_string(body.to_string()).with_header(h)).unwrap();
        }
    });
    (format!("http://127.0.0.1:{port}/v1"), log)
}

struct Proxy(Child, String, #[allow(dead_code)] BufReader<std::process::ChildStdout>);
impl Drop for Proxy {
    fn drop(&mut self) { let _ = self.0.kill(); }
}

fn start_proxy(upstream: &str) -> Proxy {
    let mut child = Command::new(env!("CARGO_BIN_EXE_fullthrottle"))
        .args(["proxy", "--upstream", upstream, "--port", "0", "--chunk", "256", "--router", "model", "--stable", "2"])
        .stdout(Stdio::piped()).stderr(Stdio::null()).spawn().unwrap();
    let mut out = BufReader::new(child.stdout.take().unwrap());
    let mut line = String::new();
    out.read_line(&mut line).unwrap();
    let url = line.split_whitespace().find(|w| w.starts_with("http://")).unwrap().to_string();
    Proxy(child, url, out)
}

fn ask(proxy: &str, q: &str) -> Value {
    ureq::post(&format!("{proxy}/chat/completions"))
        .send_json(json!({"messages": [{"role": "user", "content": q}]})).unwrap().into_json().unwrap()
}

#[test]
fn proxy_uses_ollamas_native_api() {
    let (up, log) = fake_ollama(8192);
    let p = start_proxy(&up);

    let easy = ask(&p.1, "What is the capital of France?");
    assert_eq!(easy["choices"][0]["message"]["content"], "Paris");
    assert_eq!(easy["fullthrottle"]["route"], "easy");

    let hard = ask(&p.1, "A tricky puzzle");
    assert_eq!(hard["choices"][0]["message"]["content"], "The answer is 42.");
    assert_eq!(hard["fullthrottle"]["stopped"], "stable");

    let log = log.lock().unwrap();
    let chats: Vec<&Value> = log.iter().filter(|(u, _)| u == "/api/chat").map(|(_, v)| v).collect();
    let gens: Vec<&Value> = log.iter().filter(|(u, _)| u == "/api/generate").map(|(_, v)| v).collect();
    // router + easy answer go to /api/chat with thinking off, via Ollama's own switch
    assert!(chats.len() >= 2 && chats.iter().all(|v| v["think"] == json!(false)));
    // hard path: raw prompts in Qwen's format, with a context big enough for reasoning
    assert!(!gens.is_empty());
    assert!(gens.iter().all(|v| v["raw"] == json!(true) && v["options"]["num_ctx"] == json!(8192)));
    assert!(gens[0]["prompt"].as_str().unwrap().ends_with("<|im_start|>assistant\n<think>\n"));
}

#[test]
fn doctor_detects_ollama_its_small_context_and_the_thinking_trap() {
    let (up, _) = fake_ollama(4096);
    let out = Command::new(env!("CARGO_BIN_EXE_fullthrottle"))
        .args(["doctor", "--server", &up, "--python", "/nonexistent/python"]).output().unwrap();
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(text.contains("ollama at"), "{text}");
    assert!(text.contains("4096-token context"), "{text}");
    assert!(text.contains("312 tokens without the switch, 4 with it"), "{text}");
    assert!(text.contains("`\"think\": false`") && !text.contains("chat_template_kwargs"), "{text}");
}
