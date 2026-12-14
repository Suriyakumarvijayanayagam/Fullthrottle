//! End-to-end: the default escalate router through the real proxy binary.

use serde_json::{Value, json};
use std::io::{BufRead, BufReader};
use std::process::{Child, Command, Stdio};
use std::thread;

/// Fake mlx_lm.server: short questions finish within the fast budget; "proof" questions
/// get cut off once and finish when continued.
fn fake_upstream() -> String {
    let server = tiny_http::Server::http("127.0.0.1:0").unwrap();
    let port = server.server_addr().to_ip().unwrap().port();
    thread::spawn(move || {
        for mut req in server.incoming_requests() {
            let mut s = String::new();
            req.as_reader().read_to_string(&mut s).unwrap();
            let url = req.url().to_string();
            if url.starts_with("/api/") {
                let _ = req.respond(tiny_http::Response::from_string("not found").with_status_code(404));
                continue;
            }
            let body = if url.ends_with("/models") {
                json!({"data": [{"id": "mlx-community/Qwen3.5-4B-4bit"}]})
            } else {
                let v: Value = serde_json::from_str(&s).unwrap();
                let p = v["prompt"].as_str().unwrap_or("");
                let max = v["max_tokens"].as_u64().unwrap_or(0);
                let (text, n, fin) = if !p.contains("proof") {
                    ("Paris<|im_end|>".to_string(), 3, "stop")
                } else if p.ends_with("</think>\n\n") {
                    ("Let me work it out step by step. ".to_string(), max, "length")
                } else {
                    ("So the answer is 12.<|im_end|>".to_string(), 40, "stop")
                };
                json!({"choices": [{"text": text, "finish_reason": fin}], "usage": {"completion_tokens": n}})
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

fn start_proxy(upstream: &str) -> Proxy { start_proxy_with(upstream, &[]) }

fn start_proxy_with(upstream: &str, extra: &[&str]) -> Proxy {
    let mut child = Command::new(env!("CARGO_BIN_EXE_fullthrottle"))
        .args(["proxy", "--upstream", upstream, "--port", "0"]).args(extra)  // default: escalate / extend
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
fn easy_questions_finish_in_one_fast_call() {
    let p = start_proxy(&fake_upstream());
    let v = ask(&p.1, "What is the capital of France?");
    assert_eq!(v["choices"][0]["message"]["content"], "Paris");
    assert_eq!(v["fullthrottle"]["route"], "easy");
    assert_eq!(v["fullthrottle"]["stopped"], "direct");
}

#[test]
fn cut_off_replies_are_extended_to_their_end() {
    let p = start_proxy(&fake_upstream());
    let v = ask(&p.1, "Give a proof that ...");
    assert_eq!(v["choices"][0]["message"]["content"],
               "Let me work it out step by step. So the answer is 12.");
    assert_eq!(v["fullthrottle"]["route"], "hard");
    assert_eq!(v["fullthrottle"]["stopped"], "extended");
    assert_eq!(v["fullthrottle"]["answer_tokens"], 1024 + 40);
}

#[test]
fn a_reply_still_cut_off_at_the_budget_is_reported_as_length() {
    let p = start_proxy_with(&fake_upstream(), &["--max-total", "1024"]);
    let v = ask(&p.1, "Give a proof that ...");
    assert_eq!(v["choices"][0]["finish_reason"], "length");
    assert_eq!(v["fullthrottle"]["cut_off"], true);
    let ok = ask(&p.1, "What is the capital of France?");
    assert_eq!(ok["choices"][0]["finish_reason"], "stop");
}
