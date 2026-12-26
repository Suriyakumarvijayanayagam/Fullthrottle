//! End-to-end against a fake llama-server (llama.cpp), checking what FullThrottle sees and sends it.

use serde_json::{Value, json};
use std::io::{BufRead, BufReader, Write};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::thread;

type Log = Arc<Mutex<Vec<(String, Value)>>>;

#[derive(Clone, Copy)]
struct Fake {
    /// false: like mlx_lm.server, which has no /props and doesn't sign its model list
    llama: bool,
    loading: bool,
    /// context per request, as /props reports it
    ctx: u64,
    /// false: enable_thinking=false changes nothing, as with --no-jinja
    switch_works: bool,
}

const LLAMA: Fake = Fake { llama: true, loading: false, ctx: 8192, switch_works: true };

fn error(code: u16, message: &str, kind: &str) -> (u16, Value) {
    (code, json!({"error": {"code": code, "message": message, "type": kind}}))
}

/// "proof" questions get cut off at the token limit. With an 8,192-token context they finish when
/// continued; with a smaller one they fill it, and the next request is refused.
fn reply(f: Fake, path: &str, v: &Value) -> (u16, Value) {
    let max = v["max_tokens"].as_u64().unwrap_or(0);
    let full = || error(400, "request (4096 tokens) exceeds the available context size (4096 tokens), try increasing it",
                        "exceed_context_size_error");
    match path {
        _ if f.loading => error(503, "Loading model", "unavailable_error"),
        "/health" => (200, json!({"status": "ok"})),
        "/v1/models" if f.llama => (200, json!({"object": "list", "data": [
            {"id": "qwen3.5-4b", "object": "model", "owned_by": "llamacpp", "meta": {"n_ctx_train": 262144}}]})),
        "/v1/models" => (200, json!({"object": "list", "data": [{"id": "qwen3.5-4b", "object": "model"}]})),
        "/props" if f.llama => (200, json!({"default_generation_settings": {"params": {}, "n_ctx": f.ctx},
                                            "total_slots": 1, "build_info": "b1-fake"})),
        "/v1/chat/completions" => {
            let msgs = v["messages"].as_array().unwrap();
            let all = v["messages"].to_string();
            let off = f.switch_works && v["chat_template_kwargs"]["enable_thinking"] == json!(false);
            let (content, reasoning, n, fin) = if all.contains("17 * 23") {
                if off { ("391", None, 4, "stop") } else { ("391", Some("hmm, step by step..."), 250, "stop") }
            } else if msgs.len() > 1 {
                if f.ctx < 8192 { return full(); }
                ("second half.", None, 20, "stop")
            } else {
                ("first half, ", None, max, "length")
            };
            let mut msg = json!({"role": "assistant", "content": content});
            if let Some(r) = reasoning {
                msg["reasoning_content"] = json!(r);
            }
            (200, json!({"object": "chat.completion", "choices": [{"index": 0, "message": msg, "finish_reason": fin}],
                         "usage": {"completion_tokens": n, "prompt_tokens": 20, "total_tokens": n + 20}}))
        }
        "/v1/completions" => {
            let p = v["prompt"].as_str().unwrap();
            let (text, n, fin) = if !p.contains("proof") {
                ("Paris", 3, "stop")
            } else if p.ends_with("</think>\n\n") {
                ("Step one. ", max, "length")
            } else if f.ctx >= 8192 {
                ("The answer is 12.", 40, "stop")
            } else if p.ends_with("Step one. ") {
                ("Step two. ", f.ctx - 1024, "length")
            } else {
                return full();
            };
            (200, json!({"object": "text_completion", "choices": [{"index": 0, "text": text, "finish_reason": fin}],
                         "usage": {"completion_tokens": n, "prompt_tokens": 20, "total_tokens": n + 20}}))
        }
        _ => error(404, "File Not Found", "not_found_error"),
    }
}

fn start(f: Fake) -> (String, Log) {
    let server = tiny_http::Server::http("127.0.0.1:0").unwrap();
    let port = server.server_addr().to_ip().unwrap().port();
    let log: Log = Arc::new(Mutex::new(vec![]));
    let l2 = log.clone();
    thread::spawn(move || {
        for mut req in server.incoming_requests() {
            let mut s = String::new();
            req.as_reader().read_to_string(&mut s).unwrap();
            let path = req.url().split('?').next().unwrap().to_string();
            let v: Value = serde_json::from_str(&s).unwrap_or(Value::Null);
            l2.lock().unwrap().push((path.clone(), v.clone()));
            let (code, body) = reply(f, &path, &v);
            let h = "Content-Type: application/json".parse::<tiny_http::Header>().unwrap();
            req.respond(tiny_http::Response::from_string(body.to_string()).with_status_code(code).with_header(h)).unwrap();
        }
    });
    (format!("http://127.0.0.1:{port}/v1"), log)
}

fn run(args: &[&str]) -> String {
    let out = Command::new(env!("CARGO_BIN_EXE_fullthrottle")).args(args).output().unwrap();
    String::from_utf8_lossy(&out.stdout).to_string() + &String::from_utf8_lossy(&out.stderr)
}

fn doctor(f: Fake) -> (String, Log) {
    let (up, log) = start(f);
    (run(&["doctor", "--server", &up, "--python", "/nonexistent/python"]), log)
}

struct Proxy(Child, String, #[allow(dead_code)] BufReader<std::process::ChildStdout>);
impl Drop for Proxy {
    fn drop(&mut self) { let _ = self.0.kill(); }
}

fn start_proxy(upstream: &str) -> Proxy {
    let mut child = Command::new(env!("CARGO_BIN_EXE_fullthrottle"))
        .args(["proxy", "--upstream", upstream, "--port", "0"]) // default: escalate / extend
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
fn doctor_detects_llama_server_and_the_thinking_switch() {
    let (text, _) = doctor(LLAMA);
    assert!(text.contains("llamacpp at"), "{text}");
    assert!(text.contains("gives each request a 8192-token context") && !text.contains("-c 8192"), "{text}");
    assert!(text.contains("250 tokens without the switch, 4 with it"), "{text}");
    assert!(text.contains("chat_template_kwargs"), "{text}");
}

#[test]
fn doctor_does_not_take_an_mlx_like_server_for_llama_server() {
    let (text, log) = doctor(Fake { llama: false, ..LLAMA });
    assert!(text.contains("custom at") && !text.contains("llamacpp") && !text.contains("llama.cpp context"), "{text}");
    assert!(log.lock().unwrap().iter().all(|(p, _)| p != "/props"));
}

#[test]
fn doctor_warns_about_a_small_context() {
    let (text, _) = doctor(Fake { ctx: 4096, ..LLAMA });
    assert!(text.contains("4096-token context") && text.contains("fix: Restart llama-server with `-c 8192 -np 1`"), "{text}");
}

#[test]
fn doctor_reports_an_ignored_thinking_switch() {
    let (text, _) = doctor(Fake { switch_works: false, ..LLAMA });
    assert!(text.contains("still used 250 tokens") && text.contains("--reasoning off"), "{text}");
}

#[test]
fn doctor_says_when_the_model_is_still_loading() {
    let (text, _) = doctor(Fake { loading: true, ..LLAMA });
    assert!(text.contains("still loading its model"), "{text}");
}

#[test]
fn proxy_answers_fast_and_extends_a_cut_off_reply() {
    let (up, log) = start(LLAMA);
    let p = start_proxy(&up);

    let easy = ask(&p.1, "What is the capital of France?");
    assert_eq!(easy["choices"][0]["message"]["content"], "Paris");
    assert_eq!(easy["fullthrottle"]["stopped"], "direct");

    let hard = ask(&p.1, "Give a proof that ...");
    assert_eq!(hard["choices"][0]["message"]["content"], "Step one. The answer is 12.");
    assert_eq!(hard["fullthrottle"]["stopped"], "extended");

    let log = log.lock().unwrap();
    let sent: Vec<&Value> = log.iter().filter(|(p, _)| p == "/v1/completions").map(|(_, v)| v).collect();
    assert_eq!(sent.len(), 3);
    // thinking off in the raw prompt itself, with the model card's sampling fields
    assert!(sent[0]["prompt"].as_str().unwrap().ends_with("<think>\n\n</think>\n\n"));
    assert_eq!((&sent[0]["max_tokens"], &sent[0]["top_k"]), (&json!(1024), &json!(20)));
    assert!(sent[2]["prompt"].as_str().unwrap().ends_with("</think>\n\nStep one. "));
}

#[test]
fn proxy_keeps_a_reply_that_fills_the_context() {
    let (up, _) = start(Fake { ctx: 4096, ..LLAMA });
    let p = start_proxy(&up);
    let v = ask(&p.1, "Give a proof that ...");
    assert_eq!(v["choices"][0]["message"]["content"], "Step one. Step two.");
    assert_eq!(v["choices"][0]["finish_reason"], "length");
}

#[test]
fn ask_continues_a_cut_off_reply_and_keeps_one_that_fills_the_context() {
    let (up, _) = start(LLAMA);
    let out = run(&["ask", "Tell me a story", "--server", &up, "--raw", "--strategy", "extend"]);
    assert_eq!(out, "first half, second half.\n");
    let (up, _) = start(Fake { ctx: 4096, ..LLAMA });
    let out = run(&["ask", "Tell me a story", "--server", &up, "--raw", "--strategy", "extend"]);
    assert!(out.starts_with("first half,") && out.contains("cut off"), "{out}");
}

#[test]
fn ask_leaves_the_reasoning_out_of_the_answer() {
    let (up, _) = start(Fake { switch_works: false, ..LLAMA });
    let out = run(&["ask", "What is 17 * 23?", "--server", &up, "--raw", "--strategy", "extend"]);
    assert_eq!(out, "391\n");
}

#[test]
fn mcp_lists_and_asks_llama_server() {
    let (up, _) = start(LLAMA);
    let mut child = Command::new(env!("CARGO_BIN_EXE_fullthrottle")).arg("mcp")
        .env("FULLTHROTTLE_SERVER", &up)
        .stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::null()).spawn().unwrap();
    let mut stdin = child.stdin.take().unwrap();
    let mut out = BufReader::new(child.stdout.take().unwrap());
    let mut call = |tool: &str, args: Value| -> String {
        writeln!(stdin, "{}", json!({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                                     "params": {"name": tool, "arguments": args}})).unwrap();
        let mut line = String::new();
        out.read_line(&mut line).unwrap();
        let r: Value = serde_json::from_str(&line).unwrap();
        r["result"]["content"][0]["text"].as_str().unwrap().to_string()
    };
    let text = call("local_models", json!({}));
    assert!(text.contains(&format!("llamacpp at {up}: qwen3.5-4b")), "{text}");
    let text = call("ask_local", json!({"prompt": "What is the capital of France?"}));
    assert!(text.starts_with("Paris") && text.contains("route easy / direct"), "{text}");
    drop(stdin);
    let _ = child.wait();
}
