//! End-to-end: the real binary over real HTTP against a fake OpenAI-compatible server.

use std::process::Command;
use std::thread;

const HASH_MAP: &str = "A hash map stores key-value pairs with average O(1) lookups.\nA hash function picks each key's slot.";

/// Fake model with Qwen3.5's trap: it thinks unless enable_thinking=false is sent,
/// and its first long answer gets cut off at the token limit.
fn fake_server() -> String {
    let server = tiny_http::Server::http("127.0.0.1:0").unwrap();
    let port = server.server_addr().to_ip().unwrap().port();
    thread::spawn(move || {
        let mut calls = 0;
        for mut req in server.incoming_requests() {
            if req.url().starts_with("/api/") { // not Ollama: like mlx_lm.server, 404 on Ollama paths
                let _ = req.respond(tiny_http::Response::from_string("not found").with_status_code(404));
                continue;
            }
            let body = if req.url().ends_with("/models") {
                r#"{"data":[{"id":"fake-4b"}]}"#.to_string()
            } else {
                let mut s = String::new();
                req.as_reader().read_to_string(&mut s).unwrap();
                let v: serde_json::Value = serde_json::from_str(&s).unwrap();
                calls += 1;
                let off = v["chat_template_kwargs"]["enable_thinking"] == serde_json::json!(false);
                let q = v["messages"].as_array().unwrap().iter()
                    .map(|m| m["content"].as_str().unwrap_or("")).collect::<Vec<_>>().join(" ");
                let (text, toks, fin) = if q.contains("17 * 23") {
                    if off { ("391".to_string(), 3, "stop") }
                    else { (format!("<think>{}</think>391", "hmm ".repeat(300)), 1160, "stop") }
                } else if q.contains("hash map") {
                    (HASH_MAP.to_string(), 40, "stop")
                } else if q.contains("France") {
                    ("The capital of France is Paris.".to_string(), 8, "stop")
                } else if q.contains("Continue exactly") {
                    ("so the total is 12.\nAnswer: 12".to_string(), 300, "stop")
                } else {
                    ("Let me work through each case carefully...".to_string(), v["max_tokens"].as_u64().unwrap(), "length")
                };
                serde_json::json!({"choices":[{"message":{"content":text},"finish_reason":fin}],
                                   "usage":{"completion_tokens":toks}}).to_string()
            };
            let _ = calls;
            req.respond(tiny_http::Response::from_string(body)
                .with_header("Content-Type: application/json".parse::<tiny_http::Header>().unwrap())).unwrap();
        }
    });
    format!("http://127.0.0.1:{port}/v1")
}

fn run(args: &[&str]) -> (i32, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_fullthrottle")).args(args).output().unwrap();
    (out.status.code().unwrap_or(-1),
     String::from_utf8_lossy(&out.stdout).to_string() + &String::from_utf8_lossy(&out.stderr))
}

#[test]
fn doctor_finds_the_thinking_trap() {
    let base = fake_server();
    // independent of the machine's own Python
    let (code, out) = run(&["doctor", "--server", &base, "--python", "/nonexistent/python"]);
    assert!(out.contains("Server") && out.contains("fake-4b"), "{out}");
    assert!(out.contains("thinks by default: 1160 tokens without the switch, 3 with it"), "{out}");
    assert!(out.contains("387x fewer tokens") && out.contains("chat_template_kwargs"), "{out}");
    assert_eq!(code, 0, "warnings only, no failures expected: {out}");
}

#[test]
fn doctor_json_is_valid() {
    let base = fake_server();
    let (_, out) = run(&["doctor", "--server", &base, "--json"]);
    let v: serde_json::Value = serde_json::from_str(&out).expect(&out);
    assert!(v["checks"].as_array().unwrap().iter().any(|c| c["name"] == "Thinking switch"));
}

#[test]
fn doctor_without_server_fails() {
    let (code, out) = run(&["doctor", "--server", "http://127.0.0.1:9/v1"]);
    assert_eq!(code, 1);
    assert!(out.contains("no OpenAI-compatible server"), "{out}");
}

#[test]
fn ask_extend_recovers_a_cut_off_answer() {
    let base = fake_server();
    let (code, out) = run(&["ask", "A hard question", "--server", &base, "--strategy", "extend",
                            "--chunk", "2048", "--max-total", "8192"]);
    assert_eq!(code, 0, "{out}");
    assert!(out.contains("Answer: 12") && out.contains("2348 tokens"), "{out}");
}

#[test]
fn ask_baseline_reports_no_answer_when_cut_off() {
    let base = fake_server();
    let (_, out) = run(&["ask", "A hard question", "--server", &base, "--strategy", "baseline",
                         "--max-tokens", "4096"]);
    assert!(out.contains("Answer: none"), "{out}");
}

#[test]
fn ask_raw_prints_the_whole_written_reply() {
    let base = fake_server();
    for strategy in ["baseline", "extend"] {
        for (q, want) in [("Explain what a hash map is", HASH_MAP), ("Capital of France?", "The capital of France is Paris.")] {
            let (code, out) = run(&["ask", q, "--server", &base, "--raw", "--strategy", strategy]);
            assert_eq!((code, out), (0, format!("{want}\n")));
        }
    }
}

#[test]
fn ask_raw_refuses_voting_and_notes_a_cut_off() {
    let (code, out) = run(&["ask", "q", "--raw", "--strategy", "sc"]);
    assert_eq!(code, 1);
    assert!(out.contains("--raw works with --strategy baseline or extend"), "{out}");
    let (_, out) = run(&["ask", "A hard question", "--server", &fake_server(), "--raw", "--strategy", "baseline"]);
    assert!(out.contains("Let me work through") && out.contains("cut off"), "{out}");
}

#[test]
fn serve_prints_memory_safe_command() {
    let (code, out) = run(&["serve", "--model", "mlx-community/Qwen3.5-4B-4bit"]);
    assert_eq!(code, 0);
    assert!(out.contains("mlx_lm.server --model mlx-community/Qwen3.5-4B-4bit --port 8080"), "{out}");
}
