//! End-to-end: MCP client ──stdio JSON-RPC──► `fullthrottle mcp` (real binary) ──HTTP──► fake model server.

use serde_json::{Value, json};
use std::io::{BufRead, BufReader, Write};
use std::process::{Command, Stdio};
use std::thread;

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
            } else if url.ends_with("/chat/completions") {
                json!({"choices": [{"message": {"content": "391"}, "finish_reason": "stop"}], "usage": {"completion_tokens": 2}})
            } else {
                json!({"choices": [{"text": "The answer is 42.<|im_end|>", "finish_reason": "stop"}], "usage": {"completion_tokens": 8}})
            };
            let h = "Content-Type: application/json".parse::<tiny_http::Header>().unwrap();
            req.respond(tiny_http::Response::from_string(body.to_string()).with_header(h)).unwrap();
        }
    });
    format!("http://127.0.0.1:{port}/v1")
}

#[test]
fn mcp_session_over_stdio() {
    let upstream = fake_upstream();
    let mut child = Command::new(env!("CARGO_BIN_EXE_fullthrottle")).arg("mcp")
        .env("FULLTHROTTLE_SERVER", &upstream)
        .stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::null()).spawn().unwrap();
    let mut stdin = child.stdin.take().unwrap();
    let mut out = BufReader::new(child.stdout.take().unwrap());
    let mut call = |msg: Value| -> Option<Value> {
        writeln!(stdin, "{msg}").unwrap();
        if msg.get("id").is_none() { return None; }
        let mut line = String::new();
        out.read_line(&mut line).unwrap();
        Some(serde_json::from_str(&line).unwrap())
    };

    let r = call(json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{
        "protocolVersion":"2025-06-18","capabilities":{},"clientInfo":{"name":"test","version":"0"}}})).unwrap();
    assert_eq!(r["result"]["protocolVersion"], "2025-06-18");
    assert!(r["result"]["capabilities"]["tools"].is_object());
    call(json!({"jsonrpc":"2.0","method":"notifications/initialized"}));

    let r = call(json!({"jsonrpc":"2.0","id":2,"method":"tools/list"})).unwrap();
    assert_eq!(r["result"]["tools"].as_array().unwrap().len(), 3);

    let r = call(json!({"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"local_models","arguments":{}}})).unwrap();
    let text = r["result"]["content"][0]["text"].as_str().unwrap();
    assert!(text.contains("Qwen3.5-4B-4bit") && text.contains(&upstream), "{text}");
    assert!(text.contains(&format!("Only {upstream} was checked")) && text.contains("were not checked"), "{text}");

    let r = call(json!({"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"ask_local",
        "arguments":{"prompt":"What is 6 * 7?"}}})).unwrap();
    assert_eq!(r["result"]["isError"], false);
    let text = r["result"]["content"][0]["text"].as_str().unwrap();
    assert!(text.starts_with("The answer is 42."), "{text}");
    assert!(text.contains("route easy / direct"), "{text}");

    let r = call(json!({"jsonrpc":"2.0","id":5,"method":"ping"})).unwrap();
    assert_eq!(r["result"], json!({}));
    drop(stdin);
    let _ = child.wait();
}

#[test]
fn mcp_refuses_a_remote_server_from_the_environment() {
    let mut child = Command::new(env!("CARGO_BIN_EXE_fullthrottle")).arg("mcp")
        .env("FULLTHROTTLE_SERVER", "http://192.0.2.1:8080/v1")
        .stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::null()).spawn().unwrap();
    let mut stdin = child.stdin.take().unwrap();
    writeln!(stdin, "{}", json!({"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"ask_local","arguments":{"prompt":"hi"}}})).unwrap();
    let mut line = String::new();
    BufReader::new(child.stdout.take().unwrap()).read_line(&mut line).unwrap();
    let r: Value = serde_json::from_str(&line).unwrap();
    assert_eq!(r["result"]["isError"], true);
    assert!(r["result"]["content"][0]["text"].as_str().unwrap().starts_with("Refused server"));
    drop(stdin);
    let _ = child.wait();
}

#[test]
fn mcp_reports_a_missing_server_as_a_tool_error() {
    let port = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
    let mut child = Command::new(env!("CARGO_BIN_EXE_fullthrottle")).arg("mcp")
        .env("FULLTHROTTLE_SERVER", format!("http://127.0.0.1:{port}/v1"))
        .stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::null()).spawn().unwrap();
    let mut stdin = child.stdin.take().unwrap();
    writeln!(stdin, "{}", json!({"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"ask_local","arguments":{"prompt":"hi"}}})).unwrap();
    let mut line = String::new();
    BufReader::new(child.stdout.take().unwrap()).read_line(&mut line).unwrap();
    let r: Value = serde_json::from_str(&line).unwrap();
    assert_eq!(r["result"]["isError"], true);
    assert!(r["result"]["content"][0]["text"].as_str().unwrap().contains("No local model server found"));
    drop(stdin);
    let _ = child.wait();
}
