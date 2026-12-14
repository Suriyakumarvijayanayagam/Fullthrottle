//! Official sampling presets from model cards. Verify against the current card before
//! publishing results.

use serde_json::{Map, Value, json};

pub const NAMES: [&str; 4] = ["qwen-think", "qwen-nothink", "gemma", "greedy"];

pub fn get(name: &str) -> Option<Map<String, Value>> {
    let v = match name {
        "qwen-think" => json!({"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0,
                               "presence_penalty": 1.5}),
        // Qwen3.5's template thinks unless told not to (measured: 1,160 vs 142 tokens)
        "qwen-nothink" => json!({"temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0,
                                 "presence_penalty": 1.5,
                                 "chat_template_kwargs": {"enable_thinking": false}}),
        "gemma" => json!({"temperature": 1.0, "top_p": 0.95, "top_k": 64}),
        "greedy" => json!({"temperature": 0.0}),
        _ => return None,
    };
    v.as_object().cloned()
}
