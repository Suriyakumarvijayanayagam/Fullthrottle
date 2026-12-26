//! Budget extension: continue a cut-off reply in chunks instead of throwing it away.

use crate::client::{Chat, Completion, strip_think};
use anyhow::Result;
use serde_json::{Map, Value, json};

pub const CONTINUE_MSG: &str = "Continue exactly where you stopped. Do not repeat earlier text.";

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Mode { User, Prefill }

#[derive(Debug, Clone, Default)]
pub struct Extended {
    pub text: String,
    pub raw: String,
    pub completion_tokens: u64,
    pub seconds: f64,
    pub finish_reason: String,
    pub chunks: Vec<(u64, String)>,
}

/// Join two chunks, trimming an overlap (>20 chars, within the last 200) if the model
/// repeated the tail of the previous chunk.
pub fn join(prev: &str, next: &str) -> String {
    if prev.is_empty() {
        return next.to_string();
    }
    let p: Vec<char> = prev.chars().collect();
    let n: Vec<char> = next.chars().collect();
    let tail = &p[p.len().saturating_sub(200)..];
    let mut k = tail.len().min(n.len());
    while k > 20 {
        if tail.ends_with(&n[..k]) {
            return format!("{prev}{}", n[k..].iter().collect::<String>());
        }
        k -= 1;
    }
    format!("{prev}{next}")
}

pub fn generate(model: &dyn Chat, messages: &[Value], sampling: &Map<String, Value>,
                chunk: u64, max_total: u64, mode: Mode, start: &str) -> Result<Extended> {
    let mut raw = start.to_string();
    let (mut tokens, mut seconds) = (0u64, 0.0f64);
    let mut chunks = Vec::new();
    let mut finish = String::new();
    loop {
        let budget = chunk.min(max_total.saturating_sub(tokens));
        if budget == 0 {
            break;
        }
        let mut s = sampling.clone();
        let mut msgs = messages.to_vec();
        if !raw.is_empty() {
            msgs.push(json!({"role": "assistant", "content": raw}));
            match mode {
                Mode::Prefill => {
                    s.insert("continue_final_message".into(), json!(true));
                    s.insert("add_generation_prompt".into(), json!(false));
                }
                Mode::User => msgs.push(json!({"role": "user", "content": CONTINUE_MSG})),
            }
        }
        let c: Completion = match model.chat(&msgs, budget, &s) {
            // the reply has filled llama-server's context: return it as cut off, don't lose it
            Err(e) if !raw.is_empty() && crate::llamacpp::context_full(&e) => break,
            r => r?,
        };
        raw = join(&raw, &c.raw);
        tokens += c.completion_tokens;
        seconds += c.seconds;
        finish = c.finish_reason.clone();
        chunks.push((c.completion_tokens, finish.clone()));
        if finish != "length" {
            break;
        }
    }
    Ok(Extended { text: strip_think(&raw), raw, completion_tokens: tokens, seconds,
                  finish_reason: finish, chunks })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn join_trims_repeated_tail() {
        let a = "step one is done and now we compute the sum of all terms";
        let b = "compute the sum of all terms which gives 10";
        assert_eq!(join(a, b), format!("{a} which gives 10"));
        assert_eq!(join("abc", "def"), "abcdef");
    }
}
