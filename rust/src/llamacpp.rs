//! llama.cpp's llama-server. Its OpenAI-compatible API does all that smart thinking needs (raw
//! prompts, `enable_thinking`, top_k / min_p), so requests go through the normal client. Its own
//! endpoints are used to recognise it, to see that it's still loading, and to read its context size.

use crate::ollama::root_of;
use serde_json::Value;
use std::time::Duration;

/// llama-server's default port has been 9931 since October 2026. Before that it was 8080, the same
/// as mlx_lm.server.
pub const BASE: &str = "http://127.0.0.1:9931/v1";
const OLD_BASE: &str = "http://127.0.0.1:8080/v1";

fn agent() -> ureq::Agent {
    ureq::AgentBuilder::new().timeout(Duration::from_secs(3)).build()
}

/// GET /props. In router mode the per-model settings need the model's name; a single-model
/// server ignores it.
pub fn props(base: &str, model: &str) -> Option<Value> {
    agent().get(&format!("{}/props", root_of(base))).query("model", model).call().ok()?.into_json().ok()
}

/// True if the server lists its models as "llamacpp" and answers /props, which mlx_lm.server doesn't
/// have. The model list goes first so other servers never see an unknown request; it isn't enough
/// alone, because a proxy in front of llama-server forwards it.
pub fn is_llamacpp(base: &str) -> bool {
    let models: Option<Value> = agent().get(&format!("{}/models", base.trim_end_matches('/'))).call().ok()
        .and_then(|r| r.into_json().ok());
    models.as_ref().and_then(|v| v["data"].as_array())
        .is_some_and(|m| m.iter().any(|x| x["owned_by"] == "llamacpp"))
        && props(base, "").is_some_and(|v| v["default_generation_settings"].is_object())
}

/// True while llama-server is still loading its model: it answers every request with this 503.
pub fn loading(base: &str) -> bool {
    match agent().get(&format!("{}/health", root_of(base))).call() {
        Err(ureq::Error::Status(503, r)) =>
            r.into_json::<Value>().is_ok_and(|v| v["error"]["message"] == "Loading model"),
        _ => false,
    }
}

/// Where `--server llamacpp` points: the current default port, or the old one if only that has a
/// llama-server.
pub fn default_base(found: &dyn Fn(&str) -> bool) -> &'static str {
    if !found(BASE) && found(OLD_BASE) { OLD_BASE } else { BASE }
}

/// True if llama-server refused a request because the prompt no longer fits its context.
pub fn context_full(e: &anyhow::Error) -> bool {
    e.to_string().contains("exceed_context_size_error")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_old_port_is_used_only_when_the_new_one_has_no_llama_server() {
        assert_eq!(default_base(&|_: &str| false), BASE);
        assert_eq!(default_base(&|_: &str| true), BASE);
        assert_eq!(default_base(&|u: &str| u == OLD_BASE), OLD_BASE);
    }
}
