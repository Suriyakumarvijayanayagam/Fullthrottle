//! Smart thinking: think only when a question needs it, and stop once the answer settles.
//!
//! 1. Router: the model itself judges the question EASY or HARD with a ~4-token no-think call.
//! 2. EASY: answer directly, thinking off. (Measured on Qwen3.5 4B: a one-number answer took
//!    312 tokens with thinking, 4 without.)
//! 3. HARD: think in chunks through raw text completions. After each chunk, a short probe
//!    closes the <think> block and asks for the answer so far. When `stable` probes in a row
//!    agree, thinking stops and the final answer is written. A model that finishes thinking
//!    on its own is never cut short; `max_think` caps the rest.

use crate::answer::extract_answer;
use crate::client::Chat;
use anyhow::Result;
use serde::Serialize;
use serde_json::{Map, Value, json};
use std::collections::{HashMap, VecDeque};
use std::time::Instant;

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Router {
    /// Answer fast with thinking off; escalate only if the reply gets cut off (default).
    /// Measured basis: on hard MATH, every failure at a fixed limit was a cut-off reply,
    /// while asking the 4B model to rate difficulty sent 39 of 40 questions to "easy".
    Escalate,
    /// The model rates each question EASY or HARD first.
    Model,
    Always,
    Never,
}

/// What to do when the fast, no-thinking answer gets cut off.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Escalation {
    /// Keep writing the same reply, up to max_total tokens (matched an 8k limit in our tests).
    Extend,
    /// Start over with thinking on (the chunked, early-stopping thinking path).
    Think,
}

#[derive(Debug, Clone)]
pub struct SmartConfig {
    pub router: Router,
    pub escalation: Escalation,
    /// Token budget for the fast, no-thinking first attempt (escalate router)
    pub fast_budget: u64,
    /// Total budget for an extended reply (escalate router, extend mode)
    pub max_total: u64,
    pub chunk: u64,
    pub max_think: u64,
    pub max_answer: u64,
    pub probe_tokens: u64,
    /// Probes in a row that must agree before thinking stops; 0 = off (default). Measured on
    /// Qwen3.5 4B: in 30 of 30 "stable" stops the agreeing probes were not the right answer.
    pub stable: usize,
}

impl Default for SmartConfig {
    fn default() -> Self {
        SmartConfig { router: Router::Escalate, escalation: Escalation::Extend, fast_budget: 1024,
                      max_total: 8192, chunk: 512, max_think: 4096, max_answer: 2048,
                      probe_tokens: 32, stable: 0 }
    }
}

#[derive(Debug, Clone, Serialize, Default)]
pub struct SmartResult {
    pub content: String,
    pub reasoning: String,
    /// "easy" or "hard"
    pub route: String,
    /// "direct", "extended" (cut-off reply continued to its end), "natural" (model closed its own
    /// think block), "stable" (probes agreed), "budget" (a token cap was reached)
    pub stopped: String,
    pub think_tokens: u64,
    pub answer_tokens: u64,
    pub overhead_tokens: u64,
    pub probes: Vec<String>,
    pub seconds: f64,
    /// The returned answer itself ran out of tokens (reported to clients as finish_reason "length")
    pub cut_off: bool,
}

impl SmartResult {
    pub fn total_tokens(&self) -> u64 { self.think_tokens + self.answer_tokens + self.overhead_tokens }
}

pub const ROUTER_PROMPT: &str = "You decide whether a request needs careful step-by-step \
reasoning before answering. Reply with exactly one word. EASY: it can be answered correctly \
right away (facts, definitions, simple arithmetic, greetings, short rewrites or summaries). \
HARD: it needs multi-step reasoning, calculation, planning, proofs, or non-trivial code.";

pub const CLOSE: &str = "\n</think>\n\n";
const PROBE: &str = "\n\nI have to give the solution based on my thinking so far.\n</think>\n\n**Final answer:**";
const END: &str = "<|im_end|>";

fn chatml_prefix(messages: &[Value]) -> String {
    let mut s = String::new();
    for m in messages {
        let role = m["role"].as_str().unwrap_or("user");
        let content = content_text(&m["content"]);
        s += &format!("<|im_start|>{role}\n{content}<|im_end|>\n");
    }
    s + "<|im_start|>assistant\n"
}

/// Qwen-family ChatML prompt that opens a thinking block.
pub fn chatml(messages: &[Value]) -> String {
    chatml_prefix(messages) + "<think>\n"
}

/// Qwen-family ChatML prompt with thinking switched off (an empty think block, as Qwen's own
/// template writes it for enable_thinking=false).
pub fn chatml_nothink(messages: &[Value]) -> String {
    chatml_prefix(messages) + "<think>\n\n</think>\n\n"
}

/// OpenAI content may be a string or a list of parts; keep the text parts.
pub fn content_text(c: &Value) -> String {
    match c {
        Value::String(s) => s.clone(),
        Value::Array(parts) => parts.iter().filter_map(|p| p["text"].as_str()).collect::<Vec<_>>().join("\n"),
        _ => String::new(),
    }
}

fn clean(s: &str) -> String {
    s.split(END).next().unwrap_or("").trim().to_string()
}

/// What a probe "answered": the number if there is one, else the first line, normalised.
pub fn probe_key(text: &str) -> String {
    let first = clean(text).lines().find(|l| !l.trim().is_empty()).unwrap_or("").to_string();
    if let Some(n) = extract_answer(&first) {
        return n;
    }
    first.to_lowercase().split_whitespace().collect::<Vec<_>>().join(" ")
        .trim_matches(|c: char| !c.is_alphanumeric()).chars().take(80).collect()
}

fn with(s: &Map<String, Value>, extra: Value) -> Map<String, Value> {
    let mut m = s.clone();
    if let Value::Object(e) = extra {
        m.extend(e);
    }
    m
}

pub fn route_is_hard(model: &dyn Chat, messages: &[Value], cfg: &SmartConfig) -> Result<(bool, u64)> {
    match cfg.router {
        Router::Always => return Ok((true, 0)),
        Router::Never => return Ok((false, 0)),
        Router::Model => {}
        Router::Escalate => unreachable!("escalate routing is handled in answer()"),
    }
    let question: String = messages.iter().rev()
        .find(|m| m["role"] == "user").map(|m| content_text(&m["content"])).unwrap_or_default()
        .chars().take(2000).collect();
    let msgs = [json!({"role": "system", "content": ROUTER_PROMPT}), json!({"role": "user", "content": question})];
    let s = with(&Map::new(), json!({"temperature": 0.0, "chat_template_kwargs": {"enable_thinking": false}}));
    let c = model.chat(&msgs, 4, &s)?;
    // unclear verdicts count as HARD: wrongly skipping thought costs accuracy, the reverse only time
    Ok((!c.text.to_uppercase().contains("EASY"), c.completion_tokens))
}

pub fn answer(model: &dyn Chat, messages: &[Value], sampling: &Map<String, Value>,
              think_sampling: &Map<String, Value>, cfg: &SmartConfig) -> Result<SmartResult> {
    let t0 = Instant::now();
    if cfg.router == Router::Escalate {
        let base = chatml_nothink(messages);
        let c = model.complete(&base, cfg.fast_budget, sampling)?;
        if c.finish_reason != "length" {
            return Ok(SmartResult { route: "easy".into(), stopped: "direct".into(), content: clean(&c.raw),
                                    answer_tokens: c.completion_tokens, seconds: t0.elapsed().as_secs_f64(),
                                    ..Default::default() });
        }
        // cut off: this question needs more room
        if cfg.escalation == Escalation::Extend {
            let (mut text, mut tokens, mut finish) = (c.raw, c.completion_tokens, c.finish_reason);
            while finish == "length" && tokens < cfg.max_total {
                let more = match model.complete(&format!("{base}{text}"), cfg.max_total - tokens, sampling) {
                    // the reply has filled llama-server's context: return it as cut off, don't lose it
                    Err(e) if crate::llamacpp::context_full(&e) => break,
                    r => r?,
                };
                text += &more.raw;
                tokens += more.completion_tokens;
                finish = more.finish_reason;
            }
            return Ok(SmartResult { route: "hard".into(), cut_off: finish == "length",
                                    stopped: if finish == "length" { "budget" } else { "extended" }.into(),
                                    content: clean(&text), answer_tokens: tokens,
                                    seconds: t0.elapsed().as_secs_f64(), ..Default::default() });
        }
        let mut r = think_path(model, messages, sampling, think_sampling, cfg, t0)?;
        r.overhead_tokens += c.completion_tokens; // the abandoned fast attempt
        return Ok(r);
    }
    let (hard, router_tokens) = route_is_hard(model, messages, cfg)?;
    let mut r = SmartResult { overhead_tokens: router_tokens, ..Default::default() };

    if !hard {
        let s = with(sampling, json!({"chat_template_kwargs": {"enable_thinking": false}}));
        let c = model.chat(messages, cfg.max_answer, &s)?;
        r.route = "easy".into();
        r.stopped = "direct".into();
        r.content = c.text;
        r.cut_off = c.finish_reason == "length";
        r.answer_tokens = c.completion_tokens;
        r.seconds = t0.elapsed().as_secs_f64();
        return Ok(r);
    }

    let mut t = think_path(model, messages, sampling, think_sampling, cfg, t0)?;
    t.overhead_tokens += r.overhead_tokens;
    Ok(t)
}

/// Think in chunks; probe the answer after each chunk; stop when `stable` probes agree.
fn think_path(model: &dyn Chat, messages: &[Value], sampling: &Map<String, Value>,
              think_sampling: &Map<String, Value>, cfg: &SmartConfig, t0: Instant) -> Result<SmartResult> {
    let mut r = SmartResult { route: "hard".into(), ..Default::default() };
    let base = chatml(messages);
    let mut thinking = String::new();
    let greedy = with(&Map::new(), json!({"temperature": 0.0}));
    loop {
        let budget = cfg.chunk.min(cfg.max_think.saturating_sub(r.think_tokens));
        if budget == 0 {
            r.stopped = "budget".into();
            break;
        }
        let c = model.complete(&format!("{base}{thinking}"), budget, think_sampling)?;
        r.think_tokens += c.completion_tokens;
        if let Some(i) = c.raw.find("</think>") {
            // the model finished thinking by itself: keep its own answer
            thinking += &c.raw[..i];
            let mut ans = c.raw[i + "</think>".len()..].to_string();
            r.cut_off = c.finish_reason == "length" && !ans.contains(END);
            if r.cut_off {
                let budget = cfg.max_answer.max(cfg.max_total.saturating_sub(r.think_tokens));
                let more = model.complete(&format!("{base}{thinking}</think>{ans}"), budget, sampling)?;
                r.answer_tokens += more.completion_tokens;
                r.cut_off = more.finish_reason == "length";
                ans += &more.raw;
            }
            r.stopped = "natural".into();
            r.reasoning = thinking.trim().to_string();
            r.content = clean(&ans);
            r.seconds = t0.elapsed().as_secs_f64();
            return Ok(r);
        }
        thinking += &c.raw;
        if c.finish_reason != "length" {
            // ended without closing the think block: treat what it wrote as the answer
            r.stopped = "natural".into();
            r.content = clean(&thinking);
            r.seconds = t0.elapsed().as_secs_f64();
            return Ok(r);
        }
        if cfg.stable == 0 {
            continue; // probe stop off: think until the model closes its think block or max_think
        }
        let p = model.complete(&format!("{base}{thinking}{PROBE}"), cfg.probe_tokens, &greedy)?;
        r.overhead_tokens += p.completion_tokens;
        r.probes.push(probe_key(&p.raw));
        let n = r.probes.len();
        if n >= cfg.stable && !r.probes[n - 1].is_empty()
            && r.probes[n - cfg.stable..].iter().all(|k| k == &r.probes[n - 1]) {
            r.stopped = "stable".into();
            break;
        }
    }
    // the answer may use what's left of the total budget: after an early stop the model often
    // keeps reasoning in its answer, and a 2,048-token answer cap cut those replies off
    let budget = cfg.max_answer.max(cfg.max_total.saturating_sub(r.think_tokens));
    let c = model.complete(&format!("{base}{thinking}{CLOSE}"), budget, sampling)?;
    r.answer_tokens += c.completion_tokens;
    r.cut_off = c.finish_reason == "length";
    r.reasoning = thinking.trim().to_string();
    r.content = clean(&c.raw);
    r.seconds = t0.elapsed().as_secs_f64();
    Ok(r)
}

/// Exact-match answer cache (opt-in): the same request returns the stored answer instantly.
pub struct Cache {
    map: HashMap<String, SmartResult>,
    order: VecDeque<String>,
    cap: usize,
}

impl Cache {
    pub fn new(cap: usize) -> Self { Cache { map: HashMap::new(), order: VecDeque::new(), cap } }

    pub fn key(model: &str, messages: &[Value], sampling: &Map<String, Value>) -> String {
        format!("{model}\u{1}{}\u{1}{}", serde_json::to_string(messages).unwrap_or_default(),
                serde_json::to_string(sampling).unwrap_or_default())
    }

    pub fn get(&self, k: &str) -> Option<SmartResult> { self.map.get(k).cloned() }

    pub fn put(&mut self, k: String, v: SmartResult) {
        if self.map.insert(k.clone(), v).is_none() {
            self.order.push_back(k);
            if self.order.len() > self.cap && let Some(old) = self.order.pop_front() {
                self.map.remove(&old);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::strategies::tests::Script;

    fn msgs(q: &str) -> Vec<Value> { vec![json!({"role": "user", "content": q})] }
    fn model_router() -> SmartConfig { SmartConfig { router: Router::Model, ..SmartConfig::default() } }

    #[test]
    fn escalate_answers_fast_when_it_fits() {
        let m = Script::new(&[("Paris<|im_end|>", 3, "stop")]);
        let r = answer(&m, &msgs("Capital of France?"), &none(), &none(), &SmartConfig::default()).unwrap();
        assert_eq!((r.route.as_str(), r.stopped.as_str(), r.content.as_str()), ("easy", "direct", "Paris"));
        let reqs = m.requests.borrow();
        assert_eq!(reqs.len(), 1);
        assert!(reqs[0].0[0]["prompt"].as_str().unwrap().ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\n"));
        assert_eq!(reqs[0].1, 1024);
    }

    #[test]
    fn escalate_extends_a_cut_off_reply_in_place() {
        let m = Script::new(&[("Step 1... ", 1024, "length"), ("Step 2... ", 3000, "length"),
                              ("so Answer: 12<|im_end|>", 200, "stop")]);
        let r = answer(&m, &msgs("hard"), &none(), &none(), &SmartConfig::default()).unwrap();
        assert_eq!((r.route.as_str(), r.stopped.as_str()), ("hard", "extended"));
        assert_eq!(r.content, "Step 1... Step 2... so Answer: 12");
        assert_eq!(r.answer_tokens, 4224);
        let reqs = m.requests.borrow();
        assert!(reqs[1].0[0]["prompt"].as_str().unwrap().ends_with("</think>\n\nStep 1... "));
        assert_eq!(reqs[1].1, 8192 - 1024);
    }

    #[test]
    fn escalate_extend_stops_at_max_total() {
        let cfg = SmartConfig { max_total: 2048, ..SmartConfig::default() };
        let m = Script::new(&[("a ", 1024, "length"), ("b ", 1024, "length")]);
        let r = answer(&m, &msgs("hard"), &none(), &none(), &cfg).unwrap();
        assert_eq!((r.stopped.as_str(), r.answer_tokens), ("budget", 2048));
        assert!(r.cut_off);
        assert_eq!(m.requests.borrow().len(), 2);
    }

    #[test]
    fn escalate_think_mode_switches_to_thinking() {
        let cfg = SmartConfig { escalation: Escalation::Think, ..SmartConfig::default() };
        let m = Script::new(&[("Step 1... ", 1024, "length"),
                              ("reasoning</think>\n\nAnswer: 7<|im_end|>", 300, "stop")]);
        let r = answer(&m, &msgs("hard"), &none(), &none(), &cfg).unwrap();
        assert_eq!((r.route.as_str(), r.stopped.as_str(), r.content.as_str()), ("hard", "natural", "Answer: 7"));
        assert_eq!(r.overhead_tokens, 1024); // the abandoned fast attempt
        assert!(m.requests.borrow()[1].0[0]["prompt"].as_str().unwrap().ends_with("assistant\n<think>\n"));
    }
    fn none() -> Map<String, Value> { Map::new() }

    #[test]
    fn easy_question_skips_thinking() {
        let m = Script::new(&[("EASY", 2, "stop"), ("Paris", 3, "stop")]);
        let r = answer(&m, &msgs("Capital of France?"), &none(), &none(), &model_router()).unwrap();
        assert_eq!((r.route.as_str(), r.content.as_str(), r.think_tokens), ("easy", "Paris", 0));
        let reqs = m.requests.borrow();
        assert_eq!(reqs[1].2["chat_template_kwargs"]["enable_thinking"], json!(false));
    }

    #[test]
    fn hard_question_that_finishes_naturally_is_not_cut() {
        let m = Script::new(&[("HARD", 2, "stop"),
                              ("Let me compute 17*23 = 391.</think>\n\nThe answer is 391.<|im_end|>", 40, "stop")]);
        let r = answer(&m, &msgs("17*23?"), &none(), &none(), &model_router()).unwrap();
        assert_eq!((r.route.as_str(), r.stopped.as_str()), ("hard", "natural"));
        assert_eq!(r.content, "The answer is 391.");
        assert!(r.reasoning.contains("17*23"));
        let reqs = m.requests.borrow();
        assert!(reqs[1].0[0]["prompt"].as_str().unwrap().ends_with("<|im_start|>assistant\n<think>\n"));
    }

    #[test]
    fn stops_when_two_probes_agree() {
        let m = Script::new(&[
            ("HARD", 2, "stop"),
            ("step one... ", 512, "length"), ("42", 5, "length"),      // chunk 1, probe 1
            ("checking again... ", 512, "length"), ("42.", 5, "length"), // chunk 2, probe 2 agrees
            ("The answer is 42.<|im_end|>", 10, "stop"),                 // final answer
        ]);
        let cfg = SmartConfig { stable: 2, ..model_router() };
        let r = answer(&m, &msgs("hard"), &none(), &none(), &cfg).unwrap();
        assert_eq!(r.stopped, "stable");
        assert_eq!(r.probes, vec!["42", "42"]);
        assert_eq!(r.think_tokens, 1024);
        assert_eq!(r.content, "The answer is 42.");
        let last = m.requests.borrow().last().unwrap().0[0]["prompt"].as_str().unwrap().to_string();
        assert!(last.ends_with("checking again... \n</think>\n\n"));
    }

    #[test]
    fn changing_probes_keep_thinking_until_budget() {
        let cfg = SmartConfig { max_think: 1024, stable: 2, ..model_router() };
        let m = Script::new(&[
            ("HARD", 2, "stop"),
            ("a ", 512, "length"), ("7", 5, "length"),
            ("b ", 512, "length"), ("9", 5, "length"),
            ("final 9<|im_end|>", 5, "stop"),
        ]);
        let r = answer(&m, &msgs("hard"), &none(), &none(), &cfg).unwrap();
        assert_eq!((r.stopped.as_str(), r.think_tokens), ("budget", 1024));
        assert_eq!(r.content, "final 9");
    }

    #[test]
    fn unclear_router_verdict_counts_as_hard() {
        let m = Script::new(&[("Hmm", 2, "stop"), ("ok</think>done", 5, "stop")]);
        let r = answer(&m, &msgs("?"), &none(), &none(), &model_router()).unwrap();
        assert_eq!(r.route, "hard");
    }

    #[test]
    fn probe_stop_is_off_by_default() {
        // thinks through both chunks without probing, then answers with the rest of the budget
        let cfg = SmartConfig { max_think: 1024, ..model_router() };
        let m = Script::new(&[("HARD", 2, "stop"), ("a ", 512, "length"), ("b ", 512, "length"),
                              ("Answer: 9<|im_end|>", 20, "stop")]);
        let r = answer(&m, &msgs("hard"), &none(), &none(), &cfg).unwrap();
        assert_eq!((r.stopped.as_str(), r.probes.len(), r.cut_off), ("budget", 0, false));
        assert_eq!(m.requests.borrow().last().unwrap().1, 8192 - 1024);
    }

    #[test]
    fn cut_off_final_answer_is_reported() {
        let cfg = SmartConfig { max_think: 512, ..model_router() };
        let m = Script::new(&[("HARD", 2, "stop"), ("a ", 512, "length"), ("still going", 7680, "length")]);
        let r = answer(&m, &msgs("hard"), &none(), &none(), &cfg).unwrap();
        assert!(r.cut_off);
    }

    #[test]
    fn probe_keys() {
        assert_eq!(probe_key(" $x = -12$, since..."), "-12");
        assert_eq!(probe_key("\n The Blue Whale.<|im_end|>"), "the blue whale");
    }

    #[test]
    fn cache_evicts_oldest() {
        let mut c = Cache::new(2);
        for k in ["a", "b", "c"] {
            c.put(k.into(), SmartResult { content: k.into(), ..Default::default() });
        }
        assert!(c.get("a").is_none() && c.get("c").is_some());
    }

    #[test]
    fn chatml_handles_part_lists() {
        let m = vec![json!({"role": "user", "content": [{"type": "text", "text": "hi"}]})];
        assert_eq!(chatml(&m), "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n");
    }
}
