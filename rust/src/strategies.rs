//! How much test-time compute to spend per question. Same rules as the Python version.

use crate::answer::extract_answer;
use crate::client::Chat;
use crate::extend::{Mode, generate};
use anyhow::Result;
use serde_json::{Map, Value, json};

pub const SYSTEM: &str = "Solve the problem step by step. \
End your reply with a final line of the form 'Answer: <number>'.";

#[derive(Debug, Clone, Default)]
pub struct Sample {
    pub answer: Option<String>,
    pub tokens: u64,
    pub seconds: f64,
    pub finish_reason: String,
}

#[derive(Debug, Clone, Default)]
pub struct Outcome {
    pub answer: Option<String>,
    pub samples: Vec<Sample>,
    pub tokens: u64,
    pub seconds: f64,
}

#[derive(Debug, Clone)]
pub struct Params {
    pub system: String,
    pub max_tokens: u64,
    pub n: usize,
    pub chunk: u64,
    pub max_total: u64,
    pub fast: u64,
    pub mode: Mode,
}

impl Default for Params {
    fn default() -> Self {
        Params { system: SYSTEM.into(), max_tokens: 2048, n: 5, chunk: 2048, max_total: 8192,
                 fast: 1024, mode: Mode::User }
    }
}

fn messages(system: &str, question: &str) -> Vec<Value> {
    vec![json!({"role": "system", "content": system}), json!({"role": "user", "content": question})]
}

/// One reply: (text without thinking, tokens, seconds, finish reason).
/// `extend` = continue cut-off replies up to max_total.
fn reply(m: &dyn Chat, msgs: &[Value], s: &Map<String, Value>, p: &Params, extend: bool)
    -> Result<(String, u64, f64, String)> {
    Ok(if extend {
        let e = generate(m, msgs, s, p.chunk, p.max_total, p.mode, "")?;
        (e.text, e.completion_tokens, e.seconds, e.finish_reason)
    } else {
        let c = m.chat(msgs, p.max_tokens, s)?;
        (c.text, c.completion_tokens, c.seconds, c.finish_reason)
    })
}

/// The whole reply for `ask --raw`, and whether it was cut off. Sends the question alone: the
/// benchmark system prompt would make every reply end in "Answer: <number>".
pub fn raw(m: &dyn Chat, q: &str, s: &Map<String, Value>, p: &Params, extend: bool) -> Result<(String, bool)> {
    let (text, _, _, finish) = reply(m, &[json!({"role": "user", "content": q})], s, p, extend)?;
    Ok((text, finish == "length"))
}

fn sample(m: &dyn Chat, q: &str, s: &Map<String, Value>, p: &Params, extend: bool) -> Result<Sample> {
    let (text, tokens, seconds, finish) = reply(m, &messages(&p.system, q), s, p, extend)?;
    // a reply cut off at the limit has no final answer: don't let the last-number
    // fallback cast a random intermediate number as a vote
    let answer = if finish == "length" { None } else { extract_answer(&text) };
    Ok(Sample { answer, tokens, seconds, finish_reason: finish })
}

/// Votes in insertion order (like Python's Counter) with the fewest tokens per answer.
#[derive(Default)]
struct Votes(Vec<(String, usize, u64)>);

impl Votes {
    fn add(&mut self, a: &str, tokens: u64) {
        match self.0.iter_mut().find(|(x, _, _)| x == a) {
            Some(v) => { v.1 += 1; v.2 = v.2.min(tokens); }
            None => self.0.push((a.to_string(), 1, tokens)),
        }
    }
    /// (top count, lead over second, number of distinct answers)
    fn standing(&self) -> (usize, usize, usize) {
        let mut c: Vec<usize> = self.0.iter().map(|v| v.1).collect();
        c.sort_unstable_by(|a, b| b.cmp(a));
        let top = c.first().copied().unwrap_or(0);
        (top, top - c.get(1).copied().unwrap_or(0), c.len())
    }
    /// Most votes; a tie goes to the answer whose shortest sample used the fewest tokens.
    fn winner(&self) -> Option<String> {
        let best = self.0.iter().map(|v| v.1).max()?;
        self.0.iter().filter(|v| v.1 == best).min_by_key(|v| v.2).map(|v| v.0.clone())
    }
}

fn push(o: &mut Outcome, s: Sample, votes: &mut Votes) {
    if let Some(a) = &s.answer {
        votes.add(a, s.tokens);
    }
    o.tokens += s.tokens;
    o.seconds += s.seconds;
    o.samples.push(s);
}

pub fn baseline(m: &dyn Chat, q: &str, s: &Map<String, Value>, p: &Params) -> Result<Outcome> {
    let x = sample(m, q, s, p, false)?;
    Ok(Outcome { answer: x.answer.clone(), tokens: x.tokens, seconds: x.seconds, samples: vec![x] })
}

pub fn extend(m: &dyn Chat, q: &str, s: &Map<String, Value>, p: &Params) -> Result<Outcome> {
    let x = sample(m, q, s, p, true)?;
    Ok(Outcome { answer: x.answer.clone(), tokens: x.tokens, seconds: x.seconds, samples: vec![x] })
}

/// Adaptive self-consistency: stop once the leader can't be overturned within n;
/// a tie after n draws extra samples up to n+2.
pub fn self_consistency(m: &dyn Chat, q: &str, s: &Map<String, Value>, p: &Params) -> Result<Outcome> {
    let (mut o, mut v) = (Outcome::default(), Votes::default());
    loop {
        push(&mut o, sample(m, q, s, p, false)?, &mut v);
        let k = o.samples.len();
        let (top, lead, distinct) = v.standing();
        if k < p.n {
            if top > 0 && lead > p.n - k { break; }
        } else if k >= p.n + 2 || !(top > 0 && lead == 0 && distinct > 1) {
            break;
        }
    }
    o.answer = v.winner();
    Ok(o)
}

/// FullThrottle: extension on every sample; fast path for a short finished first answer;
/// otherwise stop when the leader has >= 2 votes and leads by >= 2, or can't be overturned.
pub fn fullthrottle(m: &dyn Chat, q: &str, s: &Map<String, Value>, p: &Params) -> Result<Outcome> {
    let (mut o, mut v) = (Outcome::default(), Votes::default());
    loop {
        let x = sample(m, q, s, p, true)?;
        let fast = o.samples.is_empty() && x.answer.is_some() && p.fast > 0 && x.tokens < p.fast;
        push(&mut o, x, &mut v);
        if fast { break; }
        let k = o.samples.len();
        let (top, lead, distinct) = v.standing();
        if k < p.n {
            if top > 0 && (lead > p.n - k || (top >= 2 && lead >= 2)) { break; }
        } else if k >= p.n + 2 || !(top > 0 && lead == 0 && distinct > 1) {
            break;
        }
    }
    o.answer = v.winner();
    Ok(o)
}

pub type Strategy = fn(&dyn Chat, &str, &Map<String, Value>, &Params) -> Result<Outcome>;

pub fn by_name(name: &str) -> Option<Strategy> {
    Some(match name {
        "baseline" => baseline,
        "sc" => self_consistency,
        "extend" => extend,
        "ft" => fullthrottle,
        _ => return None,
    })
}

#[cfg(test)]
pub mod tests {
    use super::*;
    use crate::client::Completion;
    use std::cell::RefCell;

    /// One recorded request: (messages, max_tokens, sampling).
    pub type Request = (Vec<Value>, u64, Map<String, Value>);

    /// Scripted fake model: replies (text, tokens, finish_reason) in order; records requests.
    pub struct Script {
        pub replies: RefCell<Vec<(String, u64, String)>>,
        pub requests: RefCell<Vec<Request>>,
    }

    impl Script {
        pub fn new(r: &[(&str, u64, &str)]) -> Self {
            Script { replies: RefCell::new(r.iter().map(|(a, b, c)| (a.to_string(), *b, c.to_string())).collect()),
                     requests: RefCell::new(vec![]) }
        }
    }

    impl Chat for Script {
        fn chat(&self, m: &[Value], max: u64, s: &Map<String, Value>) -> Result<Completion> {
            self.requests.borrow_mut().push((m.to_vec(), max, s.clone()));
            let mut r = self.replies.borrow_mut();
            let (text, toks, fin) = if r.is_empty() { ("Answer: 0".into(), 10, "stop".into()) } else { r.remove(0) };
            Ok(Completion { text: crate::client::strip_think(&text), raw: text, completion_tokens: toks,
                            seconds: 1.0, finish_reason: fin })
        }

        fn complete(&self, prompt: &str, max: u64, s: &Map<String, Value>) -> Result<Completion> {
            self.requests.borrow_mut().push((vec![json!({"prompt": prompt})], max, s.clone()));
            let mut r = self.replies.borrow_mut();
            let (text, toks, fin) = if r.is_empty() { ("".into(), 1, "stop".into()) } else { r.remove(0) };
            Ok(Completion { text: text.clone(), raw: text, completion_tokens: toks, seconds: 1.0,
                            finish_reason: fin })
        }
    }

    fn none() -> Map<String, Value> { Map::new() }

    #[test]
    fn sc_majority_and_early_stop() {
        let m = Script::new(&[("Answer: 5", 10, "stop"), ("Answer: 7", 10, "stop"),
                              ("Answer: 7", 10, "stop"), ("Answer: 7", 10, "stop"), ("Answer: 5", 10, "stop")]);
        assert_eq!(self_consistency(&m, "q", &none(), &Params::default()).unwrap().answer.as_deref(), Some("7"));
        let m = Script::new(&[("Answer: 4", 10, "stop"); 5]);
        let o = self_consistency(&m, "q", &none(), &Params::default()).unwrap();
        assert_eq!((o.answer.as_deref(), o.samples.len()), (Some("4"), 3));
    }

    #[test]
    fn sc_tie_break_extra_samples_then_fewest_tokens() {
        // 16,12,18,16,18 -> tie 16/18 -> draw 2 more: 99, 98 -> still tied -> fewest tokens
        let m = Script::new(&[("Answer: 16", 500, "stop"), ("Answer: 12", 10, "stop"), ("Answer: 18", 300, "stop"),
                              ("Answer: 16", 400, "stop"), ("Answer: 18", 600, "stop"),
                              ("Answer: 99", 10, "stop"), ("Answer: 98", 10, "stop")]);
        let o = self_consistency(&m, "q", &none(), &Params::default()).unwrap();
        assert_eq!((o.answer.as_deref(), o.samples.len()), (Some("18"), 7));
    }

    #[test]
    fn cut_off_reply_is_no_vote() {
        let m = Script::new(&[("... 6", 2048, "length")]);
        assert_eq!(baseline(&m, "q", &none(), &Params::default()).unwrap().answer, None);
    }

    #[test]
    fn extend_recovers_cut_off_answer() {
        let m = Script::new(&[("working... ", 2048, "length"), ("so Answer: 8", 300, "stop")]);
        let o = extend(&m, "q", &none(), &Params::default()).unwrap();
        assert_eq!((o.answer.as_deref(), o.tokens), (Some("8"), 2348));
        let req = &m.requests.borrow()[1].0;
        assert_eq!(req[req.len() - 2]["content"], "working... ");
        assert_eq!(req[req.len() - 1]["role"], "user");
    }

    #[test]
    fn raw_returns_the_whole_reply_without_the_number_prompt() {
        for text in ["A hash map stores key-value pairs with average O(1) lookups.\n\nIt hashes each key to a slot.",
                     "The capital of France is Paris."] {
            for ext in [false, true] {
                let m = Script::new(&[(&format!("<think>maybe 7?</think>{text}"), 40, "stop")]);
                assert_eq!(raw(&m, "q", &none(), &Params::default(), ext).unwrap(), (text.to_string(), false));
                assert_eq!(m.requests.borrow()[0].0, [json!({"role": "user", "content": "q"})]);
            }
        }
    }

    #[test]
    fn raw_extend_joins_chunks_and_baseline_reports_a_cut_off() {
        let m = Script::new(&[("first half, ", 2048, "length"), ("second half.", 20, "stop")]);
        assert_eq!(raw(&m, "q", &none(), &Params::default(), true).unwrap(), ("first half, second half.".into(), false));
        let m = Script::new(&[("first half, ", 2048, "length")]);
        assert_eq!(raw(&m, "q", &none(), &Params::default(), false).unwrap(), ("first half,".into(), true));
    }

    #[test]
    fn extend_respects_total_budget() {
        let m = Script::new(&[("a ", 100, "length"); 5]);
        let p = Params { chunk: 100, max_total: 250, ..Params::default() };
        let o = extend(&m, "q", &none(), &p).unwrap();
        assert_eq!(o.answer, None);
        assert_eq!(m.requests.borrow().last().unwrap().1, 50);
    }

    #[test]
    fn ft_rules() {
        let m = Script::new(&[("Answer: 5", 300, "stop")]);
        assert_eq!(fullthrottle(&m, "q", &none(), &Params::default()).unwrap().samples.len(), 1);
        let m = Script::new(&[("Answer: 5", 1500, "stop"), ("Answer: 5", 1400, "stop")]);
        assert_eq!(fullthrottle(&m, "q", &none(), &Params::default()).unwrap().samples.len(), 2);
        let m = Script::new(&[("Answer: 5", 1500, "stop"), ("Answer: 6", 1500, "stop"),
                              ("Answer: 6", 1500, "stop"), ("Answer: 6", 1500, "stop")]);
        let o = fullthrottle(&m, "q", &none(), &Params::default()).unwrap();
        assert_eq!((o.answer.as_deref(), o.samples.len()), (Some("6"), 4));
        let m = Script::new(&[("Answer: 5", 300, "stop"), ("Answer: 5", 300, "stop")]);
        let p = Params { fast: 0, ..Params::default() };
        assert_eq!(fullthrottle(&m, "q", &none(), &p).unwrap().samples.len(), 2);
    }

    #[test]
    fn prefill_mode_sets_fields() {
        let m = Script::new(&[("x ", 10, "length"), ("Answer: 1", 5, "stop")]);
        let p = Params { chunk: 10, max_total: 100, mode: Mode::Prefill, ..Params::default() };
        extend(&m, "q", &none(), &p).unwrap();
        let r = &m.requests.borrow()[1];
        assert_eq!(r.0.last().unwrap()["role"], "assistant");
        assert_eq!(r.2["continue_final_message"], json!(true));
    }
}
