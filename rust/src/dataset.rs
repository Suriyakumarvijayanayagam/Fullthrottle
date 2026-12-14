//! MATH-500 integer-answer subset, shared cache with the Python harness.

use anyhow::{Context, Result};
use serde_json::Value;
use std::path::PathBuf;

pub const MATH500_URL: &str =
    "https://huggingface.co/datasets/HuggingFaceH4/MATH-500/resolve/main/test.jsonl";
pub const INT_SYSTEM: &str = "Solve the problem step by step. The answer is an integer. \
End your reply with a final line of the form 'Answer: <integer>'.";

#[derive(Debug, Clone)]
pub struct Item {
    pub question: String,
    pub answer: String,
    pub id: String,
    pub level: u64,
}

pub fn cache_dir() -> PathBuf {
    let home = std::env::var("HOME").unwrap_or_else(|_| ".".into());
    PathBuf::from(home).join(".cache").join("fullthrottle")
}

pub fn parse_math500(text: &str) -> Vec<Item> {
    text.lines().filter(|l| !l.trim().is_empty())
        .filter_map(|l| serde_json::from_str::<Value>(l).ok())
        .filter_map(|r| {
            let ans = r["answer"].as_str()?.trim().to_string();
            let int = ans.strip_prefix('-').unwrap_or(&ans);
            if int.is_empty() || !int.chars().all(|c| c.is_ascii_digit()) {
                return None;
            }
            Some(Item { question: r["problem"].as_str()?.to_string(), answer: ans,
                        id: r["unique_id"].as_str().unwrap_or("").to_string(),
                        level: r["level"].as_u64().unwrap_or(0) })
        })
        .collect()
}

pub fn load_math500_int() -> Result<Vec<Item>> {
    let dir = cache_dir();
    let path = dir.join("math500_test.jsonl");
    if !path.exists() {
        std::fs::create_dir_all(&dir)?;
        eprintln!("Downloading MATH-500 test set to {} ...", path.display());
        let body = ureq::get(MATH500_URL).call().context("download MATH-500")?.into_string()?;
        std::fs::write(&path, body)?;
    }
    Ok(parse_math500(&std::fs::read_to_string(&path)?))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keeps_only_integer_answers() {
        let t = r#"{"problem":"p1","answer":"12","unique_id":"a","level":5}
{"problem":"p2","answer":"\\frac{1}{2}","unique_id":"b","level":3}
{"problem":"p3","answer":" -3 ","unique_id":"c","level":4}"#;
        let items = parse_math500(t);
        assert_eq!(items.iter().map(|i| i.answer.as_str()).collect::<Vec<_>>(), ["12", "-3"]);
        assert_eq!(items[0].level, 5);
    }
}
