//! Final-answer extraction, identical in behaviour to the Python `extract_answer`.

use regex::Regex;
use std::sync::OnceLock;

const NUM: &str = r"-?\d[\d,]*\.?\d*";

fn re(cell: &'static OnceLock<Regex>, pat: impl FnOnce() -> String) -> &'static Regex {
    cell.get_or_init(|| Regex::new(&pat()).unwrap())
}

pub fn extract_answer(text: &str) -> Option<String> {
    static A: OnceLock<Regex> = OnceLock::new();
    static B: OnceLock<Regex> = OnceLock::new();
    static C: OnceLock<Regex> = OnceLock::new();
    // tolerate markdown/LaTeX wrappers: **Answer:** 12, Answer: $\boxed{12}$, Answer: \(12\)
    let a = re(&A, || format!(r"(?i)Answer:[\s*$]*(?:\\\(|\\\[|\\boxed\{{)?[\s*$]*({NUM})"));
    let b = re(&B, || format!(r"\\boxed\{{\s*({NUM})"));
    let c = re(&C, || format!("({NUM})"));
    for r in [a, b, c] {
        if let Some(last) = r.captures_iter(text).last() {
            return Some(normalize(&last[1]));
        }
    }
    None
}

pub fn normalize(s: &str) -> String {
    let s = s.replace(',', "");
    let s = s.trim_end_matches('.');
    match s.parse::<f64>() {
        Ok(f) if f.is_finite() && f.fract() == 0.0 && f.abs() < 9.0e15 => format!("{}", f as i64),
        Ok(f) => format!("{f}"),
        Err(_) => s.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::client::strip_think;

    #[test]
    fn same_cases_as_python() {
        let cases: &[(&str, Option<&str>)] = &[
            ("so 3+4 = 7\nAnswer: 7", Some("7")),
            ("Answer: 1,250.", Some("1250")),
            ("Answer: $18.00", Some("18")),
            ("the result is \\boxed{42}", Some("42")),
            ("<think>maybe 5</think> it is 9", Some("9")),
            ("no numbers here", None),
            ("**Answer:** 12", Some("12")),
            ("Answer: $\\boxed{-3}$", Some("-3")),
            ("Answer: \\(42\\)", Some("42")),
            ("Answer: 2.5", Some("2.5")),
        ];
        for (text, want) in cases {
            assert_eq!(extract_answer(&strip_think(text)).as_deref(), *want, "{text}");
        }
    }
}
