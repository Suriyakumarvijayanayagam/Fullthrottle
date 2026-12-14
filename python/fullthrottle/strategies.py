"""Inference strategies: how much test-time compute to spend per question.

baseline  - one sample (what everyone normally does)
sc        - adaptive self-consistency: sample until the majority answer can no
            longer be overturned, up to n samples (Wang et al. 2022, arXiv 2203.11171;
            adaptive stopping saves time on slow hardware like an 8GB M1 Air)
"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field

from .client import Client
from .extend import generate

SYSTEM = (
    "Solve the problem step by step. "
    "End your reply with a final line of the form 'Answer: <number>'."
)

NUM = r"-?\d[\d,]*\.?\d*"


def extract_answer(text: str) -> str | None:
    """Pull the final numeric answer from model output."""
    # tolerate markdown/LaTeX wrappers: **Answer:** 12, Answer: $\boxed{12}$, Answer: \(12\)
    m = re.findall(rf"Answer:[\s*$]*(?:\\\(|\\\[|\\boxed\{{)?[\s*$]*({NUM})", text,
                   flags=re.IGNORECASE)
    if not m:
        m = re.findall(rf"\\boxed\{{\s*({NUM})", text)
    if not m:
        m = re.findall(NUM, text)
    if not m:
        return None
    return normalize(m[-1])


def normalize(s: str) -> str:
    s = s.replace(",", "").rstrip(".")
    try:
        f = float(s)
        return str(int(f)) if f == int(f) else str(f)
    except ValueError:
        return s


@dataclass
class Result:
    answer: str | None
    samples: list[str | None] = field(default_factory=list)
    raw: list[dict] = field(default_factory=list)  # per sample: text, finish_reason, tokens
    tokens: int = 0
    seconds: float = 0.0


def _ask(client: Client, question: str, sampling: dict, max_tokens: int, system: str):
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": question}]
    return client.chat(msgs, max_tokens=max_tokens, **sampling)


def _raw(c) -> dict:
    d = {"text": c.raw, "finish_reason": c.finish_reason, "tokens": c.completion_tokens}
    if getattr(c, "chunks", None):
        d["chunks"] = c.chunks
    return d


def _answer(c) -> str | None:
    # A reply cut off at max_tokens has no final answer; the last-number fallback
    # would pick a random intermediate number and cast it as a vote.
    return None if c.finish_reason == "length" else extract_answer(c.text)


def baseline(client: Client, question: str, sampling: dict, max_tokens: int = 2048,
             system: str = SYSTEM) -> Result:
    c = _ask(client, question, sampling, max_tokens, system)
    a = _answer(c)
    return Result(answer=a, samples=[a], raw=[_raw(c)], tokens=c.completion_tokens,
                  seconds=c.seconds)


def self_consistency(client: Client, question: str, sampling: dict,
                     n: int = 5, max_tokens: int = 2048, system: str = SYSTEM) -> Result:
    """Majority vote over up to n samples. A tie for first after n samples draws extra
    samples one at a time, up to n+2; a tie that remains goes to the answer with the
    shortest single sample (fewest completion tokens)."""
    res = Result(answer=None)
    votes: Counter = Counter()
    fewest: dict[str, int] = {}  # answer -> fewest completion tokens of any sample giving it
    while True:
        c = _ask(client, question, sampling, max_tokens, system)
        a = _answer(c)
        res.samples.append(a)
        res.raw.append(_raw(c))
        res.tokens += c.completion_tokens
        res.seconds += c.seconds
        if a is not None:
            votes[a] += 1
            fewest[a] = min(fewest.get(a, c.completion_tokens), c.completion_tokens)
        top = votes.most_common(2)
        lead = top[0][1] - (top[1][1] if len(top) > 1 else 0) if top else 0
        k = len(res.samples)
        if k < n:
            if top and lead > n - k:  # winner can no longer be overturned
                break
        elif k >= n + 2 or not (top and lead == 0 and len(top) > 1):
            break  # no tie for first, or tie-break budget spent
    if votes:
        best = max(votes.values())
        res.answer = min((x for x in votes if votes[x] == best), key=lambda x: fewest[x])
    return res


def _ask_ext(client, question, sampling, chunk, max_total, system, mode):
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": question}]
    return generate(client, msgs, sampling, chunk=chunk, max_total=max_total, mode=mode)


def extend(client: Client, question: str, sampling: dict, chunk: int = 2048,
           max_total: int = 8192, system: str = SYSTEM, mode: str = "user", **_) -> Result:
    """One sample, but a cut-off reply is continued in chunks up to max_total tokens."""
    c = _ask_ext(client, question, sampling, chunk, max_total, system, mode)
    a = _answer(c)
    return Result(answer=a, samples=[a], raw=[_raw(c)], tokens=c.completion_tokens,
                  seconds=c.seconds)


def fullthrottle(client: Client, question: str, sampling: dict, n: int = 5,
                 chunk: int = 2048, max_total: int = 8192, fast: int = 1024,
                 system: str = SYSTEM, mode: str = "user", **_) -> Result:
    """Spend compute where the difficulty is. Rules (fixed before any v0.2 results):
    1. Every sample uses budget extension (chunk, up to max_total tokens).
    2. Fast path: if the first sample finishes with an answer in under `fast` tokens,
       accept it (short, finished reasoning = easy question). fast=0 disables this.
    3. Otherwise keep sampling; stop as soon as the leader has >= 2 votes and leads by
       >= 2, or can no longer be overturned within n samples.
    4. After n samples, a tie for first draws extra samples up to n+2; a remaining tie
       goes to the answer with the shortest sample (same rule as `sc`)."""
    res = Result(answer=None)
    votes: Counter = Counter()
    fewest: dict[str, int] = {}
    while True:
        c = _ask_ext(client, question, sampling, chunk, max_total, system, mode)
        a = _answer(c)
        res.samples.append(a)
        res.raw.append(_raw(c))
        res.tokens += c.completion_tokens
        res.seconds += c.seconds
        if a is not None:
            votes[a] += 1
            fewest[a] = min(fewest.get(a, c.completion_tokens), c.completion_tokens)
        k = len(res.samples)
        if k == 1 and a is not None and fast and c.completion_tokens < fast:
            break  # fast path
        top = votes.most_common(2)
        lead = top[0][1] - (top[1][1] if len(top) > 1 else 0) if top else 0
        if k < n:
            if top and (lead > n - k or (top[0][1] >= 2 and lead >= 2)):
                break
        elif k >= n + 2 or not (top and lead == 0 and len(top) > 1):
            break
    if votes:
        best = max(votes.values())
        res.answer = min((x for x in votes if votes[x] == best), key=lambda x: fewest[x])
    return res


STRATEGIES = {"baseline": baseline, "sc": self_consistency,
              "extend": extend, "ft": fullthrottle}
