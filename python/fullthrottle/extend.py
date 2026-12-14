"""Budget extension: continue a cut-off reply instead of throwing it away.

A reply that hits max_tokens is usually still making real progress (we checked the
truncated MATH-500 replies; 4 of 5 were). Restarting wastes every token already spent.
Instead we generate in chunks: if a chunk ends with finish_reason == "length", we send
the partial reply back and ask the model to continue, until it finishes or a total
budget is spent.

Two ways to ask for a continuation (servers differ):
  "user"      - append the partial reply as an assistant turn, then a short user turn
                "Continue exactly where you stopped." Works on every OpenAI-compatible
                server. Default.
  "prefill"   - send the partial reply as the final assistant message with
                continue_final_message=True / add_generation_prompt=False (vLLM style),
                so the model literally keeps writing the same turn. Use only if your
                server honours those fields; check with `fullthrottle probe-continue`.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .client import THINK_RE, Client, Completion

CONTINUE_MSG = "Continue exactly where you stopped. Do not repeat earlier text."


@dataclass
class Extended:
    text: str                    # visible reply, all chunks joined
    raw: str                     # raw reply, all chunks joined
    completion_tokens: int
    seconds: float
    finish_reason: str           # of the last chunk
    chunks: list[dict] = field(default_factory=list)  # per chunk: tokens, finish_reason


def _join(prev: str, nxt: str) -> str:
    """Join two chunks, trimming an overlap if the model repeated the tail."""
    if not prev:
        return nxt
    tail = prev[-200:]
    for k in range(min(len(tail), len(nxt)), 20, -1):  # overlap of >20 chars
        if tail.endswith(nxt[:k]):
            return prev + nxt[k:]
    return prev + nxt


def generate(client: Client, messages: list[dict], sampling: dict,
             chunk: int = 2048, max_total: int = 8192, mode: str = "user",
             start: str = "") -> Extended:
    """max_total counts only tokens generated in this call. `start` is a reply already
    generated earlier (e.g. a saved cut-off sample) to continue from."""
    raw = start
    tokens = 0
    seconds = 0.0
    chunks = []
    finish = ""
    while True:
        budget = min(chunk, max_total - tokens)
        if budget <= 0:
            break
        if not raw:
            msgs, extra = messages, {}
        elif mode == "prefill":
            msgs = messages + [{"role": "assistant", "content": raw}]
            extra = {"continue_final_message": True, "add_generation_prompt": False}
        else:
            msgs = messages + [{"role": "assistant", "content": raw},
                               {"role": "user", "content": CONTINUE_MSG}]
            extra = {}
        c: Completion = client.chat(msgs, max_tokens=budget, **sampling, **extra)
        piece = c.raw
        raw = _join(raw, piece)
        tokens += c.completion_tokens
        seconds += c.seconds
        finish = c.finish_reason
        chunks.append({"tokens": c.completion_tokens, "finish_reason": finish})
        if finish != "length":
            break
    text = THINK_RE.sub("", raw).strip()
    if "</think>" in text:
        text = text.split("</think>")[-1].strip()
    return Extended(text=text, raw=raw, completion_tokens=tokens, seconds=seconds,
                    finish_reason=finish, chunks=chunks)
