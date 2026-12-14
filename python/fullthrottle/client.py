"""Minimal OpenAI-compatible chat client (stdlib only).

Works with any local server that speaks the OpenAI chat API:
  - mlx_lm.server   (default http://127.0.0.1:8080/v1)
  - LM Studio       (default http://127.0.0.1:1234/v1)
  - Ollama          (default http://127.0.0.1:11434/v1)
  - llama.cpp server (default http://127.0.0.1:8080/v1)
"""
from __future__ import annotations

import json
import re
import time
import urllib.request
from dataclasses import dataclass

THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


@dataclass
class Completion:
    text: str            # visible answer (thinking stripped)
    raw: str             # full text as returned
    completion_tokens: int
    seconds: float
    finish_reason: str = ""  # "length" means cut off at max_tokens

    @property
    def tokens_per_second(self) -> float:
        return self.completion_tokens / self.seconds if self.seconds > 0 else 0.0


class Client:
    def __init__(self, base_url: str, model: str, timeout: float = 1800.0):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout

    def chat(self, messages: list[dict], **sampling) -> Completion:
        body = {"model": self.model, "messages": messages, "stream": False}
        body.update({k: v for k, v in sampling.items() if v is not None})
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            data = json.loads(resp.read())
        dt = time.perf_counter() - t0

        msg = data["choices"][0]["message"]
        raw = msg.get("content") or ""
        # Some servers return reasoning separately; keep it in raw for token accounting.
        reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
        text = THINK_RE.sub("", raw).strip()
        if "</think>" in text:  # unterminated / partial think block
            text = text.split("</think>")[-1].strip()

        usage = data.get("usage") or {}
        toks = usage.get("completion_tokens") or max(1, len((reasoning + raw).split()))
        return Completion(text=text, raw=reasoning + raw, completion_tokens=toks, seconds=dt,
                          finish_reason=data["choices"][0].get("finish_reason") or "")
