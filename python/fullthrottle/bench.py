"""Benchmark harness: measure accuracy, tokens and time per strategy.

Datasets:
  gsm8k          - grade-school math, auto-downloaded from OpenAI's GitHub
  math500-int    - MATH-500 (HuggingFaceH4/MATH-500, test) problems whose answer is a
                   plain integer, auto-downloaded from Hugging Face
  path/to.jsonl  - your own file, one {"question": ..., "answer": ...} per line
"""
from __future__ import annotations

import inspect
import json
import os
import random
import re
import time
import urllib.request
from pathlib import Path

from .client import Client
from .strategies import STRATEGIES, SYSTEM, normalize

GSM8K_URL = ("https://raw.githubusercontent.com/openai/grade-school-math/"
             "master/grade_school_math/data/test.jsonl")
MATH500_URL = ("https://huggingface.co/datasets/HuggingFaceH4/MATH-500/"
               "resolve/main/test.jsonl")
CACHE = Path(os.path.expanduser("~/.cache/fullthrottle"))
INT_SYSTEM = (
    "Solve the problem step by step. "
    "The answer is an integer. End your reply with a final line of the form 'Answer: <integer>'."
)
SYSTEMS = {"math500-int": INT_SYSTEM}


def load_math500_int() -> list[dict]:
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / "math500_test.jsonl"
    if not path.exists():
        print(f"Downloading MATH-500 test set to {path} ...")
        urllib.request.urlretrieve(MATH500_URL, path)
    rows = [json.loads(line) for line in open(path) if line.strip()]
    items = [{"question": r["problem"], "answer": r["answer"].strip(),
              "id": r["unique_id"], "level": r["level"]}
             for r in rows if re.fullmatch(r"-?\d+", r["answer"].strip())]
    print(f"math500-int: kept {len(items)} of {len(rows)} problems (plain-integer answers)")
    return items


def load_dataset(name: str) -> list[dict]:
    if name == "math500-int":
        return load_math500_int()
    if name == "gsm8k":
        CACHE.mkdir(parents=True, exist_ok=True)
        path = CACHE / "gsm8k_test.jsonl"
        if not path.exists():
            print(f"Downloading GSM8K test set to {path} ...")
            urllib.request.urlretrieve(GSM8K_URL, path)
    else:
        path = Path(name)
    items = []
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            ans = str(row["answer"])
            if "####" in ans:  # GSM8K format: reasoning ... #### 42
                ans = ans.split("####")[-1].strip()
            items.append({"question": row["question"], "answer": normalize(ans)})
    return items


def select(dataset: str, limit: int, seed: int) -> tuple[list[dict], int]:
    """The exact question list a run uses (same dataset, seed and limit -> same list)."""
    items = load_dataset(dataset)
    pool = len(items)
    random.Random(seed).shuffle(items)
    return items[:limit], pool


def strategy_kwargs(fn, dataset: str, max_tokens: int, n: int, extra: dict | None) -> dict:
    params = inspect.signature(fn).parameters
    kw = {"system": SYSTEMS.get(dataset, SYSTEM)}
    if "max_tokens" in params:
        kw["max_tokens"] = max_tokens
    if "n" in params:
        kw["n"] = n
    for k, v in (extra or {}).items():
        if k in params and v is not None:
            kw[k] = v
    return kw


def run(client: Client, dataset: str, strategy: str, sampling: dict,
        limit: int = 50, n: int = 5, max_tokens: int = 2048,
        seed: int = 0, out: str | None = None, extra: dict | None = None) -> dict:
    items, pool = select(dataset, limit, seed)  # same subset for every strategy
    fn = STRATEGIES[strategy]
    kw = strategy_kwargs(fn, dataset, max_tokens, n, extra)

    rows = []
    partial = Path(f"{out}.partial.jsonl") if out else None
    if partial and partial.exists():  # resume: reuse rows already checkpointed
        for line in partial.read_text().splitlines():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:  # last line cut off mid-write by a crash
                break
        for row in rows:
            it = items[row["q"] - 1]
            if (row["gold"], row.get("id")) != (it["answer"], it.get("id")):
                raise SystemExit(f"{partial} does not match this dataset/seed/limit (q{row['q']})")
        print(f"Resuming from {partial}: {len(rows)} questions already done", flush=True)
    done = {row["q"] for row in rows}
    log = open(partial, "a") if partial else None
    for i, it in enumerate(items, 1):
        if i in done:
            continue
        t1 = time.perf_counter()
        r = fn(client, it["question"], sampling, **kw)
        ok = r.answer == it["answer"]
        row = {"q": i, "id": it.get("id"), "level": it.get("level"),
               "gold": it["answer"], "pred": r.answer,
               "samples": r.samples, "correct": ok,
               "tokens": r.tokens, "seconds": round(r.seconds, 2),
               "wall": round(time.perf_counter() - t1, 2), "raw": r.raw}
        rows.append(row)
        if log:
            log.write(json.dumps(row) + "\n")
            log.flush()
            os.fsync(log.fileno())
        correct = sum(x["correct"] for x in rows)
        print(f"[{i}/{len(items)}] {'✓' if ok else '✗'} gold={it['answer']} "
              f"pred={r.answer} samples={len(r.samples)} "
              f"acc={correct / len(rows):.1%}", flush=True)
    if log:
        log.close()
    rows.sort(key=lambda x: x["q"])
    correct = sum(x["correct"] for x in rows)
    tokens = sum(x["tokens"] for x in rows)
    seconds = sum(x["seconds"] for x in rows)

    summary = {
        "model": client.model, "dataset": dataset, "strategy": strategy,
        "n": kw.get("n", 1), "sampling": sampling,
        "params": {k: v for k, v in kw.items() if k != "system"},
        "pool": pool, "questions": len(items), "accuracy": correct / max(1, len(items)),
        "total_tokens": tokens, "model_seconds": round(seconds, 1),
        "wall_seconds": round(sum(x.get("wall", x["seconds"]) for x in rows), 1),
        "tokens_per_second": round(tokens / seconds, 1) if seconds else 0,
        "avg_samples": sum(len(r["samples"]) for r in rows) / max(1, len(rows)),
    }
    if out:
        Path(out).write_text(json.dumps({"summary": summary, "rows": rows}, indent=2))
    return summary
