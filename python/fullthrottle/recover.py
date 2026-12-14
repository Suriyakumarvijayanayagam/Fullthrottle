"""Recovery experiment: how many cut-off replies does budget extension rescue?

Takes a finished (or partial) results file, finds every sample that was cut off at the
token limit, and continues THAT EXACT reply (no regeneration) in chunks up to
max_total tokens. Because the first part of each reply is reused, this measures the
value of budget extension directly, at the lowest possible cost.
"""
from __future__ import annotations

import json
from pathlib import Path

from .bench import SYSTEMS, select
from .client import Client
from .extend import generate
from .strategies import SYSTEM, extract_answer


def load_rows(path: str) -> list[dict]:
    p = Path(path)
    if p.suffix == ".jsonl" or p.name.endswith(".partial.jsonl"):
        rows = []
        for line in p.read_text().splitlines():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                break
        return rows
    return json.loads(p.read_text())["rows"]


def recover(client: Client, results: str, dataset: str, limit: int, seed: int,
            sampling: dict, chunk: int = 2048, max_total: int = 8192,
            mode: str = "user", out: str | None = None) -> dict:
    rows = load_rows(results)
    items, _ = select(dataset, limit, seed)
    system = SYSTEMS.get(dataset, SYSTEM)
    report = []
    for row in rows:
        it = items[row["q"] - 1]
        if (row["gold"], row.get("id")) != (it["answer"], it.get("id")):
            raise SystemExit(f"q{row['q']} does not match dataset/seed/limit")
        for si, smp in enumerate(row.get("raw", [])):
            if smp.get("finish_reason") != "length":
                continue
            msgs = [{"role": "system", "content": system},
                    {"role": "user", "content": it["question"]}]
            # continue the saved reply: seed generate() with it via a resumed history
            first = {"role": "assistant", "content": smp["text"]}
            e = generate(client, msgs, sampling, chunk=chunk,
                         max_total=max_total - smp["tokens"], mode=mode,
                         start=first["content"])
            ans = None if e.finish_reason == "length" else extract_answer(e.text)
            rec = {"q": row["q"], "id": row.get("id"), "level": row.get("level"),
                   "sample": si, "gold": it["answer"], "pred": ans,
                   "correct": ans == it["answer"], "finished": e.finish_reason != "length",
                   "orig_tokens": smp["tokens"], "extra_tokens": e.completion_tokens,
                   "extra_seconds": round(e.seconds, 1), "chunks": e.chunks,
                   "tail": e.text[-300:]}
            report.append(rec)
            print(f"q{row['q']} L{row.get('level')} sample{si}: "
                  f"{'finished' if rec['finished'] else 'still cut off'} "
                  f"pred={ans} gold={it['answer']} {'✓' if rec['correct'] else '✗'} "
                  f"(+{e.completion_tokens} tokens)", flush=True)
    summary = {
        "results": results, "cut_off_samples": len(report),
        "finished_after_extension": sum(r["finished"] for r in report),
        "correct_after_extension": sum(r["correct"] for r in report),
        "extra_tokens": sum(r["extra_tokens"] for r in report),
        "max_total": max_total, "chunk": chunk, "mode": mode,
    }
    if out:
        Path(out).write_text(json.dumps({"summary": summary, "rows": report}, indent=2))
    return summary
