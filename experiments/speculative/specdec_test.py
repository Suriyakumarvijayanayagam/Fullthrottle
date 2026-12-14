"""FullThrottle experiment: does speculative decoding speed up a 4B model on an 8 GB M1?

A small draft model guesses k tokens; the 4B target checks them all in ONE pass over its
weights. On a bandwidth-bound Mac that should mean more tokens per weight read.

Correctness check built in: with greedy decoding, speculative output must be IDENTICAL
to normal output. Any mismatch is reported.

Run with the Python that has mlx-lm:  python specdec_test.py
Options: --pairs qwen35,qwen3   --k 2,4   --max-tokens 200
"""
from __future__ import annotations

import argparse
import gc
import json
import time

import mlx.core as mx
from mlx_lm import load, stream_generate
from mlx_lm.sample_utils import make_sampler

PAIRS = {
    # hybrid model (recurrent layers): may not support draft models in this mlx-lm
    "qwen35": ("mlx-community/Qwen3.5-4B-4bit", "mlx-community/Qwen3.5-0.8B-4bit"),
    # plain transformer: draft-model speculation is supported
    "qwen3": ("mlx-community/Qwen3-4B-4bit", "mlx-community/Qwen3-0.6B-4bit"),
}

PROMPTS = [
    "A train travels 180 km in 2.5 hours, then 120 km in 1.5 hours. What is its average "
    "speed for the whole trip? Show your steps.",
    "Write a Python function that returns the n-th Fibonacci number iteratively, with a docstring.",
    "Explain in one paragraph why the sky is blue.",
    "List five practical tips for saving electricity at home.",
    "Solve for x: 3x + 7 = 2x - 5. Explain each step.",
]


def chat_prompt(tok, text):
    msgs = [{"role": "user", "content": text}]
    try:
        return tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False,
                                       enable_thinking=False)
    except TypeError:
        return tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)


def run(model, tok, prompt, max_tokens, draft=None, k=0):
    kw = {"draft_model": draft, "num_draft_tokens": k} if draft is not None else {}
    toks, accepted, text = 0, 0, ""
    t0 = time.perf_counter()
    first = None
    for r in stream_generate(model, tok, prompt, max_tokens=max_tokens,
                             sampler=make_sampler(temp=0.0), **kw):
        if first is None:
            first = time.perf_counter()  # exclude prompt processing from decode speed
        toks += 1
        accepted += int(getattr(r, "from_draft", False))
        text += r.text
    end = time.perf_counter()
    decode_s = max(end - (first or t0), 1e-9)
    return {"tokens": toks, "decode_tps": (toks - 1) / decode_s, "wall_s": end - t0,
            "accepted": accepted, "text": text}


def free(*objs):
    for o in objs:
        del o
    gc.collect()
    mx.clear_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default="qwen35,qwen3")
    ap.add_argument("--k", default="2,4", help="draft tokens per step to try")
    ap.add_argument("--max-tokens", type=int, default=200)
    ap.add_argument("--out", default="specdec_results.json")
    a = ap.parse_args()
    ks = [int(x) for x in a.k.split(",")]
    results = []

    for name in a.pairs.split(","):
        target_id, draft_id = PAIRS[name]
        print(f"\n=== {name}: target {target_id}, draft {draft_id}")
        model, tok = load(target_id)
        draft, _ = load(draft_id)
        prompts = [chat_prompt(tok, p) for p in PROMPTS]
        run(model, tok, prompts[0], 16)  # warm up

        for pi, p in enumerate(prompts):
            base = run(model, tok, p, a.max_tokens)
            row = {"pair": name, "prompt": pi, "baseline_tps": round(base["decode_tps"], 1),
                   "tokens": base["tokens"]}
            print(f" prompt {pi}: baseline {base['decode_tps']:.1f} tok/s ({base['tokens']} tokens)")
            for k in ks:
                try:
                    s = run(model, tok, p, a.max_tokens, draft, k)
                except Exception as e:  # e.g. cache cannot be rolled back on this architecture
                    row[f"k{k}"] = f"ERROR: {type(e).__name__}: {e}"
                    print(f"   k={k}: NOT SUPPORTED -> {type(e).__name__}: {e}")
                    continue
                same = s["text"] == base["text"]
                row[f"k{k}"] = {"tps": round(s["decode_tps"], 1),
                                "speedup": round(s["decode_tps"] / base["decode_tps"], 2),
                                "accept_rate": round(s["accepted"] / max(1, s["tokens"]), 2),
                                "identical_output": same}
                print(f"   k={k}: {s['decode_tps']:.1f} tok/s  x{s['decode_tps'] / base['decode_tps']:.2f}"
                      f"  accepted {s['accepted']}/{s['tokens']}"
                      f"  {'identical' if same else 'OUTPUT DIFFERS'}")
            results.append(row)
        free(model, draft)

    with open(a.out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved {a.out}")
    for name in a.pairs.split(","):
        rows = [r for r in results if r["pair"] == name]
        for k in ks:
            ok = [r[f"k{k}"] for r in rows if isinstance(r.get(f"k{k}"), dict)]
            if ok:
                sp = sum(x["speedup"] for x in ok) / len(ok)
                same = sum(x["identical_output"] for x in ok)
                print(f" {name} k={k}: mean speedup x{sp:.2f}, identical output {same}/{len(ok)}")
            else:
                print(f" {name} k={k}: not supported")


if __name__ == "__main__":
    main()
