"""Where does speculative output diverge from normal greedy output? Qwen3 pair only.
Per prompt: A) normal, B) normal again, C) speculative k=4 (greedy, 200 tokens). Saves all texts.
Run: python specdec_diverge.py   (writes specdec_diverge.json)"""
import json

import mlx.core as mx
from mlx_lm import load, stream_generate
from mlx_lm.sample_utils import make_sampler

from specdec_test import PAIRS, PROMPTS, chat_prompt  # same prompts and template, unmodified

MAX_TOKENS, K = 200, 4


def gen(model, tok, prompt, draft=None):
    kw = {"draft_model": draft, "num_draft_tokens": K} if draft is not None else {}
    toks, gaps, text = [], [], ""
    for r in stream_generate(model, tok, prompt, max_tokens=MAX_TOKENS,
                             sampler=make_sampler(temp=0.0), **kw):
        toks.append(int(r.token))
        top2 = mx.topk(r.logprobs, 2)  # how close the greedy choice was to the runner-up
        gaps.append(round(float(top2.max() - top2.min()), 4))
        text += r.text
    return {"text": text, "tokens": toks, "top1_top2_gap": gaps}


def first_diff(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def context(tok, toks, i, before=4, after=4):
    return (tok.decode(toks[max(0, i - before):i]) + " [[" + tok.decode(toks[i:i + 1]) + "]] "
            + tok.decode(toks[i + 1:i + 1 + after]))


def main():
    target_id, draft_id = PAIRS["qwen3"]
    model, tok = load(target_id)
    draft, _ = load(draft_id)
    gen(model, tok, chat_prompt(tok, "Hi"))  # warm up
    out = []
    for pi, text in enumerate(PROMPTS):
        p = chat_prompt(tok, text)
        runs = {"A": gen(model, tok, p), "B": gen(model, tok, p), "C": gen(model, tok, p, draft)}
        row = {"prompt": pi, "question": text, "runs": runs}
        for other in ("B", "C"):
            i = first_diff(runs["A"]["tokens"], runs[other]["tokens"])
            row[f"A_vs_{other}"] = None if i is None else {
                "first_diff_token": i,
                "A_context": context(tok, runs["A"]["tokens"], i),
                f"{other}_context": context(tok, runs[other]["tokens"], i),
                "A_gap_at_diff": runs["A"]["top1_top2_gap"][i] if i < len(runs["A"]["tokens"]) else None,
                f"{other}_gap_at_diff": runs[other]["top1_top2_gap"][i] if i < len(runs[other]["tokens"]) else None,
            }
            print(f"prompt {pi} A vs {other}: " + ("identical" if i is None else
                  f"diverge at token {i}\n   A: {row[f'A_vs_{other}']['A_context']!r}"
                  f"\n   {other}: {row[f'A_vs_{other}'][f'{other}_context']!r}"
                  f"\n   top1-top2 logprob gap there: A {row[f'A_vs_{other}']['A_gap_at_diff']}, "
                  f"{other} {row[f'A_vs_{other}'][f'{other}_gap_at_diff']}"))
        out.append(row)
    with open("specdec_diverge.json", "w") as f:
        json.dump(out, f, indent=2)
    print("Saved specdec_diverge.json")


if __name__ == "__main__":
    main()
