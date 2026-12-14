# Smart thinking: final report (v0.5 + v0.6.1)

MacBook Air M1 8 GB, Qwen3.5-4B-4bit on `mlx_lm.server`, FullThrottle proxy on :8090, bench preset
`qwen-think`, `--max-tokens 2048`, the same 20 GSM8K and 20 MATH-500 (integer) questions (seed 0) for
every mode. never/smart/always: v0.5 proxy (2026-12-13 morning). escalate_*: v0.6.1 proxy, default
budgets (fast attempt 1,024 tokens, extended total 8,192). The run was stopped by request at about 16:25
during escalate_think on MATH; that run was finished on 2026-12-14 with v0.7 (§5).

## 1. Results

| Dataset | Mode | Accuracy | Total tokens | Wall time | Notes |
|---|---|---|---|---|---|
| GSM8K | never (v0.5) | 85% (17/20) | 9,833 | 9.6 min | |
| GSM8K | smart (v0.5) | 95% (19/20) | 7,063 | 7.2 min | router sent 20/20 to "easy" |
| GSM8K | always (v0.5) | 95% (19/20) | 34,614 | 47.2 min | corrected: 95% (its 1 cut reply was already wrong) |
| GSM8K | escalate_extend | 90% (18/20) | 9,047 | 9.7 min | 19 fast, 1 extended |
| GSM8K | escalate_think | **100% (20/20)** | 12,119 | 12.4 min | 18 fast, 2 escalated to thinking (both stopped naturally) |
| MATH | never (v0.5) | 70% (14/20) | 21,407 | 25.3 min | |
| MATH | smart (v0.5) | 70% (14/20) | 25,769 | 26.6 min | router sent 19/20 to "easy" |
| MATH | always (v0.5) | 70% raw / **60% corrected** (12/20) | 51,558 | 63.8 min | v0.5 proxy hid truncation; 2 cut-off replies were scored correct by luck |
| MATH | escalate_extend | **85% (17/20)** | 43,458 | 45.3 min | 11 fast, 6 extended and finished, 3 hit the 8,192 budget |
| MATH | escalate_think | **80% (16/20)** | 78,773 | 109.7 min | 10 fast, 10 escalated; all 10 thought to the 4,096 budget, 4 of them also hit the 4,096 answer cap (v0.7 run, see §5) |

Wall time is the sum of per-question times. Token totals include everything the proxy generated
(router, probes, abandoned fast attempts, thinking, answer).

## 2. Exact McNemar tests (same questions, paired by question number and gold answer)

b = right only in the first mode, c = right only in the second; two-sided exact binomial on b + c.

| Comparison | Dataset | b | c | p |
|---|---|---|---|---|
| escalate_extend vs never | MATH | 3 | 0 | 0.25 |
| escalate_extend vs always (raw 70%) | MATH | 3 | 0 | 0.25 |
| escalate_extend vs always (corrected 60%) | MATH | 5 | 0 | 0.0625 |
| escalate_think vs never | GSM8K | 3 | 0 | 0.25 |
| escalate_think vs never | MATH | 2 | 0 | 0.5 |
| escalate_think vs always (corrected 60%) | MATH | 4 | 0 | 0.125 |
| escalate_think vs escalate_extend | MATH | 1 | 2 | 1.0 |

No comparison reaches p < 0.05 at n = 20. The direction is consistent (escalate never lost a question
the other mode got right), but the samples are too small to call it.

## 3. What escalate_extend fixed or broke vs never (MATH)

- **Fixed (3):** q2 (prealgebra/465, gold 5), q17 (intermediate_algebra/1544, gold 6),
  q19 (number_theory/753, gold 13). In never mode all three ran out of tokens at 2,048 without thinking.
- **Broke: none.**
- Still wrong: q4, q9, q14. All three used the full 8,192-token budget without finishing and are now
  correctly scored as no answer (v0.6.1 reports `finish_reason: "length"`).

For reference: escalate_think vs never on GSM8K fixed q5, q13, q15 and broke none;
escalate_extend vs never on GSM8K fixed q5, q13 and broke q10 (p = 1.0).

## 4. mlx_lm.server crash: "Sequence N has an empty prompt"

- First escalate_extend attempt (14:26–14:37): on MATH q2 the proxy extended a cut-off reply by sending
  prompt + reply-so-far to `/v1/completions`. `mlx_lm.server` (0.32.2, `--prompt-cache-size 1`) failed with
  `ValueError: Sequence 23 has an empty prompt` in `BatchGenerator.insert_segments`; the generation
  thread died, the proxy returned HTTP 502 and the bench stopped.
- Likely cause (inferred): the new prompt was exactly the cached sequence, so after reusing the prompt
  cache no tokens were left to process. One earlier extension (GSM8K) did not crash.
- **Workaround:** restart the server with `--prompt-cache-size 0` (no cache reuse; `--prefill-step-size 512`
  kept). Over the rest of the run (13 MATH questions with 6 extensions + 3 budget runs, and 21 think-mode
  requests) the error **did not appear again** and the server log shows no errors.
- Cost of the workaround: every extension re-processes the whole prompt and reply. Swap grew from 2.2 to
  4.1 GB during long 8,192-token extensions and tripped the 4 GB swap guard once (15:23, at MATH q18,
  with browsers open); after closing them the run resumed from the checkpoint without trouble.
- Traceback, server log excerpt and reconstructed requests: `../../MLX_BUG.md`.

## Files

`results/`: v0.5 never/smart/always JSON + proxy logs; `escalate_extend_*.json`, `escalate_think_gsm8k.json`,
`escalate_think_math500-int.json` (finished, §5), `proxy_escalate_extend.log` (last
segment) plus `proxy_escalate_extend.run1_crash.log`, `proxy_escalate_extend.run2_guard.log`,
`server_escalate_extend.run1_crash.log`, `proxy_escalate_think.log`.

## 5. escalate_think on MATH, finished with v0.7 (2026-12-14)

Resumed from the 1-row checkpoint (q1, correct) in a copy of the v0.6.1 results (v0.6.1 left unchanged).
v0.7 binary, `fullthrottle serve --model mlx-community/Qwen3.5-4B-4bit --run` (which starts
`mlx_lm.server --prompt-cache-size 0 --prefill-step-size 512`), proxy `--router escalate --escalate think`,
preset qwen-think, `--max-tokens 2048`, same 20 MATH-500 integer questions, seed 0. Run 09:40–11:30;
no server errors, swap peak about 3.0 GB, memory pressure never critical.

- **Accuracy 80% (16/20)**, 78,773 tokens, 109.7 min wall (sum of per-question times).
- **Routes:** 10 fast (direct answer, 18–63 s each), 10 escalated to thinking. Every escalated question
  stopped at the 4,096-token thinking budget (none stopped naturally); each took 8–15 min.
- **Wrong (4):** q2 (gold 5), q4 (gold 10), q14 (gold 4), q17 (gold 6). All four used the full 4,096
  thinking budget and then the full 4,096 answer tokens with no final answer (scored as no answer).

vs never (MATH): **fixed q9, q19**; broke none (p = 0.5).
vs always corrected (MATH): **fixed q5, q7, q9, q12**; broke none (p = 0.125).
vs escalate_extend (MATH): **fixed q9**; **broke q2, q17** (p = 1.0). think costs 1.8x the tokens and
2.4x the time of extend here, for one question fewer.

Files: `results/escalate_think_math500-int.json` (+ `.partial.jsonl`), `results/proxy_escalate_think_math_v07.log`.
