# Smart-think evaluation: never vs smart vs always

MacBook Air M1, 8 GB, AC power, `caffeinate -i`. Qwen3.5-4B-4bit on `mlx_lm.server`
(`--prompt-cache-size 1 --prefill-step-size 512`), proxy v0.5 on :8090.
`run_eval.sh 20` unchanged: preset `qwen-think`, `--max-tokens 2048`, 20 questions per dataset, seed 0.
Run 09:28–12:28 (3 h 0 min). Memory pressure level 1–2 throughout, swap peak 2.6 GB; no guard fired,
no request errored (120/120 rows saved, 120 proxy log lines).

## Results

| Dataset | Mode | Accuracy | Total tokens | Wall time | Replies cut at 2,048 (from proxy log) | Accuracy if cut = no answer |
|---|---|---|---|---|---|---|
| GSM8K | never | 85% (17/20) | 9,833 | 9.6 min | 1 | 85% |
| GSM8K | smart | **95%** (19/20) | **7,063** | **7.2 min** | 0 | 95% |
| GSM8K | always | 95% (19/20) | 34,614 | 47.2 min | 1 | 95% |
| MATH (int) | never | 70% (14/20) | 21,407 | 25.3 min | 6 | 70% |
| MATH (int) | smart | 70% (14/20) | 25,769 | 26.6 min | 6 | 70% |
| MATH (int) | always | 70% (14/20) | 51,558 | 63.8 min | 8 | **60%** |

- Smart matched always-think accuracy on GSM8K at 1/5 of the tokens and 1/6.5 of the time, but it did
  that by not thinking at all (next section). On GSM8K, never vs smart (85% vs 95%) is the same no-think
  path both times; the difference is sampling noise (temperature 1.0), not routing.
- On MATH all three modes score 70%. Always-think spent 2.4× the tokens for nothing.
- **The bench cannot see truncation through the proxy.** The proxy always returns
  `finish_reason: "stop"` (hard-coded at `rust/src/proxy.rs:63`), so the harness's
  "cut-off reply = no vote" rule never fires and the last number in a cut-off reply is scored.
  All 120 rows show `stop`, yet 22 replies hit the 2,048-token limit. Two of them scored correct by luck
  (always/MATH q2 and q7), hence the last column. No code was changed.

## 1. Router split (smart mode)

| Dataset | Easy | Hard |
|---|---|---|
| GSM8K | 20 | 0 |
| MATH | 19 | 1 |

The router called 39 of 40 questions EASY, including all five MATH level-5 questions. Router cost:
3 tokens per question.

## 2. Hard questions (smart, MATH)

Only one:

| q | Question | Level | Stop | Thinking tokens | Probe answers | Final answer | Gold | Correct |
|---|---|---|---|---|---|---|---|---|
| 19 | number_theory/753 | 4 | stable | 2,048 (+2,048 answer, cut off) | `-112131`, `1`, `-1121`, `-1121` | 5 | 13 | ✗ |

Stop reasons in smart mode: direct 39, stable 1, natural 0, budget 0.

For more data on the thinking path, always-think mode (every question takes it) stopped by
**stable 29, natural 11, budget 0** over 40 questions. MATH detail:

| q | Level | Stop | Think | Answer | Probes | Pred | Gold | |
|---|---|---|---|---|---|---|---|---|
| 1 | 1 | natural | 1,024 | 131 | (first sentence of the solution) | 1 | 1 | ✓ |
| 2 | 4 | stable | 1,024 | 2,048 cut | `11111`, `11111` | 5 | 5 | ✓ (cut, lucky) |
| 3 | 4 | stable | 2,560 | 499 | `8`, `5`, `-3`, `5`, `5` | 8 | 8 | ✓ |
| 4 | 4 | stable | 1,024 | 2,048 cut | `1`, `1` | 4 | 10 | ✗ |
| 5 | 5 | stable | 1,024 | 2,048 cut | (same restated sentence ×2) | -170 | 8 | ✗ |
| 6 | 3 | stable | 1,024 | 377 | `16`, `16` | 1 | 1 | ✓ |
| 7 | 4 | stable | 1,024 | 2,048 cut | `-4`, `-4` | 63 | 63 | ✓ (cut, lucky) |
| 8 | 5 | stable | 1,024 | 1,316 | `2010`, `2010` | 1440 | 1440 | ✓ |
| 9 | 5 | stable | 1,024 | 2,048 cut | (same restated sentence ×2) | 1 | 0 | ✗ |
| 10 | 2 | natural | 1,024 | 308 | (sentence) | 2 | 2 | ✓ |
| 11 | 2 | natural | 958 | 0 | `64` | 6 | 6 | ✓ |
| 12 | 4 | stable | 1,024 | 2,048 cut | `12345`, `12345` | 10 | 3 | ✗ |
| 13 | 1 | stable | 1,024 | 405 | `10`, `10` | 1 | 1 | ✓ |
| 14 | 5 | stable | 2,048 | 2,048 cut | `5`, `1`, `5`, `5` | 1 | 4 | ✗ |
| 15 | 4 | stable | 1,024 | 831 | `4`, `4` | 3 | 3 | ✓ |
| 16 | 1 | natural | 1,967 | 0 | `5`, (sentence), `1` | 47 | 47 | ✓ |
| 17 | 5 | stable | 2,560 | 2,048 cut | `0`, `2`, `0`, `1`, `1` | 2 | 6 | ✗ |
| 18 | 5 | stable | 1,536 | 862 | `10`, `20`, `20` | 10 | 10 | ✓ |
| 19 | 4 | stable | 1,536 | 706 | `-112131`, `-1121`, `-1121` | 13 | 13 | ✓ |
| 20 | 4 | stable | 2,048 | 638 | `103`, (sentence ×3) | 103 | 103 | ✓ |

**The probes do not measure the answer.** In all 30 stable stops (1 smart + 29 always) the agreeing
probe was neither the gold answer nor the final answer (checked programmatically: 0 of 30). They were
`1` (likely a list number such as "1."), a restated first sentence of the solution, or an intermediate
value (`11111`, `12345`, `2010`, `-1121`).
So "stable" usually fires after the minimum two chunks (1,024 tokens) on two identical non-answers.

## 3. Premature "stable" stops and wrong "easy" routes

**Stable but wrong:**
- smart: MATH q19 (above).
- always: GSM8K q9 (3,072 thinking, answer cut, pred 15 vs 25); MATH q4, q5, q9, q12, q14, q17.
- All 8 share the same pattern: thinking stopped as stable, then the "answer" phase kept reasoning
  for the full 2,048 tokens and was cut off. Every wrong answer in always-think mode is one of these.

**Routed easy and wrong (smart):**
- GSM8K q15: pred 219, gold 319 (finished, 356 tokens; arithmetic slip).
- MATH q2 (L4), q4 (L4), q9 (L5), q14 (L5), q17 (L5): all ran to 2,048 tokens without thinking and were
  cut off. These are the same questions that fail in never-think mode (q2, 4, 9, 14, 17, 19).

## 4. Do the token totals include thinking, probes and router?

Yes. For all 120 rows, the bench's `tokens` equals `think + answer + overhead` from the proxy log
(e.g. smart easy row: 2,048 answer + 3 router = 2,051; smart q19: 2,048 + 2,048 + 130 = 4,226).
The proxy's `usage.completion_tokens` is `think + answer + overhead`, where overhead = router call
(3 tokens) + every probe (32 each). Prompt tokens are reported as 0, so prompt processing of the
repeated probe and answer calls is not counted anywhere.

## 5. The "empty log line"

There is none. It came from my own preview command (`head -c 1500`) cutting a line in half.
All three proxy logs contain exactly 40 complete request lines and nothing else.

## Bottom line

- Smart routing saved tokens by almost never thinking, which is right for GSM8K-level questions and
  wrong for hard MATH: the router sends level-5 problems to the no-think path, where they run out of tokens.
- The thinking path's "stable" stop triggers on probes that are not answers, so it stops early and pushes
  the reasoning into the answer phase, where the 2,048 limit cuts it.
- The proxy hides truncation from clients (`finish_reason` always `stop`), which inflates accuracy.
- n = 20 per cell; none of the accuracy differences here are statistically meaningful.
