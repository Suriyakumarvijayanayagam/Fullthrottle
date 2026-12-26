# Report: does "failures = cut-offs" hold on coding?

Pre-registration: `PREREG.md` (commit 1f2388b, made before any model call). Run on 2026-12-26,
09:33 to 11:47, MacBook Air M1 8 GB, `mlx-community/Qwen3.5-4B-4bit` (revision 0e7ffd5c) on
mlx_lm.server 0.32.2, thinking on, seed 0, HumanEval/0 to /39. All 80 replies finished; nothing is
estimated or filled in.

## Results

| | 4096 tokens | 8192 tokens |
|---|---|---|
| pass@1 | **33/40 (82.5%)** | **36/40 (90.0%)** |
| Failures | 7 | 4 |
| Failures cut off at the limit | **6** | 3 |
| Failures finished but wrong | 1 | 1 |
| Finished with no code block | 0 | 0 |
| Output tokens (total) | 47,000 | 64,732 (+38%) |
| Wall time (total) | 49.2 min | 73.5 min (+49%) |
| Median output tokens | 706 | 706 |

**Of the 7 failures at 4096, 6 were cut off and 1 finished but was wrong.** All 6 cut-offs stopped inside
thinking: the model had not started its answer.

## Per problem (every problem that failed or was cut off in either arm)

| Problem | 4096 | 8192 |
|---|---|---|
| HumanEval/1 | fail, finished (1,026 tokens; wrong output) | fail, same reply |
| HumanEval/10 | cut off | cut off |
| HumanEval/11 | cut off | **pass** (4,595 tokens) |
| HumanEval/24 | cut off | cut off |
| HumanEval/32 | cut off | cut off |
| HumanEval/36 | cut off | **pass** (4,946 tokens) |
| HumanEval/38 | cut off | **pass** (8,191 tokens: one token under the limit) |

The other 33 problems passed in both arms.

## McNemar test, 4096 vs 8192 (exact, two-sided)

Discordant pairs: 0 passed only at 4096, 3 passed only at 8192 (HumanEval/11, /36, /38).
**p = 0.25.** The difference is not significant. With only 6 cut-offs at 4096, the smallest p this design
could reach is 0.031 (all 6 recovered).

## Same seed: did the arms differ only in the budget?

Yes. For the 34 problems that finished within 4096 tokens, the 8192 reply was identical (thinking and
answer). For the 6 cut-off problems, the 4096 reply is an exact prefix of the 8192 reply. So every
difference between the arms is caused by the budget alone.

## What this says

- **At 4096, "failures = cut-offs" holds on coding too:** 6 of 7 failures were cut off while thinking, and
  only 1 was a finished wrong answer.
- **Doubling the budget recovered half of them** (3 of 6) and broke nothing. It cost 38% more tokens and
  49% more time across the 40 problems, nearly all of it spent on the 6 long problems.
- **The other 3 were still thinking at 8192.** Their reasoning ends in re-checking ("Wait, I should
  verify..."), so more budget alone may not finish them. One recovered pass (/38) had a one-token margin.
- The one finished-but-wrong failure (/1) was the same reply in both arms: budget can't fix it.

## Limits

- 40 problems, one model, one machine, one sample per problem (seed 0), one prompt wording.
- p = 0.25: the 4096 vs 8192 accuracy difference is not statistically significant at this size.
- HumanEval's tests are small, so a pass is weaker evidence of correct code than a larger test suite.
- These are the first 40 HumanEval problems in order, not a random sample.
- The memory limit in the sandbox is a resident-size poll every 50 ms, not a kernel limit; macOS does not
  enforce `RLIMIT_AS`.

## Run log and deviations

- No protocol deviations: same questions, settings, arms and scoring as pre-registered.
- Disk floor was 30 GB instead of 35 GB, decided by the user before the prereg was written (it is in PREREG.md).
- Guard stop 1, 09:12: memory pressure turned critical while the model loaded, before any request. The Mac
  was restarted; 0 results existed, so nothing was lost or redone.
- Guard stop 2, 11:35: AC power was lost after 38 of 40 problems in the 8192 arm. The run resumed at 11:37
  when AC returned and finished /38 and /39. With the same seed, the resume does not change replies.
- Swap peaked at 404 MB (guard limit: 600 MB above each arm's baseline).

Raw data: `results/arm_4096.jsonl`, `results/arm_8192.jsonl` (full replies, sandbox output),
`results/guard.log`, `results/server.log`, `results/run.log`. Numbers: `python harness.py analyze`.
