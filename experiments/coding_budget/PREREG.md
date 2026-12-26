# Pre-registration: does "failures = cut-offs" hold on coding?

Written and committed on 2026-12-26, before any model call in this experiment.
Nothing below changes after results are seen. Any deviation will be listed in REPORT.md.

## Question

On MATH-500 the small model's failures at a 4096-token budget were mostly replies cut off at the limit,
not finished-but-wrong answers. Does the same hold on code generation?

## Dataset

- HumanEval (openai/human-eval, `data/HumanEval.jsonl.gz`, SHA-256
  `b796127e635a67f93fb35c04f4cb03cf06f38c8072ee7cee8833d7bee06979ef`).
- Problems `HumanEval/0` to `HumanEval/39`: 40 problems, fixed, in that order.

## Model and server

- `mlx-community/Qwen3.5-4B-4bit`, Hugging Face revision `0e7ffd5c629ef7719d4cbc04069232580bfa9d9c`.
- `mlx_lm.server` (mlx-lm 0.32.2) on a MacBook Air M1, 8 GB, with
  `--prompt-cache-size 0 --prefill-step-size 512`, port 8080 (same server settings as the MATH runs).
- Thinking on: `chat_template_kwargs: {"enable_thinking": true}`.
- Sampling as the MATH budget runs: `temperature 0.7, top_p 0.8, top_k 20, min_p 0.0,
  presence_penalty 1.5`, plus `seed 0` on every request. With the same seed, each 8192 reply is
  expected to match the 4096 reply up to the cut, so the arms differ only in the budget.
- One request per problem per arm (n = 1), no system message. The only user message is:

  ````
  Complete the following Python function. Reply with the complete function, including its signature and any imports it needs, in one ```python code block.

  ```python
  <HumanEval prompt>```
  ````

## Arms

`max_tokens` 4096 and 8192 (thinking and answer together). The 4096 arm runs first, then 8192.

## Scoring: pass@1 with HumanEval's own tests

1. The answer is the reply's `content`. The server returns thinking separately (`reasoning`), and
   thinking text is never searched for code.
2. Extract the last closed fenced code block (` ``` ` ... ` ``` `) of the answer. No closed block = fail
   (this includes a reply cut off inside thinking or inside the code block).
3. The program is the HumanEval prompt, then the extracted code, then the task's `test` code, then
   `check(<entry_point>)`. Pass = the program exits with status 0.
4. Generated code runs only in a sandbox, never in the harness process: a child process under
   `sandbox-exec` (no network, no fork, file writes only inside a fresh temp directory), empty
   environment, 10 s wall-clock timeout, and a 512 MB memory limit (resident size polled every 50 ms
   and the process killed above it; macOS does not enforce `RLIMIT_AS`). Timeout or memory kill = fail.

## Recorded per problem and arm

Pass/fail, whether code was extracted, sandbox status and output tail, `finish_reason` and cut-off
(`finish_reason == "length"`), output tokens, prompt tokens, wall time, and the full reply text
(`reasoning` and `content`). Results are written to `results/arm_<max_tokens>.jsonl` after each problem.

## Analysis

1. Accuracy (pass@1) per arm.
2. Of the failures at 4096: how many were cut off vs finished but wrong (and, of the latter, how many
   had no code block).
3. Exact McNemar test, 4096 vs 8192, on the paired problems (two-sided binomial on the discordant pairs).

## Safety and stopping rules

- Before the run: AC power, at least 30 GB free disk (the user lowered the usual 35 GB floor for this
  run on 2026-12-26), memory pressure not critical. `caffeinate` keeps the Mac awake.
- Watchdog every 5 s: stop everything if swap grows more than 600 MB above the baseline measured at
  the start of each arm, if memory pressure turns critical, or if AC power is lost.
- After a stop the run resumes from the saved results. Missing results are never filled in or
  estimated; if the run cannot finish, the report covers only what finished.

## Limits known in advance

40 problems, one model, one machine, one sample per problem, one prompt wording.
