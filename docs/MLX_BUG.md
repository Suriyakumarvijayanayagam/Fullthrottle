# mlx_lm.server: "Sequence N has an empty prompt" kills the generation thread

Known upstream: ml-explore/mlx-lm#1215; fix proposed in #1887.

Reported upstream: reproduction posted on ml-explore/mlx-lm#1887.

## Environment

- mlx-lm 0.32.2, mlx 0.32.5, Python 3.12.16, macOS 27.2.1, MacBook Air M1 8 GB
- Model: `mlx-community/Qwen3.5-4B-4bit`
- Server command:
  `python -m mlx_lm.server --model mlx-community/Qwen3.5-4B-4bit --port 8080 --prompt-cache-size 1 --prefill-step-size 512`
- One client at a time (no concurrent requests).

## What happened (2026-12-13 14:37:21)

A client continues a cut-off reply with `/v1/completions`: request 1 sends prompt P and stops at
`max_tokens` (`finish_reason: "length"`); request 2 sends prompt P + (text of reply 1).
Request 2 crashed the generation thread. Every later request fails ("generation thread died"),
so the server must be restarted.

Server log around the crash (request 1 = 137-token prompt, 1,024 tokens generated in 64 s):

```
2026-12-13 14:36:16,976 - INFO - Prompt processing progress: 136/137
2026-12-13 14:36:17,013 - INFO - Prompt processing progress: 137/137
2026-12-13 14:37:21,727 - INFO - Prompt Cache: 1 sequences, 0.09 GB
2026-12-13 14:37:21,734 - INFO - - assistant: 1 sequences, 0.09 GB
2026-12-13 14:37:21,734 - INFO - - user: 0 sequences, 0.00 GB
2026-12-13 14:37:21,735 - INFO - - system: 0 sequences, 0.00 GB
127.0.0.1 - - [13/Dec/2026 14:37:21] "POST /v1/completions HTTP/1.1" 200 -
2026-12-13 14:37:21,770 - ERROR - mlx_lm.server generation thread died: Sequence 23 has an empty prompt.
```

Note there is **no "Prompt processing progress" line for request 2**: it failed 43 ms after
request 1 returned, before any prompt processing.

## Traceback (verbatim)

```
2026-12-13 14:37:21,770 - ERROR - mlx_lm.server generation thread died: Sequence 23 has an empty prompt.
Traceback (most recent call last):
  File ".../site-packages/mlx_lm/server.py", line 544, in _run_generate
    self._generate()
  File ".../site-packages/mlx_lm/server.py", line 867, in _generate
    (uid,) = batch_generator.insert_segments(
             ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File ".../site-packages/mlx_lm/generate.py", line 1698, in insert_segments
    raise ValueError(f"Sequence {uid} has an empty prompt.")
ValueError: Sequence 23 has an empty prompt.
----------------------------------------
Exception occurred during processing of request from ('127.0.0.1', 50883)
Traceback (most recent call last):
  File ".../python3.12/socketserver.py", line 697, in process_request_thread
    self.finish_request(request, client_address)
  File ".../python3.12/socketserver.py", line 362, in finish_request
    self.RequestHandlerClass(request, client_address, self)
  File ".../site-packages/mlx_lm/server.py", line 1887, in <lambda>
    lambda *args, **kwargs: handler_class(
                            ^^^^^^^^^^^^^^
  File ".../site-packages/mlx_lm/server.py", line 1211, in __init__
    super().__init__(*args, **kwargs)
  File ".../python3.12/socketserver.py", line 766, in __init__
    self.handle()
  File ".../python3.12/http/server.py", line 440, in handle
    self.handle_one_request()
  File ".../python3.12/http/server.py", line 428, in handle_one_request
    method()
  File ".../site-packages/mlx_lm/server.py", line 1352, in do_POST
    self.handle_completion(request, stop_words)
  File ".../site-packages/mlx_lm/server.py", line 1611, in handle_completion
    for gen in response:
               ^^^^^^^^
  File ".../site-packages/mlx_lm/server.py", line 1175, in _inner
    response = self._await_response(response_queue)
               ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File ".../site-packages/mlx_lm/server.py", line 1160, in _await_response
    raise RuntimeError("generation thread died") from None
RuntimeError: generation thread died
```

(`...` = `/Users/<user>/projects/fullthrottle/.venv/lib/python3.12` and the Homebrew Python prefix.)
Full logs: `experiments/smart_think/results/server_escalate_extend.run1_crash.log` and
`proxy_escalate_extend.run1_crash.log`.

## The triggering request

The request body was **not logged**, so this is reconstructed from the client code
(`rust/src/smart.rs`, escalate/extend path; `rust/src/client.rs::complete`).
The second field is not reproducible exactly because reply 1 was sampled at temperature 1.0.

Request 1 (fast attempt, cut off):

```
POST /v1/completions
{"model": "mlx-community/Qwen3.5-4B-4bit",
 "prompt": "<|im_start|>system\nSolve the problem step by step. The answer is an integer. End your reply with a final line of the form 'Answer: <integer>'.<|im_end|>\n<|im_start|>user\nWhen converting $\\frac{31}{11111}$ to a decimal, the decimal turns out to be a repeating decimal. How many digits repeat in this repeating decimal?\n\nFor example, if you get the repeating decimal $0.\\overline{123},$ then your answer should be $3,$ and if you get $0.436\\overline{7},$ your answer should be $1.$<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
 "max_tokens": 1024, "stream": false,
 "temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "presence_penalty": 1.5}
```
-> 137 prompt tokens, 1,024 completion tokens, `finish_reason: "length"`.

Request 2 (continuation, crashed):

```
POST /v1/completions
{"model": "mlx-community/Qwen3.5-4B-4bit",
 "prompt": "<request 1 prompt>" + "<the 1,024-token text of reply 1, verbatim>",
 "max_tokens": 7168, "stream": false,
 "temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "presence_penalty": 1.5}
```

(MATH-500 `test/prealgebra/465.json`. The system and user text are exact as sent by the
FullThrottle bench; the ChatML wrapper is FullThrottle's `chatml_nothink`.)

## Likely cause (inferred, not verified in the mlx-lm source)

With `--prompt-cache-size 1`, request 1's KV cache (prompt + generated tokens) is kept. Request 2's
prompt re-tokenizes to exactly that token sequence, so after the cache prefix is reused there are
**zero** new prompt tokens, and `BatchGenerator.insert_segments` rejects an empty segment instead of
starting generation from the cached state. An earlier continuation in the same run (a GSM8K question)
did not crash; plausibly its re-tokenized text differed by at least one token from the cached sequence.

Expected: a full cache hit should generate from the cached state (or re-process the last token).

## Workaround

Start the server with `--prompt-cache-size 0` (no cache reuse). See the rerun results in
`experiments/smart_think/` for whether the error recurs with that setting.
