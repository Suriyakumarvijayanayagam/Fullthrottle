# Ollama integration test (v0.6.1)

Date: 2026-12-13, MacBook Air M1 8 GB, **on battery (100%)** for this short test; memory pressure level 2 max.

- Removed `qwen3.5:4b` (4.0 GB, over the ~3 GB limit).
- Model used: **`qwen3:1.7b`** (1.36 GB). `qwen3.5:2b` was skipped: its registry manifest is 2.68 GB (over the ~2 GB limit).
- Ollama 0.40.21 (the Ollama app's server). `cargo test`: **56/56 pass**; release build OK.

## a) `fullthrottle doctor --server ollama`

```

FullThrottle Doctor

 · Machine           Apple M1 (arm64), 8 GB RAM, 34 GB free disk
 ! Python            python3 is Python 3.9.6
                     fix: If you run MLX through this Python, use 3.12 instead (e.g. `uv venv -p 3.12`): on 3.9, pip only finds mlx-lm 0.29.1, which cannot load Qwen3.5. Point FullThrottle at the right one with --python or FULLTHROTTLE_PYTHON.
 · mlx-lm            not installed for python3
 ! Memory            8 GB: stick to ~3 GB models (a 4B at 4-bit); bigger ones swap or crash
                     fix: Use a 4-bit model of 4B or smaller, close heavy apps, and start the server with `fullthrottle serve` (memory-safe settings).
 · GPU memory limit  iogpu.wired_limit_mb = macOS default (about 2/3 to 3/4 of RAM)
 ! Power             running on battery
                     fix: Long runs: plug in, and use `caffeinate -i` so the Mac does not sleep.
 ✓ Server            ollama at http://127.0.0.1:11434/v1, model qwen3:1.7b
 ! Ollama context    Ollama's default context is 4,096 tokens (prompt + reply) unless configured; couldn't read the loaded model's setting
                     fix: Set OLLAMA_CONTEXT_LENGTH=8192 (or more) for the Ollama server and restart it, or put `fullthrottle proxy` in front, which asks for num_ctx=8192 on every request.
 · Speed             34.8 tokens/s
 ! Thinking switch   this model thinks by default: 598 tokens without the switch, 4 with it
                     fix: When you want fast answers, make sure your app sends `chat_template_kwargs: {"enable_thinking": false}` (preset `qwen-nothink` does): 150x fewer tokens on this question.
 ✓ Sampling fields   server accepts top_k, min_p, presence_penalty

 0 problem(s), 5 warning(s).

 Tip: add --probe 3 to test whether hard questions get cut off at your token limit.
exit=0
```

Notes: the Python/mlx-lm lines check `python3` because this was run from the v0.6.1 folder without `FULLTHROTTLE_PYTHON` set in the shell; they do not matter for Ollama.

## b) Proxy (`proxy --upstream ollama --port 8090`, default router)

Proxy log:

```
fullthrottle proxy listening on http://127.0.0.1:8090/v1  (upstream http://127.0.0.1:11434/v1)
point your agent's OpenAI base URL here; Ctrl-C to stop
[fullthrottle] upstream is Ollama: using its native API (think, raw prompts, num_ctx=8192)
[fullthrottle] easy / direct: think 0 + answer 10 + overhead 0 tokens, 0.4s, probes []
[fullthrottle] easy / direct: think 0 + answer 135 + overhead 0 tokens, 3.7s, probes []
[fullthrottle] hard / extended: think 0 + answer 1484 + overhead 0 tokens, 44.2s, probes []
```

### 1. What is the capital of France?

Wall time 0.45 s, finish_reason `stop`.

`fullthrottle` field:

```json
{
  "answer_tokens": 10,
  "cut_off": false,
  "overhead_tokens": 0,
  "probes": [],
  "route": "easy",
  "seconds": 0.4,
  "stopped": "direct",
  "think_tokens": 0
}
```

Answer:

```
The capital of France is **Paris**.
```

### 2. What is 17 * 23?

Wall time 3.75 s, finish_reason `stop`.

`fullthrottle` field:

```json
{
  "answer_tokens": 135,
  "cut_off": false,
  "overhead_tokens": 0,
  "probes": [],
  "route": "easy",
  "seconds": 3.7,
  "stopped": "direct",
  "think_tokens": 0
}
```

Answer:

```
To find $ 17 \times 23 $, we can use the distributive property:

$$
17 \times 23 = 17 \times (20 + 3) = (17 \times 20) + (17 \times 3)
$$

Now calculate each part:

- $ 17 \times 20 = 340 $
- $ 17 \times 3 = 51 $

Add them together:

$$
340 + 51 = 391
$$

### Final Answer:
$$
\boxed{391}
$$
```

### 3. Level-5 MATH (intermediate_algebra/1544, gold answer 6): number of quadratics x^2+ax+b=0 such that whenever c is a root, c^2-2 is also a root

Wall time 44.34 s, finish_reason `stop`.

`fullthrottle` field:

```json
{
  "answer_tokens": 1484,
  "cut_off": false,
  "overhead_tokens": 0,
  "probes": [],
  "route": "hard",
  "seconds": 44.2,
  "stopped": "extended",
  "think_tokens": 0
}
```

Answer (last 600 characters):

```
h is also a root.

So this works.

Try $ r_1 = -2 $:

- $ r_2 = (-2)^2 - 2 = 4 - 2 = 2 $
- So roots are -2 and 2

From Vieta:

- $ a = -2 + 2 = 0 $
- $ b = (-2)(2) = -4 $

So quadratic is $ x^2 - 4 = 0 $

Check condition:

- If -2 is a root, then $ c = -2 \Rightarrow c^2 - 2 = 4 - 2 = 2 $, which is also a root.

So this works.

---

### Step 3: Count the Valid Quadratics

We found that the following quadratics satisfy the condition:

1. $ x^2 + 10x + 21 = 0 $
2. $ x^2 + 2x + 1 = 0 $
3. $ x^2 - 4x + 4 = 0 $
4. $ x^2 - 4 = 0 $

So **4** such quadratics.

---

### ✅ Final Answer:

$$
\boxed{4}
$$
```

## Verdict

- The proxy works end to end against Ollama: it switches to Ollama's native API, routes easy questions straight through (0.4 s, 3.7 s) and escalated the MATH question (`hard / extended`).
- The `fullthrottle` field now includes `cut_off` (false on all three).
- The 1.7B model answered the MATH question **4; the correct answer is 6** (it is an integration test, not an accuracy test).
- Afterwards: proxy stopped, `ollama stop qwen3:1.7b` (nothing loaded). The Ollama app itself was already running before this test and was left running.
