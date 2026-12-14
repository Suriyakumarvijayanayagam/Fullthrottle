# FullThrottle

**Push small local models to their full capacity, and prove it with numbers.**

Most people run a local model once, with default settings, and conclude that small models are weak. FullThrottle tests that conclusion. It runs the model the way its makers intended, then spends extra *test-time compute* on each question (several samples plus a vote), and measures the difference on public benchmarks.

The target hardware is the hardest case: a **fanless MacBook Air M1 with 8 GB of RAM**.

## Status: v0.4 (research prototype)

- [x] Works with any OpenAI-compatible local server (MLX, LM Studio, Ollama, llama.cpp)
- [x] Official sampling presets from model cards
- [x] `baseline` strategy: one answer per question
- [x] `sc` strategy: adaptive self-consistency, which stops sampling early once the majority answer can't be overturned
- [x] Benchmark harness (GSM8K, MATH-500 integer subset) with per-question checkpoints and raw replies
- [x] **v0.2** `extend` strategy: budget extension, which continues a cut-off reply in chunks instead of discarding it
- [x] **v0.2** `ft` strategy: extension, a fast path for short finished answers, and adaptive voting
- [x] **v0.2** `recover` command: continues the cut-off replies saved in a results file
- [x] **v0.2** `probe-continue`: checks which continuation mode your server supports
- [x] **v0.3** `doctor`: checks your setup for the traps that hide a model's capacity
- [x] **v0.3** `serve`: starts a memory-safe MLX server sized to your Mac
- [ ] Verifier strategy (the model checks its own answers)
- [ ] Speculative decoding (a 0.8B draft model with a 4B target)
- [ ] More benchmarks (HumanEval)
- [ ] Rust single-binary CLI
- [ ] Mojo GPU kernel experiments (see Roadmap)

## Quickstart (M1 Air, 8 GB)

Close Chrome and other heavy apps, and plug in the charger.

```bash
# 1. Install the MLX runtime and start a 4-bit 4B model server
pip install mlx-lm
mlx_lm.server --model mlx-community/Qwen3.5-4B-4bit --port 8080
#   (check the exact repo name on huggingface.co/mlx-community)

# 2. In a second terminal, from this folder:
python -m fullthrottle bench --model mlx-community/Qwen3.5-4B-4bit \
    --preset qwen-nothink --limit 20 --out baseline.json

python -m fullthrottle bench --model mlx-community/Qwen3.5-4B-4bit \
    --preset qwen-nothink --strategy sc --n 5 --limit 20 --out sc.json
```

Both runs use the **same 20 questions**, because the sample is shuffled with a fixed seed. Compare `accuracy`, `total_tokens` and `wall_seconds` in the two JSON files.

### Time budget on an 8 GB M1

At roughly 20 tokens/s, one answer of 300–500 tokens takes 15–25 seconds. That works out to about 5–8 minutes for 20 baseline questions, and 3–4x that for `sc`. Thinking mode (`--preset qwen-think --max-tokens 4096`) is much stronger but also much slower, so start with `qwen-nothink`.

## FullThrottle Doctor (v0.3)

```bash
python -m fullthrottle doctor              # about a minute
python -m fullthrottle doctor --probe 3    # also runs 3 hard MATH questions at your token limit (slow)
python -m fullthrottle serve --model mlx-community/Qwen3.5-4B-4bit --run
```

Every check comes from a problem we measured on a MacBook Air M1 (8 GB):

| Check | Trap it catches | Measured effect |
|---|---|---|
| Output budget (`--probe`) | Hard questions cut off at the token limit | 71.4% → 87.5% on hard MATH, going from 4,096 to 8,192 tokens |
| Thinking switch | "No-think" mode still thinking, or the server ignoring the switch | 1,160 tokens instead of 142 for 17 × 23 |
| Memory / `serve` | Metal "Insufficient Memory" crash on 8 GB, with no memory-pressure warning | Fixed by `--prompt-cache-size 1 --prefill-step-size 512` |
| Python / mlx-lm | Python 3.9 only gets mlx-lm 0.29.1, which cannot load Qwen3.5 | Use Python 3.12 |
| Client timeout | Long answers time out before they finish | An 8,192-token reply takes about 7.5 min on an M1 (measured 454–457 s) |
| Sampling fields | The server rejects the model card's sampling settings | — |
| Power / disk | Battery runs and full disks stop long jobs | — |

`doctor` exits with code 1 if it finds a problem, so it can run in scripts and CI.

## Why v0.2: compute should follow difficulty

In the first 23 questions of the MATH-500 baseline (4B model, 4,096-token cap, M1 Air 8 GB):

- **every wrong answer was a reply cut off at the token limit**, and none was a finished wrong answer;
- **60% of all tokens went to cut-off replies** that produced no answer;
- 4 of the 5 cut-off replies we inspected were still making real progress, not looping.

So on this hardware the bottleneck is the token budget, not the model's ability. v0.2 gives the hard questions more room without spending it on easy ones.

## Strategies

| Strategy | What it does | Based on |
|---|---|---|
| `baseline` | One sample | What everyone does |
| `sc` | Sample up to *n* times and take the majority vote; stop early when the leader can't be overtaken | Self-consistency, arXiv 2203.11171; adaptive stopping, arXiv 2305.11860 |
| `extend` | One sample; a cut-off reply is continued in `--chunk` pieces up to `--max-total` tokens | FullThrottle v0.2 |
| `ft` | Extension on every sample. If the first answer finishes in under `--fast` tokens, accept it. Otherwise vote, stopping once the leader has ≥2 votes and leads by ≥2 | FullThrottle v0.2 |

### Continuation modes

- `--continue-mode user` (default): the partial reply is sent back as an assistant turn, followed by "Continue exactly where you stopped." This works on every server.
- `--continue-mode prefill`: the model keeps writing the same turn (`continue_final_message`). Use it only if `probe-continue` shows your server supports it.

## Server notes

- `--server mlx` (default) → `http://127.0.0.1:8080/v1`
- `--server lmstudio` → `:1234`, `--server ollama` → `:11434`, or pass a full URL
- Some servers ignore sampling fields they don't support (e.g. `presence_penalty`). Record which server you used next to your results.

## Roadmap

1. **Prove it (Python).** Show baseline versus boosted results for 4B models on an 8 GB M1, on GSM8K and then harder benchmarks. Publish the numbers and an article.
2. **Ship it (Rust).** Build a single binary installable with one command (`brew install fullthrottle`), with an optional built-in engine through candle or mistral.rs.
3. **Go deeper (Mojo).** Write custom Apple GPU kernels for the hot path on M1, such as a fused 4-bit dequantize-and-matmul or batched verification for speculative decoding, and benchmark them against MLX. Mojo's Apple Silicon support is new, so this is the experimental frontier of the project.

## Tests

```bash
pip install pytest && python -m pytest -q
```

The tests use a fake server, so no model is needed.

## License

MIT
