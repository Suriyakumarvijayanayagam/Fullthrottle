# FullThrottle blueprint

How FullThrottle works, what it measured, and what is left. Everything was measured on one MacBook Air M1
with 8 GB of memory, running Qwen3.5 4B at 4-bit (mlx-lm 0.32.2), unless noted. The paper
([`docs/fullthrottle-paper.pdf`](fullthrottle-paper.pdf)) has the full method and per-question data.

## Overview

FullThrottle is an open-source tool and a set of measurements showing that small local language models are
held back by their settings, not their size.

**Headline results**

- **Proven (56 questions, exact McNemar p = 0.012):** raising the output limit from 4,096 to 8,192 tokens took
  hard-maths accuracy from 71.4% to 87.5%. At 4,096 tokens every reply that finished was correct; all 16
  failures were replies cut off mid-solution. Continuing only the cut-off replies fixed 9 and broke none
  (p = 0.004), tying the larger limit.
- **Shown, not yet significant (20 questions):** the escalate router (answer fast without thinking, give more
  room only when a reply is cut off) scored 85% on hard maths with extend and 80% with think, against 70% for
  never-thinking and 60% for always-thinking (cut-offs scored wrong). Extend broke no question that
  never-thinking solved (3 fixed, p = 0.25).
- **Setup traps, measured:** a "no-think" mode that kept thinking (312 tokens instead of 4), an 8 GB GPU memory
  crash, an mlx-lm crash when continuing a cached reply, the wrong Python (3.9 only gets mlx-lm 0.29.1, which
  can't load Qwen3.5), Ollama's 4,096-token default context, and client timeouts (an 8,192-token reply takes
  454–457 s).
- **Speed:** speculative decoding gave 1.43x on Qwen3 with the same answers; MLX's 4-bit kernel already runs at
  the M1's memory limit (~70 GB/s).

**What it ships as:** one Rust binary with five commands. `doctor` finds the traps, `serve` starts a
memory-safe MLX server, `proxy` gives any OpenAI-compatible agent the escalate router, `ask` answers one
question with a chosen strategy, and `mcp` exposes local models to Claude and other MCP clients. A Claude Code
plugin bundles the MCP server with a skill and a `/fullthrottle:local-doctor` command. Works with MLX,
LM Studio, Ollama and llama.cpp.

## Architecture

```mermaid
flowchart LR
  A["Agents and apps<br/>(OpenAI SDK, CLI agents, Open WebUI)"] --> P
  C["MCP clients<br/>(Claude Code plugin, Claude Desktop)"] --> M
  U["User at a terminal"] --> D
  subgraph FT["FullThrottle (one Rust binary)"]
    P["proxy<br/>escalate router, retry, cut-off reporting"]
    M["mcp<br/>local_models, ask_local, local_doctor"]
    D["doctor, serve, ask"]
    B["Backend picker<br/>OpenAI API or Ollama native API"]
    P --> B
    M --> B
    D --> B
  end
  B --> X["mlx_lm.server :8080"]
  B --> L["LM Studio :1234"]
  B --> O["Ollama :11434"]
  B --> G["llama-server :9931 or :8080"]
```

The binary uses Ollama's native API where it needs control the OpenAI one lacks (the thinking switch, raw
prompts, context size). The Python research harness and the Mojo kernels sit outside the request path.

## How a request flows

```mermaid
flowchart LR
  R["Agent request"] --> Q{"Tools, own thinking<br/>setting, or non-Qwen?"}
  Q -- yes --> F["Forward unchanged"]
  Q -- no --> T["Answer without thinking<br/>1,024 tokens"]
  T --> C{"Cut off?"}
  C -- no --> A["Return answer"]
  C -- yes --> E["extend: keep writing to 8,192 tokens<br/>or think: think in 512-token chunks, then answer"]
  E --> A
```

A cut-off is the signal that a question is hard. Easy questions cost one fast call; only replies that run out
of room get more budget. On Qwen models the fast attempt and the extension use raw ChatML prompts, so the
extension continues the exact same text. Every response carries a `fullthrottle` field (route, why it
stopped, token counts, time), and cut-offs are reported as `finish_reason: "length"`.

## Components

**Rust tool (`rust/src/`)**

| Module | What it does |
|---|---|
| `main.rs` | Command line: doctor, serve, proxy, ask, mcp |
| `client.rs` | OpenAI-compatible client: chat and raw completions, one retry on transient errors, strips thinking |
| `ollama.rs` | Native Ollama backend: think switch, `raw: true` prompts, sampling as options, `num_ctx` = 8,192; picks the backend for a server |
| `llamacpp.rs` | Recognises llama-server, sees that it's still loading, reads its context size; requests use `client.rs` |
| `smart.rs` | Routers (escalate, model, always, never), extend and think escalations, ChatML prompts, probe stop, answer cache |
| `proxy.rs` | OpenAI-compatible server: routing, pass-through, server-sent events, clear errors |
| `mcp.rs` | MCP server over stdio: `local_models`, `ask_local`, `local_doctor`; local servers only |
| `doctor.rs` | System, server, thinking, sampling, Ollama- and llama.cpp-context and budget-probe checks; memory-safe serve command; `--share` card |
| `strategies.rs`, `extend.rs` | `ask` strategies (baseline, self-consistency, budget extension, adaptive voting); continuing cut-off replies |
| `answer.rs`, `dataset.rs`, `presets.rs` | Answer extraction, MATH-500 integer loader, model-card sampling presets |

**Python harness (`python/fullthrottle/`):** `bench.py` (fixed seeds, per-question checkpoints, raw replies),
`recover.py` (continues cut-off replies from a results file), `strategies.py`, `extend.py`, and the original
`doctor.py`.

**Mojo (`mojo/`):** `q4_matvec.mojo` (CPU kernel, verified against a Float64 reference),
`gpu/gpu_q4_matvec.mojo` (compiles for the M1, not run: needs Xcode's Metal toolchain), `gpu/mlx_compare.py`.

**Plugin (`plugin/`):** `.claude-plugin/plugin.json`, `.mcp.json`, skills `local-models` and `local-doctor`;
the marketplace file is `.claude-plugin/marketplace.json` at the repo root.

## Doctor: traps and fixes

The doctor exits with code 1 only on a real problem, so it can run in scripts.

| Check | Trap it catches | Measured effect | Fix it suggests |
|---|---|---|---|
| Output budget (`--probe N`) | Hard questions cut off at the token limit | 71.4% → 87.5% at 4k → 8k | Raise the limit, or use the proxy |
| Thinking switch | "No-think" still thinking, or a server that ignores the switch | 312 → 4 tokens (MLX); 598 → 4 (Ollama) | `enable_thinking: false` (MLX) or `think: false` (Ollama) |
| Ollama context | 4,096-token default covers prompt and reply | Long replies overflow it | `OLLAMA_CONTEXT_LENGTH=8192`, or the proxy's `num_ctx` |
| llama.cpp context | A small `-c`, or one split between slots | Not measured | `-c 8192 -np 1` |
| Memory / serve | Metal "Insufficient Memory" on 8 GB with no memory warning | Server died mid-run | `--prefill-step-size 512`; `serve` also sets `--prompt-cache-size 0` |
| Python / mlx-lm | Python 3.9 only gets mlx-lm 0.29.1 | Qwen3.5 fails to load | A Python 3.12 venv; `--python` or `FULLTHROTTLE_PYTHON` |
| Client timeout | Long answers time out before finishing | 8,192 tokens took 454–457 s | A timeout above about 11 minutes |
| Sampling fields | Server rejects the model card's settings | — | Remove unsupported fields |
| Power, disk | Battery or a full disk stops long runs | — | Plug in; keep 30 GB+ free |

## Experiments

Rules (questions, seed, limits, tie-breaks) were fixed before each run, and every reply's full text is saved
in `experiments/`.

| Experiment | Questions | Result | Status |
|---|---|---|---|
| Output limit 4k vs 8k | 56 MATH | 71.4% → 87.5%, 10 fixed, 1 broken (p = 0.012) | **Proven** |
| Continue cut-off replies vs 4k | 56 MATH | 9 fixed, 0 broken (p = 0.004); ties 8k at 49/56 | **Proven**, ties 8k |
| Failures at 4k | 56 MATH | 16 of 16 were cut-offs; 40 of 40 finished replies correct | Key finding |
| Coding, output limit 4k vs 8k | 40 HumanEval | 82.5% → 90.0%, 3 fixed, 0 broken (p = 0.25); 3 still thinking at 8k ([report](../experiments/coding_budget/REPORT.md)) | Same direction, not significant |
| Coding failures at 4k | 40 HumanEval | 6 of 7 were cut off while still thinking; 1 finished but wrong | Mostly matches MATH (16 of 16) |
| Escalate, extend | 20 GSM8K + 20 MATH | GSM8K 90%; MATH 85% (never 70%), 3 fixed, 0 broken (p = 0.25) | Shown |
| Escalate, think | 20 GSM8K + 20 MATH | GSM8K 100%; MATH 80%; vs extend 1 fixed, 2 broken at 1.8x the tokens | Shown; thinking cap wastes budget |
| Always-think | 20 + 20 | GSM8K 95% in 47 min; MATH 60% with cut-offs scored wrong | No gain |
| Model-rated router | 20 + 20 | 39 of 40 called "easy" | Failed |
| Probe-agreement stop | 30 stops | 0 of 30 stopped on the right answer | Failed |
| Self-consistency (5 votes) | 20 GSM8K | 95% → 95% at 3.5x the cost | No gain |
| Thinking switch | 1 prompt | 312 → 4 tokens (earlier: 1,160 → 142) | Trap found |
| Ollama integration | qwen3:1.7b | Fast path 0.4 s; hard question escalated | Works |
| MCP tools via Claude Code | qwen3:1.7b | 17 × 23 = 391 in 7.3 s; doctor ran | Works |
| Speculative decoding, Qwen3 4B + 0.6B | 5 prompts | 1.43x mean, 1.6–1.8x on maths; same answers | Works |
| Speculative decoding, Qwen3.5 | 5 prompts | Refused: recurrent cache can't roll back | Not supported |
| Mojo CPU kernel | 9,728 × 2,560 | Correct; 14.9x faster than naive on one core (7.2 GB/s) | Works |
| MLX 4-bit kernel | Same matrix | ~70 GB/s, at the M1's memory limit | Reference |

## What failed and why

The clever ideas failed; the simple one that survived is why the result is believable.

- **Asking the model how hard a question is.** The 4B model called 39 of 40 questions easy, including every
  level-5 problem. A cut-off is a far better signal.
- **Stopping thinking when two probes agree.** The probes agreed on intermediate values or restated text,
  never the right answer (0 of 30); the model then kept reasoning inside its answer until it was cut off.
- **Always thinking.** 2.4x the tokens on hard maths for lower accuracy; 4.9x the time on easy questions.
- **Capping the thinking phase.** Half the budget for thinking and half for answering left no room to finish
  on long problems.
- **Chunked continuation as a method of its own.** It tied a plain larger limit: the gain is the budget.
- **Voting on easy questions.** GSM8K at 95% leaves no room to improve.
- **Beating MLX with Mojo.** MLX already reads weights at the memory limit, so a faster kernel can at best tie.

## Known limits

- **Small samples.** The 56-question results are significant; the escalate results rest on 20 questions per
  dataset and are not.
- **One machine, two model families** (Qwen3.5, Qwen3). The community results form (`doctor --share`) exists
  to widen this.
- **Qwen only on the smart paths.** Other models pass through unchanged.
- **Streaming arrives at the end.** `stream: true` gets the whole answer as server-sent events once ready.
- **mlx-lm 0.32 crash** when continuing a cached reply; `serve` avoids it with `--prompt-cache-size 0`. Details in
  [`MLX_BUG.md`](MLX_BUG.md).
- **Speculative decoding** is available as `serve --draft-model` (experimental) and unsupported for Qwen3.5.
- **Mojo GPU kernel** untested until Xcode's Metal toolchain is installed (about 10–15 GB of disk).
- **macOS CI**: GitHub's macOS runners were unavailable for this account at launch; Mac binaries may be built
  locally.

## Versions

| Version | What it added | Tests |
|---|---|---|
| v0.9.0 | llama.cpp backend; coding budget experiment; Scholar landing page | 86 Rust |
| v0.8.5 | `ask --raw` for whole replies; Ollama thinking fix; skills-only directory plugin | 75 Rust |
| v0.8.4 | MCP server only connects to this computer; no downloads from MCP tools | 71 Rust |
| v0.8 | MCP server, Claude Code plugin; Ollama context check after test requests | 67 Rust |
| v0.7 | Crash-proof serve, clear errors, one retry, `doctor --share`, CI, Homebrew formula, `serve --draft-model` | 61 Rust |
| v0.6.1 | Cut-offs reported as `length`; probe stop off by default; full budget for answers after thinking | 56 Rust |
| v0.6 | Escalate router (default), extend and think escalations | 53 Rust |
| v0.5.1 | Native Ollama backend, Ollama context check | 47 Rust |
| v0.5 | Proxy with model-rated routing, cache, streaming | 43 Rust |
| v0.4.1 | Doctor checks the Python that runs MLX | 26 Rust |
| v0.4 | Rust port; first Mojo kernel | 25 Rust |
| v0.3 | Doctor and serve | 43 Python |
| v0.2 | Budget extension, recover | 31 Python |
| v0.1 | Benchmark harness, baseline and self-consistency | 10 Python |

## Path to completion

- [x] Validation runs complete; results in the paper and `experiments/smart_think/FINAL_REPORT.md`.
- [x] v0.7 tool polish and v0.8 MCP server + Claude Code plugin, verified on the M1.
- [x] Paper written (12 pages, 4 figures, 7 appendices).
- [x] Public repo with raw data; v0.8.0 tagged.
- [x] Mac binary in the release (GitHub macOS runner, or built locally).
- [x] Zenodo DOI: 10.5281/zenodo.25205835 (on the paper's title page).
- [x] Homebrew tap with the release checksum.
- [ ] mlx-lm bug report from `MLX_BUG.md`.
- [ ] Ollama "Community Integrations" PR; MLX contribution.
- [ ] Article update; launch posts (Medium, r/LocalLLaMA, r/ollama, Show HN, LinkedIn).
- [ ] arXiv endorsement; Google Scholar.
- [ ] Community doctor results for a version 2 on more machines.
