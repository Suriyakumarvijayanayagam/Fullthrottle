# FullThrottle

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25205835.svg)](https://doi.org/10.5281/zenodo.25205835)

**Small local models are held back by their settings, not their size. FullThrottle finds the bad settings and fixes them.**

![Bar chart: Qwen3.5 4B got 71.4% of 56 hard MATH questions right with a 4,096-token output limit and 87.5% with an 8,192-token limit](docs/img/accuracy-by-token-limit.png)

At 4,096 tokens every reply that finished was correct; all 16 failures were replies cut off mid-solution.

## Quick start

```bash
brew tap Suriyakumarvijayanayagam/fullthrottle
brew install fullthrottle
fullthrottle --version
```

No Homebrew? See [Install](#install).

## Try the doctor

Start your model in MLX, LM Studio, Ollama or llama.cpp, then run:

```bash
fullthrottle doctor
```

It finds the running server, tests its settings and prints a fix for each problem. Example of what it catches: a
"no-think" mode that kept thinking, using 312 tokens instead of 4.

<!-- TODO: doctor GIF. Record it, save it as docs/img/doctor.gif, then replace this comment with:
![fullthrottle doctor checking a local model](docs/img/doctor.gif)
-->

## What's inside

FullThrottle also **thinks only when a question needs it**, for any local agent.
How it works: [docs/BLUEPRINT.md](docs/BLUEPRINT.md) · Changes: [CHANGELOG.md](CHANGELOG.md)

| Folder | What it is | Status |
|---|---|---|
| `rust/` | **The tool**: one ~3.5 MB binary. `doctor`, `serve`, `ask`, and the new **`proxy`** | 86 tests (53 unit, 33 end-to-end over HTTP and stdio, incl. a fake Ollama, a fake llama-server and an MCP client) |
| `plugin/` | **Claude Code plugin**: MCP tools, a skill and `/fullthrottle:local-doctor` | validated with `claude plugin validate --strict` |
| `directory-plugin/` | Skills-only version for the Claude plugin directory: runs the CLI, no MCP server | validated the same way |
| `python/` | Research harness: benchmarks, recovery, the same Doctor | 43 tests |
| `mojo/` | 4-bit matrix-vector kernel: CPU (verified on M1) and Apple GPU (compiles for M1; needs Xcode to run) | experiment |
| `experiments/smart_think/` | Script comparing never-think, always-think and smart thinking | ready to run |

## New in v0.5: smart thinking for any local agent

```bash
fullthrottle serve --model mlx-community/Qwen3.5-4B-4bit --run     # terminal 1: the model
fullthrottle proxy --upstream mlx --port 8090                      # terminal 2: the proxy
```

Then point your agent's OpenAI base URL at `http://127.0.0.1:8090/v1`. Nothing else changes.

| Agent / library | Setting |
|---|---|
| OpenAI Python SDK | `OpenAI(base_url="http://127.0.0.1:8090/v1", api_key="local")` |
| Most CLI agents | `export OPENAI_BASE_URL=http://127.0.0.1:8090/v1 OPENAI_API_KEY=local` |
| Open WebUI, Continue, others | Add an "OpenAI-compatible" connection with that URL |

**What it does to each request (default: `--router escalate`):**

1. **Try fast:** answer with thinking off and a 1,024-token budget (`--fast-budget`).
2. **If it finishes**, that's the answer. On Qwen3.5 4B a one-number answer took 312 tokens
   with thinking and 4 without.
3. **If it gets cut off**, the question needs more room. `--escalate extend` (default) keeps
   writing the same reply up to 8,192 tokens (`--max-total`); `--escalate think` starts over with
   the chunked thinking path below.

Why not ask the model whether a question is hard? We tried (`--router model`): the 4B model
called 39 of 40 questions "easy", including hard MATH problems. A cut-off is a far better
signal: on 56 hard MATH questions at a fixed limit, every failure was a cut-off reply.

Note: the proxy raises an agent's small `max_tokens` up to `--max-total` for cut-off replies,
because too-small limits are the main trap it exists to fix.

**The thinking path** (`--escalate think`, or `--router model/always`): the model thinks in 512-token chunks until it closes its own think block or reaches `--max-think`, then answers with what's left of `--max-total`.

*Experimental, off by default (`--stable N`):* after each chunk a short probe asks for the
answer so far; when two probes in a row agree, thinking stops and the final answer is
written. A model that finishes thinking on its own is never cut short; `--max-think` caps it.

**Passed through untouched:** tool calls, requests that set thinking themselves
(`enable_thinking`, `reasoning_effort`, `think`), and non-Qwen models (the hard path
writes Qwen's ChatML prompt format directly).

Every response carries a `fullthrottle` field (route, why it stopped, thinking/answer/overhead
tokens, probe answers, seconds), and the proxy logs one line per request. `stream: true`
requests get the full answer as server-sent events once it is ready. `--cache` returns stored
answers for identical repeated requests.

### With Ollama

```bash
ollama pull qwen3.5:4b
fullthrottle doctor --server ollama          # checks Ollama's context size and thinking switch
fullthrottle proxy --upstream ollama --port 8090
```

The proxy detects Ollama and uses its native API: `think: false` for easy questions,
`raw: true` prompts for the thinking chunks, sampling as native `options`, and
`num_ctx = 8192` on every request (`--num-ctx` to change). Ollama's default context is
4,096 tokens for prompt *and* reply, too small for long reasoning; the Doctor warns about it.

### With llama.cpp

```bash
llama-server -m <model.gguf> -c 8192 -np 1
fullthrottle doctor --server llamacpp        # checks the context size and thinking switch
fullthrottle proxy --upstream llamacpp --port 8090
```

`llamacpp` means port 9931, llama-server's default since October 2026, or 8080 if only that port has one
(the older default, shared with MLX). For any other port, pass the URL. FullThrottle recognises
llama-server by its own `/props` endpoint, not by the port. The context can't be set per request, so `-c`
has to cover prompt *and* reply; with more than one slot (`-np`), it may be split between them.

**Status:** tested against fake model servers, not yet measured on a real model. The
evaluation script in `experiments/smart_think/` measures accuracy, tokens and time for all
three modes on the same questions.

## Measured so far (MacBook Air M1, 8 GB, Qwen3.5 4B 4-bit)

- Output limit 4,096 → 8,192 tokens: **71.4% → 87.5%** on 56 hard MATH questions (p = 0.012).
  At 4,096, every reply that finished was correct; all 16 failures were cut off.
- Coding (HumanEval, 40 problems), thinking on, 4,096 → 8,192 tokens: **82.5% → 90.0%**, 3 fixed,
  0 broken (p = 0.25, not significant). At 4,096, 6 of 7 failures were cut off while still thinking;
  3 were still thinking at 8,192. [Report](experiments/coding_budget/REPORT.md)
- "No-think" mode that keeps thinking: 312 tokens instead of 4 on a one-number answer (78x).
- 8 GB GPU memory crash fixed with `--prefill-step-size 512`; `serve` also sets `--prompt-cache-size 0`
  to avoid an mlx-lm 0.32 crash when replies are continued.
- Speculative decoding (Qwen3 4B + 0.6B draft): 1.43x faster on average, 1.6–1.8x on the 2
  maths prompts tested, same answers. Not supported for Qwen3.5 in mlx-lm 0.32.2.
- Mojo CPU kernel: correct, 14.9x faster than naive on one M1 core. MLX's GPU kernel already
  reaches ~70 GB/s, at the M1's memory limit.

## Use it from Claude and other agents (new in v0.8)

`fullthrottle mcp` is a Model Context Protocol server, so Claude Code, Claude Desktop, Cursor and other MCP
clients can use your local model. It has three tools:

| Tool | What it does |
|---|---|
| `local_models` | Lists the model servers running on this computer and their models |
| `ask_local` | Asks the local model with FullThrottle's budget rules (`mode`: auto, fast or think) |
| `local_doctor` | Checks the setup and returns each problem with its fix |

**Claude Code plugin** (tools + a skill + the `/fullthrottle:local-doctor` command):

```bash
claude plugin marketplace add Suriyakumarvijayanayagam/Fullthrottle
claude plugin install fullthrottle@fullthrottle
```

**Any other MCP client:** add `{"mcpServers": {"fullthrottle": {"command": "fullthrottle", "args": ["mcp"]}}}`
to its config. Set `FULLTHROTTLE_SERVER` (for example `ollama`) to pin one server. The MCP server only connects
to model servers on this computer.

The binary must be on your `PATH` (Homebrew, a release download, or `cargo install --path rust`).

## Changes in v0.8

- New `fullthrottle mcp`: an MCP server over stdio with `local_models`, `ask_local` and `local_doctor`.
- New Claude Code plugin in `plugin/`, with a marketplace file at `.claude-plugin/marketplace.json`.
- CI validates the plugin with Claude Code's own validator.
- Fix: the doctor read Ollama's context size before any model was loaded and warned about the 4,096 default by mistake. It now checks after its test requests.

## Changes in v0.7 (launch version)

- **Crash-proof server setup:** `serve` now uses `--prompt-cache-size 0`, which avoids mlx-lm 0.32's
  "Sequence has an empty prompt" crash when the proxy continues a cut-off reply. Every setting it adds is
  printed with the reason. `--prompt-cache N` turns the cache back on.
- **Clear errors:** when the model server is down, crashed or slow, the proxy's 502 says what happened and
  the command that fixes it, instead of a raw HTTP error. The proxy also finds the model if the server
  starts after the proxy.
- **One retry:** a connection error or HTTP 5xx from the model server is retried once after 1 s
  (`FULLTHROTTLE_RETRY_MS`). Client errors (4xx) are not retried.
- **`doctor --share`:** prints an anonymous Markdown result card (home folder shown as `~`) to paste into
  the community results form.
- **`serve --draft-model` (experimental):** passes a small draft model to mlx-lm for speculative decoding
  (`--num-draft-tokens N`). Skipped for Qwen3.5 with a note, because mlx-lm 0.32 doesn't support it there.
- **Releases:** GitHub Actions run the tests on Linux and macOS; tagging `v*` builds binaries for macOS
  arm64 and Linux. The Homebrew formula lives in the tap
  [homebrew-fullthrottle](https://github.com/Suriyakumarvijayanayagam/homebrew-fullthrottle).

## Changes in v0.6.1

- Fix: the proxy reported every reply as finished. Replies that run out of tokens now return `finish_reason: "length"` (and `cut_off: true`), so clients and benchmarks see them.
- The probe-agreement stop is now off by default (`--stable 0`). In the v0.5 evaluation, the agreeing probes were wrong in 30 of 30 stops.
- After thinking, the answer may use the rest of `--max-total` instead of a fixed 2,048 tokens.

## Changes in v0.6

- New default router `escalate`: answer fast without thinking, give more room only if the reply is cut off (`--escalate extend|think`, `--fast-budget`, `--max-total`). The model-rated router stays available as `--router model`.
- `experiments/smart_think/run_eval_v06.sh` measures both escalation modes on the same questions.

## Changes in v0.5.1

- Native Ollama backend for the proxy, `doctor` and `ask`, with a new Ollama context-size check.

## Other changes in v0.5

- Rust reports Apple Silicon as `arm64`, like Python and macOS.
- `serve --run` refuses to launch a Python without mlx-lm and says how to fix it.
- Python package version matches the release.

## Install

```bash
brew install Suriyakumarvijayanayagam/fullthrottle/fullthrottle
```

Or download a binary for macOS arm64 or Linux x86_64 from the
[Releases page](https://github.com/Suriyakumarvijayanayagam/Fullthrottle/releases), or build it with
`cargo install --path rust`.

## Build

```bash
cd rust && cargo build --release      # binary at rust/target/release/fullthrottle
```

## Cite

Suriya Kumar Vijayanayagam. *Small Local Models Are Under-Budgeted, Not Weak: A Harness for 4B Reasoning
Models on an 8 GB Laptop.* 2026. Paper (preprint): [doi:10.5281/zenodo.25227557](https://doi.org/10.5281/zenodo.25227557).
Software and data: [doi:10.5281/zenodo.25205835](https://doi.org/10.5281/zenodo.25205835).
See also [`CITATION.cff`](CITATION.cff).
