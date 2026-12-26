# Changelog

All notable changes to FullThrottle. Versions before v0.8.0 were developed privately and are recorded here
for history; v0.8.0 is the first public release.

## v0.9.0 — 2026-12-26

- New backend: llama.cpp's `llama-server`, as `llamacpp` in `doctor`, `proxy`, `ask` and `mcp`. It is recognised by its
  `/props` endpoint, so it is told apart from MLX on port 8080. `llamacpp` means port 9931 (llama-server's default since
  October 2026), or 8080 if only that port has one.
- Doctor: checks llama-server's context size per request, says when it is still loading its model, and names the flags
  that fix an ignored thinking switch.
- A reply that fills llama-server's context is returned as cut off instead of being lost to an error.
- New experiment, `experiments/coding_budget/`: on 40 HumanEval problems with thinking on, raising the output limit from
  4,096 to 8,192 tokens took pass@1 from 82.5% to 90.0% (3 fixed, 0 broken; p = 0.25, not significant). At 4,096, 6 of
  7 failures were cut off while still thinking. Pre-registration, report and all replies are included.
- Paper landing page for Google Scholar at https://suriyakumarvijayanayagam.github.io/Fullthrottle/, deployed by GitHub
  Pages from `docs/site/`.

## v0.8.5 — 2026-12-15

- `fullthrottle ask --raw` prints the model's whole reply, with thinking removed, instead of the number in it. It sends
  the question without the benchmark's "end with Answer: <number>" prompt, and works with `--strategy baseline` or
  `extend`. Without `--raw`, `ask` is unchanged.
- Doctor: for Ollama, the thinking-switch fix now says `"think": false`; it used to suggest `chat_template_kwargs`.
- MCP `local_models` says when `FULLTHROTTLE_SERVER` or the `server` argument limited the check to one server.
- New skills-only plugin for the Claude directory in `directory-plugin/`; its `local-models` skill uses `ask --raw`, so
  it can show written answers.

## v0.8.4 — 2026-12-15

- `fullthrottle mcp` only connects to this computer: a server URL that isn't on `localhost`, `127.0.0.1` or `[::1]`
  (from a tool call or `FULLTHROTTLE_SERVER`) is refused with a clear error. The CLI and the proxy still accept any URL.
- The `local_doctor` MCP tool no longer has `probe`, so the MCP server downloads nothing. `fullthrottle doctor --probe N`
  is unchanged.
- Plugin: requirements, example prompts, troubleshooting, test steps and a privacy policy (`plugin/PRIVACY.md`).

## v0.8.3 — 2026-12-14

- First release archived on Zenodo (no code changes).

## v0.8.2 — 2026-12-14

- The Homebrew tap (Suriyakumarvijayanayagam/homebrew-fullthrottle) is the only formula, installing prebuilt binaries.

## v0.8.1 — 2026-12-14

- CI and release workflows use `macos-latest`; GitHub would not start `macos-14` runners for this account.
- Added `CHANGELOG.md` and `docs/BLUEPRINT.md` (architecture, request flow, components, results, limits).

## v0.8.0 — 2026-12-14 (first public release)

- `fullthrottle mcp`: a Model Context Protocol server over stdio with `local_models`, `ask_local` and `local_doctor`.
- Claude Code plugin in `plugin/` (MCP server, `local-models` skill, `/fullthrottle:local-doctor`), marketplace file at `.claude-plugin/marketplace.json`.
- CI validates the plugin with `claude plugin validate --strict`.
- Fix: the doctor read Ollama's context before any model was loaded and warned about the 4,096 default by mistake.
- Paper, raw experiment data and reports included in `docs/` and `experiments/`.

## v0.7

- `serve` sets `--prompt-cache-size 0`, avoiding mlx-lm 0.32's "Sequence has an empty prompt" crash when replies are continued; each added flag is printed with its reason.
- Clear proxy errors (server down, crashed, slow) with the command that fixes them; the proxy re-queries models if the server starts later.
- One retry on connection errors and HTTP 5xx.
- `doctor --share`: an anonymous result card for the community results form.
- `serve --draft-model` (experimental speculative decoding; skipped for Qwen3.5).
- GitHub Actions CI and release builds; Homebrew formula.

## v0.6.1

- Cut-off replies return `finish_reason: "length"` and `cut_off: true`.
- Probe-agreement stop off by default (`--stable 0`).
- After thinking, the answer may use the rest of `--max-total`.

## v0.6

- Default router `escalate`: answer fast without thinking, give more room only if cut off (`--escalate extend|think`).

## v0.5.1

- Native Ollama backend for the proxy, `doctor` and `ask`; Ollama context check.

## v0.5

- `proxy`: an OpenAI-compatible server with smart thinking, answer cache and streaming.

## v0.4.1

- The doctor checks the Python that actually runs MLX; an old system Python is a warning.

## v0.4

- Rust port (doctor, serve, ask); first Mojo 4-bit kernel.

## v0.3

- Doctor and serve (Python).

## v0.2

- Budget extension and recovery of cut-off replies.

## v0.1

- Benchmark harness, baseline and self-consistency.
