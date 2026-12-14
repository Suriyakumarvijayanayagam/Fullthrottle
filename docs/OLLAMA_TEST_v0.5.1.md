# Ollama test (v0.5.1): stopped before loading the model

Date: 2026-12-13. MacBook Air M1, 8 GB, AC power.

## Done

- Unzipped `~/Downloads/fullthrottle-v0.5.1.zip` (sha1 8d8de5bf…) to `~/projects/fullthrottle-v0.5.1`.
- `cargo test`: **47/47 pass** (33 unit + 6 + 2 + 6 end-to-end). `cargo build --release`: OK.
- Disk before pull: 38 GB free (limit 35 GB).
- Started `ollama serve` (Ollama 0.40.21), `ollama pull qwen3.5:4b`: success.

## Why it stopped

`qwen3.5:4b` in Ollama is **4.0 GB** (4.5B parameters, `nvfp4` quantization, includes vision).
The standing rule for this Mac is "never load anything larger than ~3 GB", so the model was
**not loaded**: steps a) `doctor --server ollama` and b) the three proxy requests were not run.
(The MLX model used so far, `mlx-community/Qwen3.5-4B-4bit`, is about 2.9 GB.)

Other facts from `ollama show qwen3.5:4b`: thinking capability with levels false/true,
default **true**; tools; context length 262,144.

Disk after pull: 34 GB free.

## State left

- `ollama serve` stopped; no model loaded (`ollama ps` empty); ports 11434, 8080, 8090 closed.
- The pulled model stays on disk (4.0 GB). Remove with `ollama rm qwen3.5:4b` if not needed.
- No code or settings changed.

## Options

1. Allow a one-off 4 GB load and run a) and b) as planned (watch memory; 8 GB Mac, 5.7 GB GPU limit).
2. Use a smaller Ollama tag that fits ~3 GB (needs a choice of tag).
3. Skip Ollama; the MLX path is already measured.
