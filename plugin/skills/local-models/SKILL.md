---
name: local-models
description: Use the small language model running on the user's own computer (MLX, LM Studio, Ollama or llama.cpp) through the FullThrottle tools. Use when the user asks for a local, offline or private answer, wants to compare your answer with their local model, or asks which local models they have.
---

The FullThrottle MCP server gives you three tools for the model on the user's computer:

- `local_models`: lists the running model servers (MLX :8080, LM Studio :1234, Ollama :11434, llama.cpp :9931 or :8080) and their models.
- `ask_local`: asks the local model. `mode` is `auto` (default: answer fast, give more room only if cut off), `fast` (never think) or `think` (always think). `max_total` caps the tokens it may write (default 8,192).
- `local_doctor`: checks the setup and returns fixes.

How to use them well:

1. Use `ask_local` only when the user wants the local model's answer. You are faster and stronger, so don't route your own work through it.
2. Tell the user before a hard question: on a small laptop a long reasoning reply can take several minutes. For quick checks use `mode: "fast"`.
3. Show the local model's answer as its answer, not yours. The line after `---` says the route and token use; mention it if the user cares about speed.
4. If a reply says it was cut off, offer to retry with a larger `max_total`.
5. If a tool says no server was found, tell the user how to start one: `fullthrottle serve --model mlx-community/Qwen3.5-4B-4bit --run` for MLX, open the Ollama app, or `llama-server -m <model.gguf> -c 8192 -np 1` for llama.cpp.
6. If the local model seems slow, weak or wrong, suggest running `local_doctor`.
7. Leave `server` unset, or use `mlx`, `lmstudio`, `ollama`, `llamacpp` or a localhost URL. The tools refuse servers on other computers.
