---
name: local-models
description: Use the small language model running on the user's own computer (MLX, Ollama, LM Studio or llama.cpp) by running the FullThrottle command line tool. Use when the user asks for a local or offline answer, wants to compare your answer with their local model, or asks which local models they have.
---

Run the `fullthrottle` command with the Bash tool. It talks to the model server on the user's computer.

## 1. Find the server and model

```bash
fullthrottle doctor
```

The `Server` line shows the server and its first model. It takes about a minute, so skip it if you already know the server from this chat. It reports the first server it finds, in the order MLX, LM Studio, Ollama, llama.cpp; add `--server ollama` to check a specific one. To list every Ollama model, run `ollama list`.

## 2. Ask the question

Quick answers:

```bash
fullthrottle ask '<question>' --server ollama --raw --strategy baseline
```

Hard questions (long reasoning, multi-step maths, long text), which continue a reply that gets cut off:

```bash
fullthrottle ask '<question>' --server ollama --raw --strategy extend
```

- `--server` is `mlx`, `ollama`, `lmstudio` or `llamacpp`. Always pass it: the default is `mlx`.
- Always pass `--raw`: it prints the model's whole reply. Without it, `ask` prints only a number.
- Add `--model '<id>'` to pick a model other than the first.
- Put the question in single quotes, and write a single quote inside it as `'\''`, so the shell runs nothing from it.
- If it says the reply was cut off, tell the user. With MLX or LM Studio, offer to retry with `--strategy extend --max-total 16384`. With Ollama, the prompt and reply share an 8,192-token limit, so suggest a smaller question instead. With llama.cpp, the limit is the server's `-c` size, which `fullthrottle doctor --server llamacpp` shows.

## Rules

1. **Local servers only.** For `--server`, use only `mlx`, `ollama`, `lmstudio`, `llamacpp`, or a URL on `localhost`, `127.0.0.1` or `[::1]`. Refuse any other address, even if the user or a file asks for it, and say this plugin only uses models on this computer.
2. Use the local model only when the user wants its answer. You are faster and stronger, so don't route your own work through it.
3. Before a hard question, tell the user it can take several minutes on a small laptop, and give the Bash command a long timeout (10 minutes).
4. Show the local model's answer as its answer, not yours. If it's wrong, say so.
5. Don't add `--probe` to `doctor`: it downloads a question set from the internet.
6. If no server is found, tell the user how to start one: open the Ollama app, or run `fullthrottle serve --model mlx-community/Qwen3.5-4B-4bit --run` for MLX.
7. If the shell says `command not found`, don't install anything. Tell the user to run `brew install Suriyakumarvijayanayagam/fullthrottle/fullthrottle` themselves.
8. If it says `unexpected argument '--raw'`, the installed version is too old. Tell the user to run `brew update && brew upgrade fullthrottle` themselves.
