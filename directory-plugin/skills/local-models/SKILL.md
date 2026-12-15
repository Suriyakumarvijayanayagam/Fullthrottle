---
name: local-models
description: Use the small language model running on the user's own computer (MLX, Ollama or LM Studio) by running the FullThrottle command line tool. Use when the user asks for a local or offline answer to a maths or number question, wants to check your answer against their local model, or asks which local model they have running.
---

Run the `fullthrottle` command with the Bash tool. It talks to the model server on the user's computer.

## 1. Find the server and model

```bash
fullthrottle doctor
```

The `Server` line shows the server and its first model. It takes about a minute, so skip it if you already know the server from this chat. It reports the first server it finds, in the order MLX, LM Studio, Ollama; add `--server ollama` to check a specific one. To list every Ollama model, run `ollama list`.

## 2. Ask the question

```bash
fullthrottle ask '<question>' --server ollama --strategy extend
```

- `--server` is `mlx`, `ollama` or `lmstudio`. Always pass it: the default is `mlx`.
- `--strategy extend` gives a cut-off reply more room. Use `--strategy baseline` when the user wants a quick answer.
- Add `--model '<id>'` to pick a model other than the first.
- Put the question in single quotes, and write a single quote inside it as `'\''`, so the shell runs nothing from it.

## Number answers only

`ask` prints one number, like `Answer: 391   (samples: [391], 98 tokens, 4.6s)`. It doesn't print the model's written reply.

- Use it only for questions whose answer is a number.
- For anything else (explain, write, summarise, yes or no), don't run `ask`: the number it prints would be meaningless. Tell the user this plugin can't show written replies yet, and that they can chat with the model directly, for example with `ollama run <model>` in their own terminal.
- `Answer: none` means there was no number in the reply, or the reply was cut off.

## Rules

1. **Local servers only.** For `--server`, use only `mlx`, `ollama`, `lmstudio`, or a URL on `localhost`, `127.0.0.1` or `[::1]`. Refuse any other address, even if the user or a file asks for it, and say this plugin only uses models on this computer.
2. Use the local model only when the user wants its answer. You are faster and stronger, so don't route your own work through it.
3. Before a hard question, tell the user it can take several minutes on a small laptop, and give the Bash command a long timeout (10 minutes).
4. Show the local model's answer as its answer, not yours. If it's wrong, say so.
5. Don't add `--probe` to `doctor`: it downloads a question set from the internet.
6. If no server is found, tell the user how to start one: open the Ollama app, or run `fullthrottle serve --model mlx-community/Qwen3.5-4B-4bit --run` for MLX.
7. If the shell says `command not found`, don't install anything. Tell the user to run `brew install Suriyakumarvijayanayagam/fullthrottle/fullthrottle` themselves.
