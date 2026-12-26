# FullThrottle plugin for Claude Code (skills only)

Lets Claude use and check the small language model on your own computer.

## Requirements

1. **Claude Code**, on macOS (Apple Silicon) or Linux (x86_64). The plugin runs terminal commands, so it doesn't work in
   Claude chat.
2. **The `fullthrottle` command**, version 0.8.5 or newer. The plugin doesn't include or install it:

   ```bash
   brew install Suriyakumarvijayanayagam/fullthrottle/fullthrottle
   ```

   Or download it from the [Releases page](https://github.com/Suriyakumarvijayanayagam/Fullthrottle/releases).
3. **A local model server**, either one:
   - Ollama: open the Ollama app, with a model pulled (`ollama pull qwen3:1.7b`)
   - MLX (Apple Silicon): `fullthrottle serve --model mlx-community/Qwen3.5-4B-4bit --run`

It needs no account or API key.

## What it runs

The plugin is two skills: instructions for Claude, with no scripts, hooks or MCP server. Claude runs these commands with
its Bash tool, and Claude Code asks for your permission first unless you have already allowed them:

| Skill | Command | What it does |
|---|---|---|
| `/fullthrottle:local-doctor` | `fullthrottle doctor` | Reads your chip, memory, free disk, power state, Python and mlx-lm setup and model server settings, and sends the model a few short test questions. Changes nothing. |
| `local-models` | `fullthrottle doctor` | Finds your model server and model |
| `local-models` | `fullthrottle ask '<question>' --server <mlx, ollama, lmstudio or llamacpp> --raw` | Sends your question to the local model and prints its reply |
| `local-models` | `ollama list` | Lists your Ollama models, if you ask for all of them |

These commands talk only to the model server on your computer (`127.0.0.1`, ports 8080, 1234 and 11434) and download
nothing.

## Example prompts

- "Which local model do I have running?"
- "Ask my local model: what is 17 * 23? Quick answer."
- "Explain a hash map in two sentences using my local model."
- "Ask my local model: a train travels at 60 km/h for 2.5 hours. How many km does it go? Then check its answer."
- `/fullthrottle:local-doctor ollama`

## How to test

1. Install the command: `brew install Suriyakumarvijayanayagam/fullthrottle/fullthrottle`
2. Open the Ollama app and get a small model (about 1.4 GB): `ollama pull qwen3:1.7b`
3. Check that the command works: `fullthrottle doctor --server ollama` should show `model qwen3:1.7b`.
4. Start Claude Code with the plugin, try the [example prompts](#example-prompts), and allow the `fullthrottle` commands
   when asked. The two maths questions should return 391 and 150.

## Troubleshooting

- **`command not found: fullthrottle`:** install it (see [Requirements](#requirements)), then open a new terminal and
  restart Claude Code.
- **No server found:** open the Ollama app, or start MLX with the `serve` command above.
- **"no server/model at http://127.0.0.1:8080/v1":** the question went to MLX, the default. Tell Claude which server you
  use, for example "use Ollama".
- **Hard questions are slow:** they can take several minutes on a small laptop. Ask for a quick answer, use a smaller
  model, or plug in the charger.
- **`unexpected argument '--raw'`:** your `fullthrottle` is older than 0.8.5. Run `brew update && brew upgrade fullthrottle`.
- **"the reply was cut off":** with MLX or LM Studio, ask Claude to try again with more room (`--max-total`). With Ollama,
  the prompt and reply share an 8,192-token limit, so ask a smaller question.

## Privacy

- **No data collected.** The plugin has no telemetry, analytics, accounts or API keys. Nothing is sent to its author.
- **No data stored.** The plugin and the `fullthrottle` commands it runs don't save your prompts, the answers or your files.
- **No logging of conversations.**
- **Prompts go only to your local model server.** The plugin's instructions tell Claude to use only servers on
  `localhost`, `127.0.0.1` or `[::1]`. The `fullthrottle` command itself can accept other addresses if you run it
  yourself, and Claude Code shows you each command before it runs unless you have allowed it already.

Two things outside the plugin handle the same text:

- **Claude:** the command and the local model's answer are part of your Claude conversation, which Anthropic's privacy
  policy covers.
- **Your model server** (MLX, LM Studio, Ollama or llama.cpp) may keep its own logs. Ollama's cloud models (names ending in
  `cloud`) run on Ollama's servers, so choose a downloaded model to keep prompts on your computer.

Full policy: [PRIVACY.md](PRIVACY.md).

## Support

Open an issue at <https://github.com/Suriyakumarvijayanayagam/Fullthrottle/issues>. License: [MIT](LICENSE).
