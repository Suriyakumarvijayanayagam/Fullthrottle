# FullThrottle plugin for Claude Code

Lets Claude use and check the small language model on your own computer.

## Requirements

The plugin contains no binary. Install these two things yourself first:

1. **The `fullthrottle` binary on your `PATH`** version 0.9.0 or newer (macOS arm64 or Linux x86_64):

   ```bash
   brew install Suriyakumarvijayanayagam/fullthrottle/fullthrottle
   ```

   Or download it from the [Releases page](https://github.com/Suriyakumarvijayanayagam/Fullthrottle/releases).

2. **A local model server**, either one:
   - MLX (Apple Silicon): `fullthrottle serve --model mlx-community/Qwen3.5-4B-4bit --run`
   - Ollama: open the Ollama app, with a model pulled (`ollama pull qwen3.5:4b`)

**The plugin only talks to local model servers on `127.0.0.1`** (ports 8080, 1234, 11434 and 9931, or another local port
you set). It needs no account or API key.

## What you get

- **Tools** (MCP server `fullthrottle`): `local_models`, `ask_local`, `local_doctor`
- **Skill** `local-models`: Claude uses the tools when you ask for a local or offline answer
- **Command** `/fullthrottle:local-doctor [server] [model]`: checks your setup and explains the fixes

## Network

The plugin starts one program, `fullthrottle mcp`, which talks to Claude Code over stdin and stdout and to your model
server on this computer. It downloads nothing. A server URL on any other computer is refused.

`local_doctor` reads your chip, memory, free disk, power state, Python and mlx-lm setup, and model server settings. It
sends the model server a few short test questions, reports the results to Claude, and changes no settings.

## Install

```bash
claude plugin marketplace add Suriyakumarvijayanayagam/Fullthrottle
claude plugin install fullthrottle@fullthrottle
```

Try it without installing: `claude --plugin-dir ./plugin`. Run `/mcp` to see `plugin:fullthrottle:fullthrottle` connected.

Set `FULLTHROTTLE_SERVER` (for example `ollama` or `http://127.0.0.1:8080/v1`) to pin one server.

## Other MCP clients

Any MCP client can run the same server. For Claude Desktop, Cursor and others, add:

```json
{ "mcpServers": { "fullthrottle": { "command": "fullthrottle", "args": ["mcp"] } } }
```

## Example prompts

- "Which local models do I have running?"
- "Ask my local model: what is 17 * 23? Use fast mode."
- "Ask my local model to explain what a hash map is in two sentences, then compare its answer with yours."
- "My local model seems slow. Check my setup and tell me what to fix."

Or run `/fullthrottle:local-doctor ollama`.

## How to test

1. Install the binary: `brew install Suriyakumarvijayanayagam/fullthrottle/fullthrottle`
2. Open the Ollama app and get a small model (about 1.4 GB): `ollama pull qwen3:1.7b`
3. Install the plugin (see [Install](#install)), then start a new Claude Code session.
4. Run `/mcp` and check that `plugin:fullthrottle:fullthrottle` is connected.
5. Try the [example prompts](#example-prompts). "Which local models do I have running?" should list `qwen3:1.7b`.

## Troubleshooting

- **"No local model server found":** open the Ollama app, or run
  `fullthrottle serve --model mlx-community/Qwen3.5-4B-4bit --run`. On another port, set
  `FULLTHROTTLE_SERVER=http://127.0.0.1:<port>/v1` before you start Claude Code.
- **The MCP server fails to connect in `/mcp`:** the binary isn't on your `PATH`. Run `fullthrottle --version` in the
  terminal you start Claude Code from. If it isn't found, install it, open a new terminal and restart Claude Code.
- **Hard questions are slow:** a long answer can take several minutes on a small laptop. Ask for "fast mode", use a
  smaller model, plug in the charger, or ask Claude to check your setup.
- **"Refused server":** the plugin only connects to model servers on this computer.

## Privacy

- **No data collected.** The plugin has no telemetry, analytics, accounts or API keys. Nothing is sent to its author.
- **No data stored.** The plugin doesn't save your prompts, the answers or your files.
- **No logging of conversations.** It writes only a startup line to its error output.
- **Prompts go only to your local model server.** The plugin connects only to `localhost`, `127.0.0.1` or `[::1]` and
  refuses any other address.

Two things outside the plugin handle the same text:

- **Claude:** the tool call and the local model's answer are part of your Claude conversation, which Anthropic's
  privacy policy covers.
- **Your model server** (MLX, LM Studio, Ollama or llama.cpp) may keep its own logs. Ollama's cloud models (names ending in
  `cloud`) run on Ollama's servers, so choose a downloaded model to keep prompts on your computer.

Full policy: [PRIVACY.md](PRIVACY.md).

## Support

Open an issue at <https://github.com/Suriyakumarvijayanayagam/Fullthrottle/issues>. License: MIT.
