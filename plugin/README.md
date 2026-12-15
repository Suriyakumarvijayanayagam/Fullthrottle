# FullThrottle plugin for Claude Code

Lets Claude use and check the small language model on your own computer.

## Requirements

The plugin contains no binary. Install these two things yourself first:

1. **The `fullthrottle` binary on your `PATH`** (macOS arm64 or Linux x86_64):

   ```bash
   brew install Suriyakumarvijayanayagam/fullthrottle/fullthrottle
   ```

   Or download it from the [Releases page](https://github.com/Suriyakumarvijayanayagam/Fullthrottle/releases).

2. **A local model server**, either one:
   - MLX (Apple Silicon): `fullthrottle serve --model mlx-community/Qwen3.5-4B-4bit --run`
   - Ollama: open the Ollama app, with a model pulled (`ollama pull qwen3.5:4b`)

**By default the plugin only talks to local model servers on `127.0.0.1`** (ports 8080, 1234 and 11434).
It needs no account or API key. The two opt-in exceptions are under [Network and data](#network-and-data).

## What you get

- **Tools** (MCP server `fullthrottle`): `local_models`, `ask_local`, `local_doctor`
- **Skill** `local-models`: Claude uses the tools when you ask for a local or offline answer
- **Command** `/fullthrottle:local-doctor [server] [model]`: checks your setup and explains the fixes

## Network and data

The plugin starts one program, `fullthrottle mcp`, which talks to Claude Code over stdin and stdout.

- **Default:** your prompts go only to the model server on `127.0.0.1`. The local model's answer goes back to
  Claude, so it becomes part of your Claude conversation.
- **Exception 1, a server you choose:** if you set `FULLTHROTTLE_SERVER` or give a tool a server URL that is not
  on this computer, prompts go to that address.
- **Exception 2, the Doctor's optional probe:** `local_doctor` with `probe` above 0 downloads the public MATH-500
  question set from `huggingface.co` once and keeps it in `~/.cache/fullthrottle`. The probe is off by default,
  and the download sends none of your prompts.
- **What the Doctor reads:** chip, memory, free disk, power state, Python and mlx-lm setup, and model server
  settings. It reports them to Claude and changes no settings.
- **No telemetry.** The plugin does not save your prompts or answers. Your model server may keep its own logs.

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

## Support

Open an issue at <https://github.com/Suriyakumarvijayanayagam/Fullthrottle/issues>. License: MIT.
