# FullThrottle plugin for Claude Code

Lets Claude use and check the small language model on your own computer.

- **Tools** (MCP server `fullthrottle`): `local_models`, `ask_local`, `local_doctor`
- **Skill** `local-models`: Claude uses the tools when you ask for a local or offline answer
- **Command** `/fullthrottle:local-doctor [server] [model]`: checks your setup and explains the fixes

## Requirements

The `fullthrottle` binary on your `PATH`:

```bash
brew install Suriyakumarvijayanayagam/fullthrottle/fullthrottle
# or download it from the GitHub release, or: cd rust && cargo install --path .
```

And a local model server: `fullthrottle serve --model mlx-community/Qwen3.5-4B-4bit --run` (MLX), or the Ollama app.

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
