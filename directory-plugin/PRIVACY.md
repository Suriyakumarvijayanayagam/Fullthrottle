# Privacy policy: FullThrottle plugin (skills only)

Last updated: 2026-12-15. Applies to this plugin and the `fullthrottle doctor` and `fullthrottle ask` commands it runs.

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

Questions: open an issue at <https://github.com/Suriyakumarvijayanayagam/Fullthrottle/issues>.
