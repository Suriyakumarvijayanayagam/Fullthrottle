# Privacy policy: FullThrottle plugin

Last updated: 2026-12-15. Applies to the plugin and `fullthrottle mcp`, version 0.8.4 and newer.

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

Questions: open an issue at <https://github.com/Suriyakumarvijayanayagam/Fullthrottle/issues>.
