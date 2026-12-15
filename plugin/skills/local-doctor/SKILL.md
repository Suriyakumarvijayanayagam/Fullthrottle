---
name: local-doctor
description: Check the local model setup on this computer and explain how to fix what holds it back.
disable-model-invocation: true
---

Run the `local_doctor` tool from the FullThrottle MCP server. If the user passed arguments, use them: a server name (mlx, ollama, lmstudio or a URL) goes in `server`, a model id in `model`, and a number in `probe` (warn that each probe question takes a few minutes, and that the first probe downloads the MATH-500 question set from huggingface.co).

Then report:

1. A one-line verdict: how many problems and warnings.
2. Each problem or warning with its fix, most important first. Problems with the thinking switch, Ollama's context size and running on battery matter most for small models.
3. Checks that passed, in one short line.

Don't change any settings yourself unless the user asks you to.
