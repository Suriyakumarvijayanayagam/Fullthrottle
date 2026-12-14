"""Official sampling presets from model cards.

Running a model with its makers' settings is step one of 'full capacity'.
Verify against the current model card before publishing results.
"""

PRESETS = {
    # Qwen3.5 (hybrid reasoning) — model card recommendations
    "qwen-think": dict(temperature=1.0, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=1.5),
    # Qwen3.5's chat template thinks unless enable_thinking=False is passed (mlx_lm.server, vLLM)
    "qwen-nothink": dict(temperature=0.7, top_p=0.8, top_k=20, min_p=0.0, presence_penalty=1.5,
                         chat_template_kwargs={"enable_thinking": False}),
    # Gemma family
    "gemma": dict(temperature=1.0, top_p=0.95, top_k=64),
    # Deterministic baseline for reproducible comparisons
    "greedy": dict(temperature=0.0),
}


def get(name: str) -> dict:
    if name not in PRESETS:
        raise SystemExit(f"Unknown preset '{name}'. Choose from: {', '.join(PRESETS)}")
    return dict(PRESETS[name])
