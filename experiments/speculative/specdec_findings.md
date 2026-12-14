## Speculative decoding (MacBook Air M1, 8 GB, mlx-lm 0.32.2)

A small draft model proposes k tokens; the 4B target checks them in one pass over its weights.
Greedy decoding, 5 prompts (math, code, prose), 200 tokens each.

**Qwen3.5-4B + Qwen3.5-0.8B draft: not supported.** mlx-lm refuses:
`Speculative decoding requires a trimmable prompt cache (got {'ArraysCache'})`.
Qwen3.5's recurrent layers cannot roll back rejected draft tokens. Plain decoding: 23.1 tokens/s.

**Qwen3-4B + Qwen3-0.6B draft: works, 1.43× faster on average at k=4.**

| Prompt | Plain | k=2 | k=4 | Draft tokens accepted (k=4) |
|---|---|---|---|---|
| Average speed (math) | 24.6 | 32.2 (×1.31) | 44.0 (×1.79) | 78% |
| Fibonacci (code) | 24.1 | 30.0 (×1.24) | 37.1 (×1.54) | 73% |
| Why the sky is blue | 24.7 | 27.0 (×1.09) | 28.9 (×1.17) | 65% |
| Electricity tips | 24.3 | 24.8 (×1.02) | 25.2 (×1.04) | 60% |
| Solve 3x + 7 = 2x − 5 (math) | 25.1 | 31.9 (×1.27) | 40.3 (×1.60) | 76% |
| **Mean** | | **×1.19** | **×1.43** | |

Tokens/s, decode only. The gain follows how predictable the text is: large on step-by-step math,
near zero on free-form prose.

**Is the output the same?** Not always, but the differences are harmless.

- Plain greedy decoding is deterministic: two runs gave identical tokens on 5/5 prompts.
- Speculative output matched plain output exactly on both math prompts, with the same correct
  answers (75 km/h, x = −12; the first checked at 400 tokens so the answer is reached).
- On the code and prose prompts it picked a different word once (token 8, 25 and 119), e.g.
  "white light, is *composed* of" vs "is *made* up of", then continued coherently and correctly.
- At every divergence the two candidate words were **exactly tied** in the speculative run
  (top-1 vs top-2 log-prob gap 0.0) and nearly tied in the plain run (gap 0.25). Checking several
  tokens in one pass rounds slightly differently from one-at-a-time decoding, so near-ties can flip.
  This is floating-point noise, not a bug in draft acceptance.

**For FullThrottle:** speculative decoding is not available for Qwen3.5 in mlx-lm today. On
Qwen3 it gives 1.6–1.8x on the 2 math prompts tested (1.43x mean over all 5), which is where long reasoning replies spend
their tokens. Peak memory with both models loaded stayed at pressure level 1–2 on 8 GB.

Scripts (in the research folder `~/projects/fullthrottle`, not yet in this repo): `specdec_test.py` (speed), `specdec_diverge.py` (where outputs diverge).
Data: `specdec_results_qwen35.json`, `specdec_results_qwen3.json`, `specdec_diverge.json`,
`specdec_diverge_p0_400.json`.
