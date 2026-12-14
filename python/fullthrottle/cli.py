"""FullThrottle CLI.

Examples:
  # 1. Baseline: one answer per question, official settings
  python -m fullthrottle bench --model mlx-community/Qwen3.5-4B-4bit --preset qwen-think

  # 2. Same questions, adaptive self-consistency with up to 5 samples
  python -m fullthrottle bench --model mlx-community/Qwen3.5-4B-4bit --preset qwen-think \
      --strategy sc --n 5

  # 3. Ask one question with the boosted strategy
  python -m fullthrottle ask "A train goes 60 km/h for 2.5 hours..." --strategy sc

v0.2:
  # 4. Budget extension: continue cut-off replies in 2048-token chunks up to 8192
  python -m fullthrottle bench ... --strategy extend --chunk 2048 --max-total 8192

  # 5. FullThrottle: extension + fast path + adaptive voting
  python -m fullthrottle bench ... --strategy ft --n 5 --fast 1024

  # 6. Recovery experiment: continue the cut-off replies saved in a results file
  python -m fullthrottle recover math_baseline_4k.json --dataset math500-int --limit 100 \
      --model ... --preset qwen-nothink --max-total 8192 --out recover.json

  # 7. Check which continuation mode your server supports
  python -m fullthrottle probe-continue --model ... --preset qwen-nothink

v0.3 (Doctor):
  # 8. Check your setup for the traps that hide a model's capacity
  python -m fullthrottle doctor                 # quick (about a minute)
  python -m fullthrottle doctor --probe 3       # + test hard questions at your token limit

  # 9. Start a memory-safe MLX server sized to this Mac
  python -m fullthrottle serve --model mlx-community/Qwen3.5-4B-4bit          # print the command
  python -m fullthrottle serve --model mlx-community/Qwen3.5-4B-4bit --run    # and run it
"""
from __future__ import annotations

import argparse
import json

from . import presets
from .bench import run
from .extend import generate
from .recover import recover
from .client import Client
from .strategies import STRATEGIES

SERVERS = {
    "mlx": "http://127.0.0.1:8080/v1",
    "lmstudio": "http://127.0.0.1:1234/v1",
    "ollama": "http://127.0.0.1:11434/v1",
}


def main(argv=None):
    p = argparse.ArgumentParser(prog="fullthrottle")
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp):
        sp.add_argument("--model", required=True, help="model id as the server knows it")
        sp.add_argument("--server", default="mlx",
                        help=f"one of {list(SERVERS)} or a full base URL")
        sp.add_argument("--preset", default="qwen-think", choices=list(presets.PRESETS))
        sp.add_argument("--strategy", default="baseline", choices=list(STRATEGIES))
        sp.add_argument("--n", type=int, default=5, help="max samples for sc")
        sp.add_argument("--max-tokens", type=int, default=2048)
        ext(sp)

    def ext(sp):
        sp.add_argument("--chunk", type=int, default=2048, help="tokens per chunk (extend/ft)")
        sp.add_argument("--max-total", type=int, default=8192,
                        help="total token budget per sample (extend/ft/recover)")
        sp.add_argument("--fast", type=int, default=1024,
                        help="ft fast path: accept a first answer finished under this many tokens; 0 = off")
        sp.add_argument("--continue-mode", default="user", choices=["user", "prefill"])

    b = sub.add_parser("bench", help="run a benchmark")
    common(b)
    b.add_argument("--dataset", default="gsm8k")
    b.add_argument("--limit", type=int, default=50)
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--out", help="write full results JSON here")

    a = sub.add_parser("ask", help="answer one question")
    common(a)
    a.add_argument("question")

    r = sub.add_parser("recover", help="continue cut-off replies saved in a results file")
    r.add_argument("results", help="results .json or .partial.jsonl")
    r.add_argument("--model", required=True)
    r.add_argument("--server", default="mlx")
    r.add_argument("--preset", default="qwen-nothink", choices=list(presets.PRESETS))
    r.add_argument("--dataset", required=True)
    r.add_argument("--limit", type=int, required=True)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--out")
    ext(r)

    pc = sub.add_parser("probe-continue", help="test continuation modes on your server")
    pc.add_argument("--model", required=True)
    pc.add_argument("--server", default="mlx")
    pc.add_argument("--preset", default="qwen-nothink", choices=list(presets.PRESETS))

    d = sub.add_parser("doctor", help="check your setup for capacity-hiding traps")
    d.add_argument("--server", help=f"one of {list(SERVERS)} or a base URL (default: auto-detect)")
    d.add_argument("--model", help="model id (default: the server's first model)")
    d.add_argument("--probe", type=int, default=0,
                   help="also run N hard MATH questions to test the output budget (slow)")
    d.add_argument("--max-tokens", type=int, default=4096, help="token limit to probe")
    d.add_argument("--preset", default="qwen-nothink", choices=list(presets.PRESETS))
    d.add_argument("--json", action="store_true")

    sv = sub.add_parser("serve", help="memory-safe mlx_lm.server command for this Mac")
    sv.add_argument("--model", required=True)
    sv.add_argument("--port", type=int, default=8080)
    sv.add_argument("--run", action="store_true", help="start the server (otherwise just print)")

    args = p.parse_args(argv)
    if args.cmd == "doctor":
        from .doctor import FAIL, run_doctor
        checks = run_doctor(args.server, args.model, args.probe, args.max_tokens, args.preset, args.json)
        raise SystemExit(1 if any(c.status == FAIL for c in checks) else 0)
    if args.cmd == "serve":
        import os
        import shlex
        from .doctor import serve_command, system_info
        cmd, why = serve_command(args.model, system_info()["ram_gb"], args.port)
        print(why)
        print(" ".join(shlex.quote(c) for c in cmd))
        if args.run:
            os.execvp(cmd[0], cmd)
        return
    client = Client(SERVERS.get(args.server, args.server), args.model)
    sampling = presets.get(args.preset)

    if args.cmd == "probe-continue":
        msgs = [{"role": "user", "content":
                 "Write the numbers from 1 to 120 separated by spaces, nothing else."}]
        for mode in ("user", "prefill"):
            try:
                e = generate(client, msgs, sampling, chunk=60, max_total=600, mode=mode)
                nums = [int(x) for x in e.text.split() if x.isdigit()]
                ok = nums == list(range(1, len(nums) + 1)) and len(nums) >= 100
                print(f"{mode:8s} chunks={len(e.chunks)} numbers={len(nums)} "
                      f"in-order-no-repeats={ok}\n  tail: {e.text[-120:]!r}")
            except Exception as ex:  # server rejected the request
                print(f"{mode:8s} FAILED: {ex}")
        return
    extra = {"chunk": args.chunk, "max_total": args.max_total, "fast": args.fast,
             "mode": args.continue_mode}
    if args.cmd == "recover":
        s = recover(client, args.results, args.dataset, args.limit, args.seed, sampling,
                    chunk=args.chunk, max_total=args.max_total, mode=args.continue_mode,
                    out=args.out)
        print("\n" + json.dumps(s, indent=2))
    elif args.cmd == "bench":
        s = run(client, args.dataset, args.strategy, sampling, limit=args.limit,
                n=args.n, max_tokens=args.max_tokens, seed=args.seed, out=args.out,
                extra=extra)
        print("\n" + json.dumps(s, indent=2))
    else:
        from .bench import strategy_kwargs
        fn = STRATEGIES[args.strategy]
        kw = strategy_kwargs(fn, "", args.max_tokens, args.n, extra)
        r = fn(client, args.question, sampling, **kw)
        print(f"Answer: {r.answer}   (samples: {r.samples}, {r.tokens} tokens, {r.seconds:.1f}s)")


if __name__ == "__main__":
    main()
