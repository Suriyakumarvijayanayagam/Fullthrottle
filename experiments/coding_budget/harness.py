"""Coding budget experiment: HumanEval/0-39, max_tokens 4096 vs 8192 (see PREREG.md).

  python harness.py run --arm 4096 --server-pid PID   # one arm, resumes from results/arm_4096.jsonl
  python harness.py analyze                           # prints the numbers for REPORT.md

Generated code never runs in this process: see sandbox_run().
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
DATA = Path.home() / ".cache/fullthrottle/humaneval/HumanEval.jsonl.gz"
DATA_SHA256 = "b796127e635a67f93fb35c04f4cb03cf06f38c8072ee7cee8833d7bee06979ef"
URL = "http://127.0.0.1:8080/v1/chat/completions"
MODEL = "mlx-community/Qwen3.5-4B-4bit"
TASKS = [f"HumanEval/{i}" for i in range(40)]
ARMS = (4096, 8192)
SAMPLING = dict(temperature=0.7, top_p=0.8, top_k=20, min_p=0.0, presence_penalty=1.5,
                seed=0, chat_template_kwargs={"enable_thinking": True})
PROMPT = ("Complete the following Python function. Reply with the complete function, "
          "including its signature and any imports it needs, in one ```python code block.\n\n"
          "```python\n{prompt}```")
SANDBOX_TIMEOUT = 10.0
SANDBOX_RSS_MB = 512
SWAP_GROWTH_MB = 600


# ------------------------------------------------------------------ data

def load_tasks() -> list[dict]:
    import hashlib
    raw = DATA.read_bytes()
    if hashlib.sha256(raw).hexdigest() != DATA_SHA256:
        raise SystemExit(f"{DATA} does not match the pre-registered SHA-256")
    rows = {r["task_id"]: r for r in map(json.loads, gzip.decompress(raw).decode().splitlines())}
    return [rows[t] for t in TASKS]


# ------------------------------------------------------------------ scoring

FENCE = re.compile(r"```[ \t]*([A-Za-z0-9_+-]*)[ \t]*\n(.*?)```", re.S)


def extract_code(answer: str) -> str | None:
    """The last closed ``` block of the answer (thinking excluded); None if there is none."""
    answer = re.sub(r"<think>.*?</think>", "", answer, flags=re.S)
    blocks = [code for _lang, code in FENCE.findall(answer)]
    return blocks[-1] if blocks else None


def sandbox_profile(workdir: str) -> str:
    return f"""(version 1)
(allow default)
(deny network*)
(deny process-fork)
(deny file-write*)
(allow file-write* (subpath "{workdir}") (literal "/dev/null"))
"""


def sandbox_run(program: str, timeout: float = SANDBOX_TIMEOUT, rss_mb: int = SANDBOX_RSS_MB) -> dict:
    """Run untrusted code in a child process: sandbox-exec (no network, no fork, writes only
    to a temp dir), empty env, wall-clock timeout, and an RSS limit polled every 50 ms
    (macOS does not enforce RLIMIT_AS/RLIMIT_DATA)."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp = os.path.realpath(tmp)
        Path(tmp, "prog.py").write_text(program)
        Path(tmp, "sb").write_text(sandbox_profile(tmp))
        cmd = ["/usr/bin/sandbox-exec", "-f", f"{tmp}/sb", sys.executable, "-I", "-B", "prog.py"]
        p = subprocess.Popen(cmd, cwd=tmp, env={"PATH": "/usr/bin:/bin", "HOME": tmp},
                             stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, start_new_session=True)
        out: list[bytes] = []
        reader = threading.Thread(target=lambda: out.append(p.stdout.read(200_000)), daemon=True)
        reader.start()
        status, t0 = None, time.monotonic()
        while p.poll() is None:
            if time.monotonic() - t0 > timeout:
                status = "timeout"
            else:
                rss = subprocess.run(["ps", "-o", "rss=", "-p", str(p.pid)],
                                     capture_output=True, text=True).stdout.strip()
                if rss and int(rss) > rss_mb * 1024:
                    status = "memory"
            if status:
                os.killpg(p.pid, signal.SIGKILL)
                break
            time.sleep(0.05)
        p.wait()
        reader.join(1)
        text = (out[0] if out else b"").decode(errors="replace")
        status = status or ("pass" if p.returncode == 0 else "fail")
        return {"status": status, "returncode": p.returncode, "output": text[-2000:]}


def score(task: dict, answer: str) -> dict:
    code = extract_code(answer)
    if code is None:
        return {"passed": False, "extracted": False, "sandbox": None}
    program = f"{task['prompt']}\n{code}\n\n{task['test']}\n\ncheck({task['entry_point']})\n"
    sb = sandbox_run(program)
    return {"passed": sb["status"] == "pass", "extracted": True, "sandbox": sb}


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value from the discordant counts b and c."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


# ------------------------------------------------------------------ guard

def swap_mb() -> float:
    s = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout
    return float(re.search(r"used = ([\d.]+)M", s).group(1))


def pressure_level() -> int:  # 1 normal, 2 warning, 4 critical
    return int(subprocess.run(["sysctl", "-n", "kern.memorystatus_vm_pressure_level"],
                              capture_output=True, text=True).stdout)


def on_ac() -> bool:
    return "AC Power" in subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout


def start_guard(server_pid: int, baseline: float, log) -> None:
    def watch():
        while True:
            reason = None
            if swap_mb() > baseline + SWAP_GROWTH_MB:
                reason = f"swap {swap_mb():.0f} MB > baseline {baseline:.0f} + {SWAP_GROWTH_MB}"
            elif pressure_level() >= 4:
                reason = "memory pressure critical"
            elif not on_ac():
                reason = "not on AC power"
            if reason:
                msg = f"GUARD STOP {time.strftime('%H:%M:%S')}: {reason}"
                print(msg, flush=True)
                log.write(msg + "\n")
                log.flush()
                try:
                    os.kill(server_pid, signal.SIGTERM)
                finally:
                    os._exit(3)
            time.sleep(5)
    threading.Thread(target=watch, daemon=True).start()


# ------------------------------------------------------------------ run

def ask(task: dict, max_tokens: int) -> dict:
    body = {"model": MODEL, "stream": False, "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": PROMPT.format(prompt=task["prompt"])}],
            **SAMPLING}
    req = urllib.request.Request(URL, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=3600) as r:
        data = json.loads(r.read())
    wall = time.perf_counter() - t0
    choice, usage = data["choices"][0], data.get("usage") or {}
    msg = choice["message"]
    return {"finish_reason": choice.get("finish_reason"),
            "cut_off": choice.get("finish_reason") == "length",
            "output_tokens": usage.get("completion_tokens"),
            "prompt_tokens": usage.get("prompt_tokens"),
            "wall_seconds": round(wall, 2),
            "reasoning": msg.get("reasoning") or msg.get("reasoning_content") or "",
            "content": msg.get("content") or ""}


def run_arm(max_tokens: int, server_pid: int) -> None:
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / f"arm_{max_tokens}.jsonl"
    done, lines = set(), []
    if path.exists():  # resume; a last line torn by a crash is dropped and that task redone
        for line in path.read_text().splitlines():
            try:
                done.add(json.loads(line)["task_id"])
                lines.append(line)
            except json.JSONDecodeError:
                break
        path.write_text("".join(l + "\n" for l in lines))
    log = open(RESULTS / "guard.log", "a")
    baseline = swap_mb()
    log.write(f"arm {max_tokens} start {time.strftime('%Y-%m-%d %H:%M:%S')} swap baseline {baseline:.0f} MB\n")
    log.flush()
    start_guard(server_pid, baseline, log)
    out = open(path, "a")
    for task in load_tasks():
        if task["task_id"] in done:
            continue
        reply = ask(task, max_tokens)
        row = {"task_id": task["task_id"], "max_tokens": max_tokens, **score(task, reply["content"]),
               **reply, "sampling": SAMPLING}
        out.write(json.dumps(row) + "\n")
        out.flush()
        os.fsync(out.fileno())
        print(f"[{max_tokens}] {task['task_id']}: {'PASS' if row['passed'] else 'fail'} "
              f"finish={row['finish_reason']} tokens={row['output_tokens']} {row['wall_seconds']}s "
              f"swap={swap_mb():.0f}MB", flush=True)


# ------------------------------------------------------------------ analysis

def load_arm(max_tokens: int) -> dict:
    path = RESULTS / f"arm_{max_tokens}.jsonl"
    if not path.exists():
        return {}
    return {r["task_id"]: r for r in map(json.loads, path.read_text().splitlines())}


def analyze() -> dict:
    a, b = load_arm(4096), load_arm(8192)
    out = {}
    for mt, arm in ((4096, a), (8192, b)):
        rows = list(arm.values())
        fails = [r for r in rows if not r["passed"]]
        out[mt] = {"done": len(rows), "passed": sum(r["passed"] for r in rows),
                   "failed": len(fails),
                   "failed_cut_off": sum(r["cut_off"] for r in fails),
                   "failed_finished_wrong": sum(not r["cut_off"] for r in fails),
                   "failed_finished_no_code": sum(not r["cut_off"] and not r["extracted"] for r in fails),
                   "passed_but_cut_off": sum(r["cut_off"] for r in rows if r["passed"]),
                   "output_tokens": sum(r["output_tokens"] or 0 for r in rows),
                   "wall_seconds": round(sum(r["wall_seconds"] for r in rows), 1)}
    both = sorted(set(a) & set(b), key=lambda t: int(t.split("/")[1]))
    only4 = [t for t in both if a[t]["passed"] and not b[t]["passed"]]
    only8 = [t for t in both if b[t]["passed"] and not a[t]["passed"]]
    out["paired"] = {"n": len(both), "pass_4096_only": only4, "pass_8192_only": only8,
                     "mcnemar_exact_p": mcnemar_exact(len(only4), len(only8))}
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--arm", type=int, choices=ARMS, required=True)
    r.add_argument("--server-pid", type=int, required=True)
    sub.add_parser("analyze")
    args = ap.parse_args()
    if args.cmd == "run":
        run_arm(args.arm, args.server_pid)
    else:
        print(json.dumps(analyze(), indent=2))
