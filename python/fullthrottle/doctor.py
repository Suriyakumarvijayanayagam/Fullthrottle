"""FullThrottle Doctor: find the setup traps that hide a local model's capacity.

Every check here comes from a problem we measured on a MacBook Air M1 (8 GB):

  trap                              measured effect
  --------------------------------  ------------------------------------------------
  output token limit too small      71.4% -> 87.5% on hard MATH when raised 4k -> 8k
  "no-think" mode still thinking    1,160 tokens instead of 142 for 17 x 23
  GPU memory crash on 8 GB          Metal "Insufficient Memory" with no memory warning
  old Python / old mlx-lm           mlx-lm 0.29.1 (Python 3.9) cannot load Qwen3.5
  client timeout too short          an 8,192-token reply takes ~7.5 min on an M1 (454-457 s)

`fullthrottle doctor` runs the checks; `fullthrottle serve` prints (or runs) a
memory-safe server command.
"""
from __future__ import annotations

import json
import platform
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass

from .client import Client

OK, WARN, FAIL, INFO = "ok", "warn", "fail", "info"
ICON = {OK: "✓", WARN: "!", FAIL: "✗", INFO: "·"}

SERVERS = {
    "mlx": "http://127.0.0.1:8080/v1",
    "lmstudio": "http://127.0.0.1:1234/v1",
    "ollama": "http://127.0.0.1:11434/v1",
}


@dataclass
class Check:
    name: str
    status: str
    detail: str
    fix: str = ""


def sh(cmd: list[str]) -> str | None:
    """Run a command, return stdout or None if it fails or is missing."""
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
        return out.stdout.strip() if out.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def _version_tuple(v: str) -> tuple:
    parts = []
    for p in v.split(".")[:3]:
        num = ""
        for ch in p:  # leading digits only: "0rc1" -> 0
            if not ch.isdigit():
                break
            num += ch
        parts.append(int(num) if num else 0)
    return tuple(parts)


def _pkg_version(name: str) -> str | None:
    try:
        from importlib.metadata import PackageNotFoundError, version
        try:
            return version(name)
        except PackageNotFoundError:
            return None
    except ImportError:  # pragma: no cover
        return None


# ---------------------------------------------------------------- system

def system_info(run=sh) -> dict:
    mac = platform.system() == "Darwin"
    info = {"os": platform.system(), "arch": platform.machine(), "mac": mac,
            "python": platform.python_version(), "mlx_lm": _pkg_version("mlx-lm"),
            "ram_gb": None, "chip": None, "wired_limit_mb": None, "on_battery": None}
    if mac:
        mem = run(["sysctl", "-n", "hw.memsize"])
        info["ram_gb"] = round(int(mem) / 2**30) if mem and mem.isdigit() else None
        info["chip"] = run(["sysctl", "-n", "machdep.cpu.brand_string"])
        wl = run(["sysctl", "-n", "iogpu.wired_limit_mb"])
        info["wired_limit_mb"] = int(wl) if wl and wl.isdigit() else None
        batt = run(["pmset", "-g", "batt"])
        if batt:
            info["on_battery"] = "Battery Power" in batt
    else:
        try:
            with open("/proc/meminfo") as f:
                kb = int(f.readline().split()[1])
            info["ram_gb"] = round(kb / 2**20)
        except (OSError, ValueError, IndexError):
            pass
    info["free_disk_gb"] = round(shutil.disk_usage("/").free / 2**30)
    return info


def system_checks(info: dict) -> list[Check]:
    c = []
    apple = info["mac"] and info["arch"] == "arm64"
    c.append(Check("Machine", INFO,
                   f"{info.get('chip') or info['os']} ({info['arch']}), "
                   f"{info['ram_gb'] or '?'} GB RAM, {info['free_disk_gb']} GB free disk"))
    if info["mac"] and not apple:
        c.append(Check("Apple Silicon", WARN, "Intel Mac: MLX does not run here.",
                       "Use llama.cpp or Ollama; expect CPU-only speeds."))

    py = _version_tuple(info["python"])
    if py < (3, 10):
        c.append(Check("Python", FAIL, f"Python {info['python']}",
                       "Use Python 3.12 (e.g. `uv venv -p 3.12`). On Python 3.9, pip only "
                       "finds mlx-lm 0.29.1, which cannot load Qwen3.5."))
    else:
        c.append(Check("Python", OK, f"Python {info['python']}"))

    if apple:
        v = info["mlx_lm"]
        if v is None:
            c.append(Check("mlx-lm", INFO, "not installed in this Python",
                           "Fine if your server runs in another environment; else `pip install -U mlx-lm`."))
        elif _version_tuple(v) < (0, 30):
            c.append(Check("mlx-lm", FAIL, f"mlx-lm {v}: too old for newer models (0.29.1 cannot load Qwen3.5)",
                           "`pip install -U mlx-lm` (we measured with 0.32.2)."))
        else:
            c.append(Check("mlx-lm", OK, f"mlx-lm {v}"))

    ram = info["ram_gb"]
    if ram:
        if ram <= 8:
            c.append(Check("Memory", WARN, f"{ram} GB: stick to ~3 GB models (a 4B at 4-bit); bigger ones swap or crash",
                           "Use a 4-bit model of 4B or smaller, close heavy apps, and start the server "
                           "with `fullthrottle serve` (memory-safe settings)."))
        elif ram <= 16:
            c.append(Check("Memory", INFO, f"{ram} GB: a 4-bit 9B model (~6 GB) fits; keep context moderate"))
        else:
            c.append(Check("Memory", OK, f"{ram} GB"))

    if info["wired_limit_mb"] is not None and ram:
        wl = info["wired_limit_mb"]
        txt = "macOS default (about 2/3 to 3/4 of RAM)" if wl == 0 else f"{wl} MB"
        c.append(Check("GPU memory limit", INFO, f"iogpu.wired_limit_mb = {txt}",
                       "" if wl else "Raising it can let bigger models fit, but leave 3-4 GB for macOS."))

    if info["on_battery"]:
        c.append(Check("Power", WARN, "running on battery",
                       "Long runs: plug in, and use `caffeinate -i` so the Mac does not sleep."))
    if info["free_disk_gb"] < 30:
        c.append(Check("Disk", WARN, f"{info['free_disk_gb']} GB free",
                       "Keep 30 GB+ free so macOS has room for swap."))
    return c


# ---------------------------------------------------------------- server

def discover(base: str | None = None, timeout: float = 2.0) -> tuple[str | None, str | None, list[str]]:
    """Find a running OpenAI-compatible server. Returns (kind, base_url, model ids)."""
    cands = [(None, base)] if base else list(SERVERS.items())
    for kind, url in cands:
        url = SERVERS.get(url, url) if url else url
        try:
            with urllib.request.urlopen(f"{url.rstrip('/')}/models", timeout=timeout) as r:
                data = json.loads(r.read())
            ids = [m.get("id") for m in data.get("data", []) if m.get("id")]
            return kind or "custom", url, ids
        except (urllib.error.URLError, OSError, ValueError):
            continue
    return None, None, []


def _ask(client: Client, extra: dict, max_tokens: int = 2048):
    msgs = [{"role": "user", "content": "What is 17 * 23? Reply with only the number."}]
    return client.chat(msgs, max_tokens=max_tokens, temperature=0.0, **extra)


def thinking_check(client: Client) -> list[Check]:
    """Does 'no-think' actually stop the model thinking? (Qwen3-style switch.)"""
    try:
        off = _ask(client, {"chat_template_kwargs": {"enable_thinking": False}})
        plain = _ask(client, {})
    except (urllib.error.URLError, OSError, ValueError, KeyError) as e:
        return [Check("Thinking switch", WARN, f"could not test: {e}")]
    checks = []
    longest = max((off, plain), key=lambda c: c.completion_tokens)
    if longest.completion_tokens >= 100:  # too few tokens = meaningless speed
        checks.append(Check("Speed", INFO, f"{longest.tokens_per_second:.1f} tokens/s"))
    leaked = "<think>" in off.raw or off.completion_tokens > 300
    if leaked:
        checks.append(Check("Thinking switch", FAIL,
                            f"with enable_thinking=false the model still used {off.completion_tokens} tokens "
                            f"for a one-number answer",
                            "Your server ignores the switch. Ollama: send `\"think\": false`. "
                            "LM Studio: turn reasoning off in the model settings. Or use a non-thinking model."))
    elif plain.completion_tokens > max(200, 4 * off.completion_tokens):
        checks.append(Check("Thinking switch", WARN,
                            f"this model thinks by default: {plain.completion_tokens} tokens without the switch, "
                            f"{off.completion_tokens} with it",
                            "When you want fast answers, make sure your app sends "
                            "`chat_template_kwargs: {\"enable_thinking\": false}` (FullThrottle preset "
                            f"`qwen-nothink` does): {plain.completion_tokens / max(1, off.completion_tokens):.0f}x "
                            f"fewer tokens on this question."))
    else:
        checks.append(Check("Thinking switch", OK,
                            f"no hidden thinking ({plain.completion_tokens} tokens for a one-number answer)"))
    return checks


def sampling_check(client: Client) -> Check:
    try:
        _ask(client, {"top_k": 20, "min_p": 0.0, "presence_penalty": 1.5,
                      "chat_template_kwargs": {"enable_thinking": False}}, max_tokens=16)
        return Check("Sampling fields", OK, "server accepts top_k, min_p, presence_penalty")
    except urllib.error.HTTPError as e:
        return Check("Sampling fields", WARN, f"server rejected model-card sampling fields (HTTP {e.code})",
                     "Remove unsupported fields, or the model runs on generic settings.")
    except (urllib.error.URLError, OSError, ValueError) as e:
        return Check("Sampling fields", WARN, f"could not test: {e}")


# ---------------------------------------------------------------- budget probe

def budget_probe(client: Client, items: list[dict], max_tokens: int, sampling: dict,
                 system: str) -> tuple[list[Check], dict]:
    """Run hard questions at the user's token limit; count replies cut off."""
    cut = tokens = 0
    secs = 0.0
    rows = []
    for i, it in enumerate(items, 1):
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": it["question"]}]
        c = client.chat(msgs, max_tokens=max_tokens, **sampling)
        was_cut = c.finish_reason == "length"
        cut += was_cut
        tokens += c.completion_tokens
        secs += c.seconds
        rows.append({"id": it.get("id"), "tokens": c.completion_tokens, "cut_off": was_cut,
                     "seconds": round(c.seconds, 1)})
        print(f"  probe {i}/{len(items)}: {c.completion_tokens} tokens"
              f"{' (cut off)' if was_cut else ''}, {c.seconds:.0f}s", flush=True)
    tps = tokens / secs if secs else 0
    stats = {"questions": len(items), "cut_off": cut, "max_tokens": max_tokens,
             "tokens_per_second": round(tps, 1), "rows": rows}
    checks = []
    if cut:
        checks.append(Check("Output budget", FAIL,
                            f"{cut} of {len(items)} hard questions were cut off at {max_tokens} tokens",
                            f"Raise max_tokens (we measured 71.4% -> 87.5% on hard MATH going from 4,096 "
                            f"to 8,192). Easy questions stop early on their own, so this costs them nothing."))
    else:
        checks.append(Check("Output budget", OK,
                            f"none of {len(items)} hard questions hit the {max_tokens}-token limit"))
    if tps:
        mins = 8192 / tps / 60
        checks.append(Check("Client timeout", WARN if mins > 10 else INFO,
                            f"at {tps:.1f} tokens/s, an 8,192-token reply takes about {mins:.0f} min",
                            f"Set your client/request timeout above {mins * 1.5:.0f} min, or long answers "
                            f"fail with a timeout instead of finishing."))
    return checks, stats


# ---------------------------------------------------------------- serve

def serve_command(model: str, ram_gb: int | None, port: int = 8080) -> tuple[list[str], str]:
    cmd = [sys.executable, "-m", "mlx_lm.server", "--model", model, "--port", str(port)]
    if ram_gb is None or ram_gb <= 8:
        cmd += ["--prompt-cache-size", "1", "--prefill-step-size", "512"]
        why = ("8 GB (or unknown) RAM: one cached prompt and smaller prefill steps. These settings fixed "
               "a Metal 'Insufficient Memory' crash we hit on an M1 Air 8 GB.")
    else:
        why = (f"{ram_gb} GB RAM: default settings. If the server crashes with 'Insufficient Memory', "
               f"add --prompt-cache-size 1 --prefill-step-size 512 (measured on 8 GB only).")
    return cmd, why


# ---------------------------------------------------------------- report

def report(checks: list[Check]) -> str:
    lines = []
    for c in checks:
        lines.append(f" {ICON[c.status]} {c.name:<17} {c.detail}")
        if c.fix and c.status in (WARN, FAIL):
            lines.append(f"   {'':<17} fix: {c.fix}")
    fails = sum(c.status == FAIL for c in checks)
    warns = sum(c.status == WARN for c in checks)
    lines.append("")
    lines.append(f" {fails} problem(s), {warns} warning(s)." if fails or warns
                 else " No problems found.")
    return "\n".join(lines)


def run_doctor(server: str | None = None, model: str | None = None, probe: int = 0,
               max_tokens: int = 4096, preset: str = "qwen-nothink", as_json: bool = False,
               timeout: float = 1800.0) -> list[Check]:
    from . import presets
    info = system_info()
    checks = system_checks(info)

    kind, base, ids = discover(server)
    if not base:
        checks.append(Check("Server", FAIL, "no OpenAI-compatible server found on ports 8080, 1234 or 11434",
                            "Start one, e.g. `fullthrottle serve --model mlx-community/Qwen3.5-4B-4bit --run`, "
                            "or pass --server <url>."))
    else:
        model = model or (ids[0] if ids else None)
        checks.append(Check("Server", OK, f"{kind} at {base}" + (f", model {model}" if model else "")))
        if model:
            client = Client(base, model, timeout=timeout)
            checks += thinking_check(client)
            checks.append(sampling_check(client))
            if probe:
                from .bench import SYSTEMS, load_dataset
                hard = [it for it in load_dataset("math500-int") if it.get("level") == 5][:probe]
                print(f"Budget probe: {len(hard)} level-5 MATH questions at max_tokens={max_tokens} "
                      f"(this takes a few minutes each)...", flush=True)
                pc, stats = budget_probe(client, hard, max_tokens, presets.get(preset),
                                         SYSTEMS["math500-int"])
                checks += pc
        else:
            checks.append(Check("Model", WARN, "server lists no models", "Pass --model <id>."))

    if as_json:
        print(json.dumps({"system": info, "checks": [asdict(c) for c in checks]}, indent=2))
    else:
        print("\nFullThrottle Doctor\n")
        print(report(checks))
        if not probe:
            print("\n Tip: add --probe 3 to test whether hard questions get cut off at your token limit.")
    return checks
