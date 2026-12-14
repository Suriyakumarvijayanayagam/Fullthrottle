"""Doctor tests: fake servers and fake system commands, no model needed."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from fullthrottle import doctor as d
from fullthrottle.client import Client

MODE = {"think": "leaky", "reject_sampling": False, "cut": False}


class Fake(BaseHTTPRequestHandler):
    def do_GET(self):
        self._send({"data": [{"id": "fake-model"}]})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if MODE["reject_sampling"] and "top_k" in body:
            self.send_response(400)
            self.end_headers()
            return
        off = body.get("chat_template_kwargs", {}).get("enable_thinking") is False
        if MODE["cut"]:
            text, toks, fin = "working...", body["max_tokens"], "length"
        elif MODE["think"] == "default-on" and not off:
            text, toks, fin = "<think>" + "hmm " * 300 + "</think>391", 1160, "stop"
        elif MODE["think"] == "ignores-switch":
            text, toks, fin = "<think>long</think>391", 900, "stop"
        else:
            text, toks, fin = "391", 3, "stop"
        self._send({"choices": [{"message": {"content": text}, "finish_reason": fin}],
                    "usage": {"completion_tokens": toks}})

    def _send(self, obj):
        b = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(b)

    def log_message(self, *a):
        pass


@pytest.fixture(scope="module")
def base():
    srv = HTTPServer(("127.0.0.1", 0), Fake)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}/v1"
    srv.shutdown()


@pytest.fixture(autouse=True)
def reset():
    MODE.update(think="none", reject_sampling=False, cut=False)


def status(checks, name):
    return next(c.status for c in checks if c.name == name)


def test_discover(base):
    kind, url, ids = d.discover(base)
    assert url == base and ids == ["fake-model"]


def test_discover_none():
    assert d.discover("http://127.0.0.1:9/v1", timeout=0.5)[1] is None


def test_thinking_default_on_warns(base):
    MODE["think"] = "default-on"
    assert status(d.thinking_check(Client(base, "m")), "Thinking switch") == d.WARN


def test_thinking_switch_ignored_fails(base):
    MODE["think"] = "ignores-switch"
    assert status(d.thinking_check(Client(base, "m")), "Thinking switch") == d.FAIL


def test_thinking_ok(base):
    assert status(d.thinking_check(Client(base, "m")), "Thinking switch") == d.OK


def test_sampling_rejected(base):
    MODE["reject_sampling"] = True
    assert d.sampling_check(Client(base, "m")).status == d.WARN


def test_budget_probe_cut_off(base):
    MODE["cut"] = True
    items = [{"question": "hard", "id": "x"}] * 2
    checks, stats = d.budget_probe(Client(base, "m"), items, 4096, {}, "sys")
    assert status(checks, "Output budget") == d.FAIL and stats["cut_off"] == 2


def test_budget_probe_ok(base):
    checks, _ = d.budget_probe(Client(base, "m"), [{"question": "q"}], 4096, {}, "sys")
    assert status(checks, "Output budget") == d.OK


def fake_mac(answers):
    return lambda cmd: answers.get(" ".join(cmd))


def test_system_checks_8gb_mac(monkeypatch):
    monkeypatch.setattr(d.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(d.platform, "machine", lambda: "arm64")
    monkeypatch.setattr(d.platform, "python_version", lambda: "3.9.6")
    monkeypatch.setattr(d, "_pkg_version", lambda n: "0.29.1")
    info = d.system_info(fake_mac({
        "sysctl -n hw.memsize": str(8 * 2**30),
        "sysctl -n machdep.cpu.brand_string": "Apple M1",
        "sysctl -n iogpu.wired_limit_mb": "0",
        "pmset -g batt": "Now drawing from 'Battery Power'"}))
    assert info["ram_gb"] == 8 and info["on_battery"] is True
    checks = d.system_checks(info)
    assert status(checks, "Python") == d.FAIL
    assert status(checks, "mlx-lm") == d.FAIL
    assert status(checks, "Memory") == d.WARN
    assert status(checks, "Power") == d.WARN


def test_serve_command_8gb():
    cmd, _ = d.serve_command("m", 8)
    assert "--prompt-cache-size" in cmd and "--prefill-step-size" in cmd


def test_serve_command_32gb():
    cmd, _ = d.serve_command("m", 32)
    assert "--prompt-cache-size" not in cmd


def test_version_tuple():
    assert d._version_tuple("0.32.2") > d._version_tuple("0.29.1")
    assert d._version_tuple("1.0rc1") == (1, 0)
