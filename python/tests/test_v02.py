"""v0.2 tests: budget extension, the ft strategy, recovery. Fake server, no model."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from fullthrottle.client import Client
from fullthrottle.extend import _join, generate
from fullthrottle.strategies import extend, fullthrottle

SCRIPT = []    # replies in order: (text, tokens, finish_reason)
REQUESTS = []  # request bodies the server received


class Fake(BaseHTTPRequestHandler):
    def do_POST(self):
        REQUESTS.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
        text, toks, fin = SCRIPT.pop(0) if SCRIPT else ("Answer: 0", 10, "stop")
        body = json.dumps({"choices": [{"message": {"content": text}, "finish_reason": fin}],
                           "usage": {"completion_tokens": toks}}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


@pytest.fixture(scope="module")
def client():
    srv = HTTPServer(("127.0.0.1", 0), Fake)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield Client(f"http://127.0.0.1:{srv.server_port}/v1", "fake")
    srv.shutdown()


@pytest.fixture(autouse=True)
def reset():
    SCRIPT.clear()
    REQUESTS.clear()


MSGS = [{"role": "user", "content": "q"}]


def test_join_trims_repeated_tail():
    a = "step one is done and now we compute the sum of all terms"
    b = "compute the sum of all terms which gives 10"
    assert _join(a, b) == a + " which gives 10"
    assert _join("abc", "def") == "abcdef"


def test_extension_continues_until_finished(client):
    SCRIPT[:] = [("part one ", 100, "length"), ("part two ", 100, "length"),
                 ("Answer: 7", 30, "stop")]
    e = generate(client, MSGS, {}, chunk=100, max_total=1000)
    assert e.finish_reason == "stop" and e.completion_tokens == 230
    assert "part one" in e.text and e.text.endswith("Answer: 7")
    assert [c["tokens"] for c in e.chunks] == [100, 100, 30]
    # second request carries the partial reply plus a continue instruction
    assert REQUESTS[1]["messages"][-2] == {"role": "assistant", "content": "part one "}
    assert REQUESTS[1]["messages"][-1]["role"] == "user"


def test_extension_respects_total_budget(client):
    SCRIPT[:] = [("a ", 100, "length")] * 5
    e = generate(client, MSGS, {}, chunk=100, max_total=250)
    assert e.finish_reason == "length" and len(e.chunks) == 3
    assert REQUESTS[-1]["max_tokens"] == 50  # last chunk shrinks to fit the budget


def test_prefill_mode(client):
    SCRIPT[:] = [("x ", 10, "length"), ("Answer: 1", 5, "stop")]
    generate(client, MSGS, {}, chunk=10, max_total=100, mode="prefill")
    assert REQUESTS[1]["messages"][-1]["role"] == "assistant"
    assert REQUESTS[1]["continue_final_message"] is True


def test_extend_strategy_recovers_cut_off_answer(client):
    SCRIPT[:] = [("working... ", 2048, "length"), ("so Answer: 8", 300, "stop")]
    r = extend(client, "q", {}, chunk=2048, max_total=8192)
    assert r.answer == "8" and r.tokens == 2348


def test_extend_still_cut_off_gives_no_answer(client):
    SCRIPT[:] = [("1 2 3 ", 100, "length")] * 2
    r = extend(client, "q", {}, chunk=100, max_total=200)
    assert r.answer is None


def test_ft_fast_path(client):
    SCRIPT[:] = [("Answer: 5", 300, "stop")]
    r = fullthrottle(client, "q", {}, n=5, fast=1024)
    assert r.answer == "5" and len(r.samples) == 1


def test_ft_long_first_answer_needs_agreement(client):
    SCRIPT[:] = [("Answer: 5", 1500, "stop"), ("Answer: 5", 1400, "stop")]
    r = fullthrottle(client, "q", {}, n=5, fast=1024)
    assert r.answer == "5" and len(r.samples) == 2  # 2 votes, lead 2 -> stop


def test_ft_disagreement_keeps_sampling(client):
    SCRIPT[:] = [("Answer: 5", 1500, "stop"), ("Answer: 6", 1500, "stop"),
                 ("Answer: 6", 1500, "stop"), ("Answer: 6", 1500, "stop")]
    r = fullthrottle(client, "q", {}, n=5, fast=1024)
    assert r.answer == "6" and len(r.samples) == 4  # 3-1 after 4: lead 2 with >=2 votes


def test_ft_fast_path_off(client):
    SCRIPT[:] = [("Answer: 5", 300, "stop"), ("Answer: 5", 300, "stop")]
    r = fullthrottle(client, "q", {}, n=5, fast=0)
    assert len(r.samples) == 2


def test_recover(client, tmp_path, monkeypatch):
    from fullthrottle import recover as rec
    items = [{"question": "Q1", "answer": "10", "id": "a", "level": 4},
             {"question": "Q2", "answer": "3", "id": "b", "level": 1}]
    monkeypatch.setattr(rec, "select", lambda d, l, s: (items, 2))
    rows = [{"q": 1, "id": "a", "gold": "10", "raw": [
                {"text": "long work...", "tokens": 4096, "finish_reason": "length"}]},
            {"q": 2, "id": "b", "gold": "3", "raw": [
                {"text": "Answer: 3", "tokens": 50, "finish_reason": "stop"}]}]
    f = tmp_path / "r.partial.jsonl"
    f.write_text("\n".join(json.dumps(r) for r in rows))
    SCRIPT[:] = [(" finally Answer: 10", 500, "stop")]
    s = rec.recover(client, str(f), "math500-int", 2, 0, {}, chunk=2048, max_total=8192)
    assert s["cut_off_samples"] == 1 and s["correct_after_extension"] == 1
    assert REQUESTS[0]["messages"][-2]["content"] == "long work..."  # continued, not regenerated
    assert REQUESTS[0]["max_tokens"] == 2048
