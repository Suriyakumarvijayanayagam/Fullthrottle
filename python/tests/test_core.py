"""Tests using a fake OpenAI-compatible server (no model needed)."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from fullthrottle.bench import run
from fullthrottle.client import Client
from fullthrottle.strategies import extract_answer, self_consistency, baseline

SCRIPT = []  # replies the fake server hands out in order


class Fake(BaseHTTPRequestHandler):
    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        text = SCRIPT.pop(0) if SCRIPT else "Answer: 0"
        text, toks = text if isinstance(text, tuple) else (text, 10)  # (reply, completion_tokens)
        cut = text.startswith("CUT:")  # simulate hitting max_tokens
        body = json.dumps({
            "choices": [{"message": {"content": text[4:] if cut else text},
                         "finish_reason": "length" if cut else "stop"}],
            "usage": {"completion_tokens": toks},
        }).encode()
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


@pytest.mark.parametrize("text,want", [
    ("so 3+4 = 7\nAnswer: 7", "7"),
    ("Answer: 1,250.", "1250"),
    ("Answer: $18.00", "18"),
    ("the result is \\boxed{42}", "42"),
    ("<think>maybe 5</think> it is 9", "9"),
    ("no numbers here", None),
    ("**Answer:** 12", "12"),
    ("Answer: $\\boxed{-3}$", "-3"),
    ("Answer: \\(42\\)", "42"),
])
def test_extract(text, want):
    from fullthrottle.client import THINK_RE
    assert extract_answer(THINK_RE.sub("", text)) == want


def test_think_stripped(client):
    SCRIPT[:] = ["<think>Answer: 1</think>Answer: 2"]
    assert baseline(client, "q", {}).answer == "2"


def test_sc_majority(client):
    SCRIPT[:] = ["Answer: 5", "Answer: 7", "Answer: 7", "Answer: 7", "Answer: 5"]
    r = self_consistency(client, "q", {}, n=5)
    assert r.answer == "7"


def test_sc_early_stop(client):
    # 3 agreeing answers out of max 5: lead 3 > remaining 2 -> stop
    SCRIPT[:] = ["Answer: 4"] * 5
    r = self_consistency(client, "q", {}, n=5)
    assert r.answer == "4" and len(r.samples) == 3


def test_bench(client, tmp_path):
    data = tmp_path / "d.jsonl"
    data.write_text("\n".join(json.dumps({"question": f"q{i}", "answer": f"x #### {i}"})
                              for i in range(3)))
    SCRIPT[:] = [f"Answer: {i}" for i in range(3)]
    s = run(client, str(data), "baseline", {}, limit=3, seed=None)
    assert s["questions"] == 3 and s["total_tokens"] == 30


def test_truncated_reply_is_no_vote(client):
    # cut off mid-reasoning: "6" is an intermediate number, not an answer
    SCRIPT[:] = ["CUT:so far 6 lbs, wait let me re", "Answer: 18", "Answer: 18", "Answer: 18"]
    r = self_consistency(client, "q", {}, n=3)
    assert r.samples[0] is None and r.answer == "18"
    SCRIPT[:] = ["CUT:total is 6"]
    assert baseline(client, "q", {}).answer is None


def test_sc_tie_broken_by_extra_sample(client):
    # 2-2 tie after n=4 -> one extra sample breaks it
    SCRIPT[:] = ["Answer: 5", "Answer: 7", "Answer: 5", "Answer: 7", "Answer: 7", "Answer: 9"]
    r = self_consistency(client, "q", {}, n=4)
    assert r.answer == "7" and len(r.samples) == 5


def test_sc_tie_left_goes_to_shortest_sample(client):
    # 1-1 tie at n=2; both extra samples are cut off (no vote) -> still tied at n+2=4
    # -> answer whose shortest sample used the fewest tokens (7: 30 < 5: 50)
    SCRIPT[:] = [("Answer: 5", 50), ("Answer: 7", 30), ("CUT:wait", 2048), ("CUT:hmm", 2048),
                 "Answer: 5"]
    r = self_consistency(client, "q", {}, n=2)
    assert r.answer == "7" and r.samples == ["5", "7", None, None]
    assert [x["tokens"] for x in r.raw] == [50, 30, 2048, 2048]


def test_bench_rows_have_raw(client, tmp_path):
    data = tmp_path / "d.jsonl"
    data.write_text(json.dumps({"question": "q", "answer": "3"}))
    SCRIPT[:] = ["CUT:Answer: 3", "Answer: 3", "Answer: 3"]
    out = tmp_path / "o.json"
    run(client, str(data), "sc", {}, limit=1, n=3, out=str(out))
    row = json.loads(out.read_text())["rows"][0]
    assert row["raw"][0] == {"text": "Answer: 3", "finish_reason": "length", "tokens": 10}
    assert row["raw"][1]["finish_reason"] == "stop" and len(row["raw"]) == 3


def test_math500_int_loader(monkeypatch, tmp_path):
    from pathlib import Path
    from fullthrottle import bench
    monkeypatch.setattr(bench, "CACHE", tmp_path)
    monkeypatch.setattr(bench, "MATH500_URL", "http://invalid/")  # must not download
    (tmp_path / "math500_test.jsonl").write_text(
        (Path(__file__).parent / "fixtures" / "math500_sample.jsonl").read_text())
    items = bench.load_dataset("math500-int")
    assert [(i["answer"], i["level"]) for i in items] == [("12", 1), ("-3", 2), ("7", 5)]
    assert items[0]["id"] == "test/algebra/0.json" and "Answer: <integer>" in bench.INT_SYSTEM


def test_bench_checkpoint_and_resume(client, tmp_path):
    data = tmp_path / "d.jsonl"
    data.write_text("\n".join(json.dumps({"question": f"q{i}", "answer": str(i)}) for i in range(3)))
    out = tmp_path / "o.json"
    partial = tmp_path / "o.json.partial.jsonl"
    SCRIPT[:] = ["Answer: 0", "Answer: 1", "Answer: 2"]  # seed=0 order is fixed; use golds below
    run(client, str(data), "baseline", {}, limit=3, seed=0, out=str(out))
    lines = partial.read_text().splitlines()
    assert len(lines) == 3  # one flushed line per question

    # simulate a crash after q1: keep its line plus a half-written q2 line
    partial.write_text(lines[0] + "\n" + lines[1][:20])
    first = json.loads(lines[0])
    SCRIPT[:] = ["Answer: 99", "Answer: 99", "Answer: 99"]
    s = run(client, str(data), "baseline", {}, limit=3, seed=0, out=str(out))
    rows = json.loads(out.read_text())["rows"]
    assert [r["q"] for r in rows] == [1, 2, 3] and s["questions"] == 3
    assert rows[0] == first                      # q1 reused, not re-asked
    assert rows[1]["pred"] == rows[2]["pred"] == "99"  # q2, q3 re-asked
    assert SCRIPT == ["Answer: 99"]              # exactly 2 requests made
    assert s["accuracy"] == first["correct"] / 3


def test_bench_resume_rejects_other_dataset(client, tmp_path):
    data = tmp_path / "d.jsonl"
    data.write_text(json.dumps({"question": "q", "answer": "5"}))
    out = tmp_path / "o.json"
    (tmp_path / "o.json.partial.jsonl").write_text(json.dumps({"q": 1, "gold": "6"}) + "\n")
    with pytest.raises(SystemExit):
        run(client, str(data), "baseline", {}, limit=1, out=str(out))
