"""Self-checks for harness.py (no model): python -m pytest test_harness.py -q"""
import harness as h


def test_extract_last_closed_block():
    a = "x\n```python\ndef f(): return 1\n```\ntext\n```python\ndef f(): return 2\n```\n"
    assert h.extract_code(a).strip() == "def f(): return 2"
    assert h.extract_code("no code here") is None
    assert h.extract_code("```python\ndef f():\n    return 1") is None  # unclosed (cut off)
    assert h.extract_code("<think>```python\nA\n```</think>") is None


def test_mcnemar_exact():
    assert h.mcnemar_exact(0, 0) == 1.0
    assert abs(h.mcnemar_exact(0, 6) - 0.03125) < 1e-12  # 2 * 0.5**6
    assert abs(h.mcnemar_exact(1, 5) - 0.21875) < 1e-12  # 2 * 7/64
    assert h.mcnemar_exact(3, 3) == 1.0


def test_canonical_solutions_pass_and_stubs_fail():
    for t in h.load_tasks():
        good = f"```python\n{t['prompt']}{t['canonical_solution']}```"
        assert h.score(t, good)["passed"], t["task_id"]
    t = h.load_tasks()[0]
    assert not h.score(t, f"```python\ndef {t['entry_point']}(*a): return None\n```")["passed"]


def test_sandbox_limits():
    assert h.sandbox_run("while True: pass", timeout=2)["status"] == "timeout"
    assert h.sandbox_run("x = bytearray(2 << 30)\nimport time; time.sleep(5)")["status"] == "memory"
    net = "import socket; socket.create_connection(('1.1.1.1', 80), timeout=3)"
    assert h.sandbox_run(net)["status"] == "fail"
    assert h.sandbox_run("import os; os.fork()")["status"] == "fail"
    import os
    target = os.path.expanduser("~/sandbox_escape_test")
    assert h.sandbox_run(f"open({target!r}, 'w').write('x')")["status"] == "fail"
    assert not os.path.exists(target)
    assert h.sandbox_run("open('ok.txt', 'w').write('x')")["status"] == "pass"
