"""Check payment, the game boundary and the browser format against the published sweeps."""

import base64
import io
import json
import subprocess
import sys
from pathlib import Path

import pytest

from examples.benchmark import one_sweep as env


@pytest.fixture(scope="module")
def screen():
    return env.load()


def encoded(num, n=16):
    return base64.b64encode(num.to_bytes(n, "little")).decode()


def mock(old, answers):
    return dict(
        drafts=[["0" * 16, encoded(old), encoded(0), encoded(answers, 16 * 48)]],
        starts=[[i // 8, "speed", "cold_forward"] for i in range(128)],
        order=[],
        fine=[],
        pins={},
    )


def test_worked_example(screen):
    g = env.replay(screen, 421, "league", 47)
    assert len(g.calls) == 47 and g.active == 30 and g.gain == 125
    assert g.done is None and g.proof is None
    assert g.status()["selected"] == g.word
    with pytest.raises(ValueError):
        g.comparison()
    with pytest.raises(ValueError):
        g.packed()
    g = env.replay(screen, 421, "league", 127)
    assert not g.done
    assert g.step(30, 64) == dict(
        number=128, edit=30, start=64, passed=True, rejected=None, done="verified", reward=1
    )
    assert g.proof == (30, 125)
    assert g.status()["selected"] == "3122111001012221"
    assert g.comparison() == {"20": dict(gained=[14, 125], lost=[], same_witness=True)}
    with pytest.raises(ValueError):
        g.step(30, 14)


def test_manual_and_pipe(screen):
    g = env.Sweep(screen, 421)
    observations = g.start()
    assert set(observations) == {
        "version",
        "draft",
        "word",
        "brake_pN_nm",
        "step_fs",
        "budget",
        "working",
        "reserve",
        "starts",
        "done",
    }
    assert len(observations["working"]) == 112
    order = [125] + observations["working"]
    actions = iter(order)

    def choose(initial, last):
        assert initial == observations
        if last:
            assert last["passed"] and last["reward"] == 0 and last["done"] is None
            assert last["start"] == order[last["number"] - 1]
        return 30, next(actions)

    a = env.play(screen, 421, choose)
    assert a.proof == (30, 125) and len(a.calls) == 113
    messages = b"".join((json.dumps(dict(edit=30, start=s)) + "\n").encode() for s in order)
    out = io.StringIO()
    b = env.exchange(screen, 421, io.BytesIO(messages), out)
    rows = list(map(json.loads, out.getvalue().splitlines()))
    assert rows[0] == observations
    assert len(rows) == 114 and sum(d["reward"] for d in rows[1:]) == 1
    assert rows[-1]["done"] == "verified" and rows[-1]["reward"] == 1
    assert a.packed() == b.packed()
    assert env.validate(screen, env.canonical(a.record()).encode()).proof == b.proof
    observations["starts"][0][0] = 777
    observations["working"].clear()
    assert g.start()["starts"][0][0] == 0 and len(g.start()["working"]) == 112


def test_no_retry_or_witness_shopping():
    # Two working poses, two alternative gains and a loss on edit 0.
    g = env.Sweep(mock(3, (1 << 2) | (1 << 3) | (env.PANEL << 128)), 0)
    assert g.step(0, 2)["passed"]
    for query in ((0, 2), (0, 3), (1, 1), (True, 0), (0, 1.0), (0, 128), (48, 0), (-1, 1)):
        with pytest.raises(ValueError):
            g.step(*query)
        assert len(g.calls) == 1 and g.active == 0 and g.gain == 2
    assert g.step(0, 1)["rejected"] == "loss"
    assert g.active is None and g.gain is None
    with pytest.raises(ValueError):
        g.step(0, 0)
    assert g.step(1, 1)["passed"] and g.step(1, 2)["passed"]
    assert g.step(1, 0)["done"] == "verified" and g.proof == (1, 2)


def test_limits_and_empty_drafts():
    g = env.Sweep(mock(env.PANEL, 0), 0)
    assert g.done == "perfect" and not g.calls and g.status()["score"] == 0
    with pytest.raises(ValueError):
        g.step(0, 0)
    g = env.Sweep(mock(0, 1), 0)
    assert g.step(0, 0)["done"] == "verified" and g.proof == (0, 0)
    g = env.Sweep(mock(1, 0), 0)
    for i in range(48):
        assert g.step(i, 0)["rejected"] == "loss"
    assert g.done == "exhausted"
    g = env.Sweep(mock(env.PANEL - 1, 0), 0)
    assert g.step(0, 0)["rejected"] == "no_gain"
    g = env.Sweep(mock(env.PANEL - 1, env.PANEL << 128), 0)
    g.step(0, 1)
    for i in range(127):
        g.step(1, i)
    assert g.done == "budget" and g.proof is None and g.status()["selected"] == g.word
    with pytest.raises(ValueError):
        g.step(1, 127)


def test_fine_steps(screen):
    a = env.replay(screen, 1, "neighbors")
    assert a.proof == (36, 93) and all(r["same_witness"] for r in a.comparison().values())
    b = env.replay(screen, 2, "league")
    assert b.proof == (21, 109)
    for step in ("5", "1.25"):
        assert b.comparison()[step] == dict(gained=[101], lost=[], same_witness=False)


@pytest.mark.parametrize("stop", [0, 14, 15, 47, 127, 128])
def test_log_and_partial(screen, stop):
    g = env.replay(screen, 421, "league", stop)
    log = g.record("league", env.METHOD.replace("main", "c" * 40))
    seen = env.validate(screen, json.dumps(log).encode())
    assert seen.calls == g.calls and seen.proof == g.proof
    for k, value in {
        "method": "https://invalid.test/",
        "team": "no such team",
        "draft": True,
        "confirmed": int(log["confirmed"]),
        "solution": {},
        "version": "other",
        "evidence": {},
        "extra": 0,
    }.items():
        with pytest.raises(ValueError):
            env.validate(screen, json.dumps(log | {k: value}).encode())
    if not stop:
        return
    first = log["calls"][0]
    for k, value in {
        "pass": not first["pass"],
        "start": False,
        "number": True,
        "original": 1,
        "word": g.word,
        "edit": 30,
        "setting": [],
    }.items():
        with pytest.raises(ValueError):
            env.validate(
                screen,
                json.dumps(log | {"calls": [first | {k: value}] + log["calls"][1:]}).encode(),
            )
    with pytest.raises(ValueError):
        env.validate(screen, json.dumps(log | {"team": "base"}).encode())


@pytest.mark.parametrize(
    "s",
    [
        b"{}",
        b'{"edit":1,"start":1.0}',
        b'{"edit":1,"start":true}',
        b'{"edit":0,"start":0,"start":1}',
        b"[1,2]",
        b'{"edit":NaN,"start":0}',
        b" " * 1025,
        b"[ " * 3000,
        b"\xff",
    ],
)
def test_input_bounds(s, screen):
    with pytest.raises(ValueError):
        env.exchange(screen, 421, io.BytesIO(s), io.StringIO())
    with pytest.raises(ValueError):
        env.validate(screen, s)


def test_file_bound(tmp_path):
    f = tmp_path / "sweeps.js"
    f.write_bytes(b"window.nanoSweeps={};\n")
    with pytest.raises(ValueError):
        env.load(f)
    with pytest.raises(ValueError):
        env.limited(f, 5)
    link = tmp_path / "copy"
    link.symlink_to(f)
    with pytest.raises(ValueError):
        env.limited(link, 500)


def test_archived(screen):
    league = env.recount(screen, "league")
    assert league["verified"] == 488 and league["calls"] == 249959 and league["last"] == 8
    for name in screen["order"]:
        for j in (0, 1, 2, 31, 32, 421, 2047):
            g = env.replay(screen, j, name)
            assert g.done and len(g.packed()) == 256
            assert (
                env.validate(screen, env.canonical(g.record(name)).encode()).status() == g.status()
            )
    for n in (-1, 2048, False, 2.0):
        with pytest.raises(ValueError):
            env.Sweep(screen, n)


def test_cli(tmp_path):
    def run(*args, ok=True):
        p = subprocess.run(
            [sys.executable, "-ISB", str(Path(env.__file__).resolve()), *args],
            cwd=tmp_path,
            capture_output=True,
            text=True,
        )
        assert p.returncode == (0 if ok else 2), p.stderr
        if ok:
            return json.loads(p.stdout)

    path = tmp_path / "game.json"
    assert run("show", "421")["draft"] == 421
    value = run("replay", "421", "league", "--stop", "47", "--save", path)
    assert run("check", path) == value
    run("replay", "421", "league", "--save", path, ok=False)
    assert run("check", path) == value
    run("replay", "421", "fake", ok=False)
    run("replay", "421", "league", "--stop", "-1", ok=False)
