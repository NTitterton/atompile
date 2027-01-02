"""Only the frozen ballot can authorize a test panel. Require both orders and the control."""

import gzip

import numpy as np
import pytest

from nanollm.workshop import marker_refinement as proc


def test_no_vote_no_work(monkeypatch, tmp_path):
    def reject(pin):
        raise ValueError("No ballot")

    monkeypatch.setattr(proc.score, "locked", reject)
    with pytest.raises(ValueError, match="No ballot"):
        proc.launch("measure", "a" * 64, tmp_path, tmp_path / "fields", 3, 0)
    assert not list(tmp_path.iterdir())


def test_replay_without_traversal_directories(monkeypatch, tmp_path):
    g, d, r = proc.score, proc.d, proc.r
    pin = "c" * 64
    questions = sorted(r.p.design(r.settings()["sources"][str(d.PLAN)])["test"], key=d.holes)
    actions = {k: ["00"] * 480 for k in g.METHODS}
    words = g.roster(questions, actions)
    ballot = dict(
        forms=questions,
        actions=actions,
        words=words,
        launches=1280 * len(words),
        coarse={k: dict(credits=[0] * 480) for k in g.METHODS},
    )
    row = r.score.Result((0,) * 5, np.empty((0, 3), np.int64), "a" * 64).pack()
    data = {w: {s: row for s in r.STEPS} for w in words}
    monkeypatch.setattr(proc.score, "locked", lambda code: ballot)
    monkeypatch.setattr(g, "REPORT", tmp_path / "summary.json")
    monkeypatch.setattr(g, "TAPE", tmp_path / "summary.json.gz")
    monkeypatch.setattr(proc.practice.fine, "collect", lambda root, words, stamp: data)
    monkeypatch.setattr(proc, "source", lambda pin: dict(plan=pin, protocol=g.PIN))
    seen = []
    monkeypatch.setattr(proc.runner, "control", lambda w, s: seen.append(w))
    proc.collect("record", pin, tmp_path, 1.0)
    report = proc.digest(g.REPORT)
    assert g.checked(report)["against"]["local"]["tie"] == 480
    assert g.REPORT.is_file() and gzip.decompress(g.TAPE.read_bytes()) == d.encode(data)

    def forbidden(*args):
        raise AssertionError("Check cannot require private files")

    monkeypatch.setattr(proc.practice.fine, "collect", forbidden)
    proc.collect("check", pin, tmp_path, 1.0, report)
    assert seen == [d.REFERENCE, d.REFERENCE]
    with pytest.raises(ValueError):
        proc.collect("record", pin, tmp_path, 1.0)
    with pytest.raises(ValueError):
        proc.collect("check", pin, tmp_path, 1.0)
    g.TAPE.write_bytes(b"corrupt")
    with pytest.raises(ValueError):
        proc.collect("check", pin, tmp_path, 1.0, report)
