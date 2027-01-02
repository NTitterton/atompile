"""Test both traversals, including all 19 score arrays per group."""

import hashlib

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("tokenizers")

from nanollm.workshop import separate_choices as runner  # noqa: E402

c = runner.study
d = c.d


def test_verify_both_directions():
    groups = [dict(tokens=dict(rows=16), index=i) for i in range(8)]
    checks = {"forward": {}, "reverse": {}}
    job = dict(sample=True)
    raw = {}
    rng = np.random.default_rng(191)
    for i, g in enumerate(groups):
        key = str(i)
        raw[key] = c.paired.pack(
            {k: rng.standard_normal((16, 32), dtype=np.float32) for k in c.PLAYERS}, c.PLAYERS, 16
        )
        for phase in checks:
            reverse = phase == "reverse"
            checks[phase][key] = dict(
                job=d.stamp(job),
                index=i,
                reverse=reverse,
                players=c.paired.order(c.PLAYERS, reverse),
                batches=[0],
                scores=d.stamp(raw[key]),
                prefix=dict(plan=g, sha256=hashlib.sha256(bytes([i])).hexdigest()),
                seconds=0.5,
            )
    scores = c.paired.verify(job, groups, c.PLAYERS, raw, checks)
    assert set(scores) == set(c.PLAYERS)
    assert all(v.shape == (128, 32) for v in scores.values())
    checks["reverse"]["1"]["prefix"]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="activations"):
        c.paired.verify(job, groups, c.PLAYERS, raw, checks)


def test_record_limits(monkeypatch, tmp_path):
    fake = ({}, [], [], None, None, None)
    monkeypatch.setattr(runner.engine, "collect", lambda *args: ({"scores": "x" * 11}, {}))
    monkeypatch.setattr(c, "LIMIT", 10)
    with pytest.raises(ValueError, match="byte allowance"):
        runner.record(tmp_path, fake, tmp_path / "summary", tmp_path / "scores", None, False, 0.0)
    assert not list(tmp_path.iterdir())
