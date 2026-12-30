"""Separate four retrospective repairs from all original policy choices."""

import copy
import json
from pathlib import Path

import numpy as np
import pytest

from atompile import steady_patch as a


@pytest.fixture(scope="module")
def runner():
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(Path("scripts").resolve()))
        from workshop import steady_patch as bench

        yield bench


def test_select():
    paths = [
        Path(p)
        for p in (
            "configs/steady-patch.json",
            "reports/return-exchange-screen.json",
            "reports/rim-patch.json",
        )
    ]
    cfg, screen, observations = [json.loads(p.read_bytes()) for p in paths]
    assert a.select(cfg, screen, observations) == [16, 19, 20, 87]
    other = copy.deepcopy(screen)
    other["finalists"].append(16)
    with pytest.raises(ValueError):
        a.select(cfg, other, observations)
    observations["rows"][28].update(valid=True, passed=True)
    screen["readings"][28]["passed"] = True
    with pytest.raises(ValueError):
        a.select(cfg, screen, observations)


def test_locations():
    sha = "a" * 64
    item = dict(state=sha, xyz=np.arange(87).reshape(29, 3).tolist())
    assert len(a.lengths(item, sha)) == 406
    with pytest.raises(ValueError):
        a.lengths(item, "b" * 64)
    with pytest.raises(ValueError):
        a.lengths(dict(item, xyz=item["xyz"][:-1]), sha)
    with pytest.raises(ValueError):
        a.markers(dict(zero=sha, release=sha, scale_A=0.071159), dict(zero=item, release=item))


def test_every_axis():
    record = dict(state_sha256="a" * 64)
    off = dict(record=record)
    row = dict(
        magnitude=875, zero=off, loads={a.s.key(*k): dict(**off, release=off) for k in a.s.AXES}
    )
    entries = list(a.entries(row))
    assert (
        len(entries)
        == len(set(k for k, _, _ in entries))
        == len(set(p for _, p, _ in entries))
        == 17
    )
    assert ("04-.off", "04/-875.off.bin", record) in entries
    with pytest.raises(ValueError):
        a.inspect(row, {}, None, None)
    rng = np.random.default_rng(90)
    x = rng.normal(size=(29, 3))
    y = x + rng.normal(size=(29, 3))
    points = {tag: dict(state="a" * 64, xyz=x.tolist()) for tag, _, _ in entries}
    points["04-.off"]["xyz"] = y.tolist()
    results = a.inspect(row, points, a.patch.lengths(x), a.patch.lengths(y))
    assert results["04-.off"]["shape"] == "B" and results["zero"]["shape"] == "A"
    row["loads"]["04-"]["release"] = None
    with pytest.raises(ValueError):
        a.inspect(row, points, a.patch.lengths(x), a.patch.lengths(y))
    del points["04-.off"]
    assert (
        a.inspect(row, points, a.patch.lengths(x), a.patch.lengths(y))["04-.off"]["shape"]
        == "missing"
    )


def test_final(runner):
    if not runner.OUT.exists():
        pytest.skip("Need repeated steady tests")
    inputs = runner.setup()
    payload = runner.op.archive(runner.RAW, None, False)
    result = runner.report(inputs, payload)
    assert result == json.loads(runner.OUT.read_bytes())
    assert result["tests"] == 96 and set(result["steady"]) <= set(result["full"])
    assert sorted(map(int, result["bodies"])) == list(a.MOVES)
    key = next(iter(payload["patches"]["high"]))
    del payload["patches"]["high"][key]["zero"]
    with pytest.raises(ValueError):
        runner.report(inputs, payload)
