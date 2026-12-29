"""Check a private numerical timing experiment, including both C entry points."""

import copy
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def bench(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    from workshop import profile_rotation

    return profile_rotation


def test_private_builds(bench, tmp_path):
    source = {path: (bench.ROOT / path).read_text() for path in bench.FILES}
    other = bench.alternate(source, bench.HEADER.read_text())
    assert other["gears/contact.c"] == source["gears/contact.c"]
    assert other["transmission/torque.c"] == source["transmission/torque.c"]
    cc = os.environ.get("CC", "cc")
    a = bench.build(tmp_path / "before", source, cc)
    b = bench.build(tmp_path / "after", other, cc)
    # Give a few atoms the opportunity to enter and leave the list. The
    # drivers move in both directions, far past the 0.85 A skin thickness.
    pts = np.array(
        [[7.0, 0, 0, 0], [0, 7, 0, 1], [-7, 0, 0, 0], [0, -7, 0, 1], [0, 0, 0, 0], [7.0, 0, 1.0, 1]]
    )
    for span in (15.0, 21.0, 50.0):
        for rate in (-0.4, 0.4):
            params = dict(
                speed=(11, np.array([[span, 0, 1, 0, 0, 1, 1, 0, rate, 0.02, 100, 1, 1, -rate]])),
                torque=(14, np.array([span, 0, 1, 1, 1, 0, 0, 0.02, 100, 100, 1, 0, rate, -rate])),
            )
            for drive, (width, p) in params.items():
                n = 589  # A three-quarter turn brings another pair of atoms into contact.
                out = np.empty((n + 1, width))
                call, res = bench.compare(a[drive], b[drive], 2, 1, drive=drive)
                end = call(len(pts), pts, len(pts), pts, p, n, out)
                assert end == (1 if span == 15 else n + 1)
                assert res["sha256"] == hashlib.sha256(out[:end].tobytes()).hexdigest()
                assert res["values"] == width * end
                assert res["steps"] == end - 1
                if span == 21:
                    energy = out[:, 5 if drive == "speed" else 6]
                    assert energy[0] != 0 and 0 in energy and energy[-1] != 0
                with pytest.raises(ValueError, match="one integration"):
                    call(len(pts), pts, len(pts), pts, p, n, out)
    assert all((bench.ROOT / path).read_text() == data for path, data in source.items())


def test_change_must_match_once(bench):
    for source in ("missing", "aab"):
        with pytest.raises(ValueError, match="source"):
            bench.replace(source, "a", "b")


@pytest.mark.parametrize("mode", ["sign", "nonfinite", "length"])
def test_different_raw_histories(bench, mode):
    def first(*args):
        args[-1].fill(0.0)
        return 3

    def second(*args):
        out = args[-1]
        out.fill(0.0)
        if mode == "length":
            return 2
        out[1, 2] = np.nan if mode == "nonfinite" else -0.0
        return 3

    call, _ = bench.compare(first, second, 1, 0)
    with pytest.raises(ValueError, match="nonfinite|histories"):
        call(1, None, 2, None, None, 2, np.empty((3, 11)))


def data(bench):
    values = dict(thread=[1, 2, 3], wall=[2, 3, 4])
    row = dict(
        panel="train",
        drive="speed",
        steps=4,
        values=55,
        sha256="a" * 64,
        original=copy.deepcopy(values),
        active=copy.deepcopy(values),
    )
    summary = bench.speedup([row])
    return dict(
        summary=summary,
        panels={"train": dict(summary)},
        by_drive={"speed": dict(summary), "torque": None},
        inputs={"panels": ["train"], "rounds": 3},
        records=[row],
    )


def test_summary_and_request(bench):
    doc = data(bench)
    assert doc["summary"]["active_wall_s"] == 3e-9
    assert doc["summary"]["original_thread_s"] == 2e-9
    a = bench.identity(doc)
    doc["records"][0]["sha256"] = "b" * 64
    assert a != bench.identity(doc)
    for key in ("summary", "panels", "by_drive"):
        with pytest.raises(ValueError, match="timing summary"):
            bench.identity({**doc, key: {}})
    for times in ([1, 2], [0, 2, 3], [-1, 2, 3], [True, 2, 3], [1, 2, np.inf]):
        doc["records"][0]["original"]["thread"] = times
        with pytest.raises(ValueError, match="timing|round"):
            bench.identity(doc)


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(sites=[]),
        dict(sites=[3]),
        dict(sites=[132]),
        dict(sites=[4, 4]),
        dict(letters=["B", "B"]),
        dict(letters=["H"]),
        dict(panels=["test"]),
        dict(runs=True),
        dict(runs=0),
        dict(runs=13),
    ],
)
def test_training_only(bench, kwargs):
    opts = dict(sites=[4], letters=["E"], panels=["train"], runs=1)
    opts.update(kwargs)
    with pytest.raises(ValueError):
        bench.run(None, cc="unused", **opts)


def test_recorded_rotations(bench):
    path = Path("reports/rotation-cost.json")
    if not path.exists():
        pytest.skip("timing report has not been recorded")
    doc = json.loads(path.read_bytes())
    checked = bench.identity(doc)
    for name, digest in checked["sources"].items():
        p = bench.ROOT / name if name in bench.FILES else bench.HEADER.parent / name
        assert hashlib.sha256(p.read_bytes()).hexdigest() == digest
    assert checked["manifest"] == bench.guide.read()["editions"]["shims"]["manifest"]
    assert checked["inputs"] == dict(
        sites=[4, 5], letters=["E", "A"], panels=["train", "resolution"], rounds=2
    )
    assert len(checked["records"]) + len(checked["unseated"]) == 64
    for r in checked["records"]:
        width = 11 if r["drive"] == "speed" else 14
        assert r["values"] == (r["steps"] + 1) * width
        assert 0 <= r["steps"] <= r["requested"]
        assert len(bytes.fromhex(r["sha256"])) == 32
