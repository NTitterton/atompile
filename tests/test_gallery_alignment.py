"""Audit visual poses, the support series and the two-step grades separately."""

import base64
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pytest

from scripts.workshop import gallery_alignment as g


def trace_fixture(length, peak):
    a = np.zeros((length + 1, 14), dtype="<f8")
    a[:, 0] = np.arange(length + 1) * g.DT
    a[:, 1] = a[:, 0] * 0.01
    a[:, 2] = g.BIAS - a[:, 1] * 0.5
    a[peak, 7:10] = [1, 2, -3]
    end = a[-1].tolist()
    top = a[peak].tolist()
    metrics = dict(steps=length, elapsed_ps=end[0], peak_reaction_nn=g.api.force(top))
    row = dict(
        initial=a[0].tolist(),
        intervals=[dict(end=end, peak=top, result=metrics)],
        trace=hashlib.sha256(a).hexdigest(),
    )
    return a, row


def test_samples_belong_to_the_trace():
    g.settings()
    assert len(g.cases()) == 448
    a, row = trace_fixture(g.STRIDE + 21, 928)
    assert g.indices(row) == [0, 928, g.STRIDE, g.STRIDE + 21]
    raw = g.pack(a, row, 15)
    decoded = g.unpack(raw, row, 15)
    assert decoded[0].tolist() == [0, 7 * math.pi / 4, 0, 0]
    assert decoded[1, 3] == g.api.force(row["intervals"][0]["peak"])
    assert decoded[2, 2] == a[g.STRIDE, 2] - g.BIAS
    assert decoded[-1, 0] == a[-1, 0]
    a[12, 1] += 1e-14
    with pytest.raises(ValueError, match="Trajectory"):
        g.pack(a, row, 15)
    with pytest.raises(ValueError, match="endpoint"):
        g.unpack(raw, row, 0)
    with pytest.raises(ValueError):
        g.unpack(raw[:-8], row, 15)


@pytest.mark.parametrize("peak", [0, 136, g.STRIDE])
def test_peak_on_a_boundary(peak):
    a, row = trace_fixture(g.STRIDE, peak)
    b = g.unpack(g.pack(a, row, 8), row, 8)
    assert len(b) == (3 if peak == 136 else 2)
    assert b[0, 1] == 0
    assert np.all(b[1:, 0] > b[:-1, 0])
    broken = b.copy()
    broken[0, 0] = np.nan
    with pytest.raises(ValueError, match="times"):
        g.unpack(base64.b64encode(broken.tobytes()).decode(), row, 8)


def test_extension_cannot_hide_an_early_stop():
    _, row = trace_fixture(121, 111)
    row["intervals"] *= 2
    with pytest.raises(ValueError, match="length"):
        g.indices(row)
    _, row = trace_fixture(124, 31)
    row["intervals"][0]["peak"][0] = 132
    with pytest.raises(ValueError, match="Peak outside"):
        g.indices(row)


def test_reconstruct_angular_offsets():
    if not g.study.f.parts.REFERENCE.exists():
        pytest.skip("Need the original CAD")
    g.controls()


def test_compare_public_sequence():
    if not g.RECEIPT.exists():
        pytest.skip("Requires completed fine-step replay")
    receipt = json.loads(g.RECEIPT.read_bytes())
    assert receipt["script"] == g.digest(Path(g.__file__))
    assert g.digest(g.OUT) == receipt["sha256"]
    assert g.OUT.stat().st_size == receipt["bytes"] <= g.MAX_BYTES
    assert receipt["protocol"] == g.PIN and receipt["source"] == g.digest(g.study.OUT)
    assert g.digest(g.study.RAW) == receipt["archive"]
    raw = g.study.store.read(g.study.RAW, g.study.store.LIMIT)
    rows = {tuple(q["key"]): q["rows"] for q in raw["groups"]}
    doc = g.existing(g.OUT, g.PREFIX)
    assert doc["source"] == receipt["source"]
    imgs = g.public_frames(doc)
    assert g.sha(list(imgs.values())) == receipt["frames"]
    count = 0
    by_angle = {}
    for key, run in zip(g.cases(), doc["runs"], strict=True):
        name, j, step, d, setting = key
        assert (run["drawing"], run["position"], run["direction"], run["setting"]) == (
            name,
            j,
            d,
            setting,
        )
        samples = g.unpack(run["frames"], rows[key[:4]][setting], j)
        count += len(samples)
        assert set(run["grades"]) == set(g.api.PANELS)
        for dt, status in run["grades"].items():
            source = rows[name, j, dt, d][setting]
            assert status["trace"] == source["trace"]
            for window, orig in zip(status["windows"], source["intervals"], strict=True):
                assert window["peak_ps"] == orig["peak"][0]
                assert window["peak_nN"] == g.api.force(orig["peak"])
                assert window["ok"] == (not window["reasons"])
            assert status["passed"] == (
                len(status["windows"]) == 3 and all(w["ok"] for w in status["windows"])
            )
        assert run["passed"] == all(s["passed"] for s in run["grades"].values())
        by_angle.setdefault((name, setting), set())
        if run["passed"]:
            by_angle[name, setting].add((j, d))
    assert count == receipt["samples"]
    labels = json.loads(g.study.OUT.read_bytes())["grades"]
    for (name, setting), passed in by_angle.items():
        windows = labels[name]["through_window"][setting]
        failed = {tuple(k) for w in windows for k in w["newly_failed"]}
        expected = {(j, d) for j in range(g.api.POS) for d in g.api.COLD} - failed
        assert expected == passed
    if g.study.f.parts.REFERENCE.exists():
        g.write("check", g.panel(receipt["source"], False), None, 0)
