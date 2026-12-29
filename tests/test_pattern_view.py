"""Recover the drawing and readings from the actual offline editor."""

import base64
import json
import math
from pathlib import Path

import numpy as np
import pytest

from scripts.workshop import pattern_view as v


def unpack(text, dtype="<i2"):
    return np.frombuffer(base64.b64decode(text, validate=True), dtype=dtype)


@pytest.fixture(scope="module")
def data():
    text = v.OUTPUT.read_text()
    assert len(text) < 550_000 and "fetch(" not in text and "<script src" not in text
    src = Path(v.__file__).with_suffix(".html").read_text()
    start, end = src.split("{{TEETH}}")
    assert text.startswith(
        start.replace("{{CREDIT}}", v.html.escape(v.resources.MOORE_NOTICE.read_text()))
    )
    payload = json.loads(
        text.split('<script id="sample" type="application/json">')[1].split("</script>")[0]
    )
    assert text.endswith(
        end.replace("{{CREDIT}}", v.html.escape(v.resources.MOORE_NOTICE.read_text()))
    )
    assert (
        payload["sources"][v.REPORT.name] == v.CENSUS
        and payload["sources"][v.p.PICKS.name] == v.scan.PICK
    )
    return payload


def test_costs(data):
    vals = unpack(data["ticks"], "<i4")
    assert len(vals) == 31232 and int(np.abs(vals).max()) ** 2 * 512 < 2**53
    assert len(data["cases"]) == 20
    for code, actual in data["cases"].items():
        start = loss = 0
        for teeth in data["teeth"]:
            n = 4 ** len(teeth)
            j = int("".join(code[k] for k in teeth), 4)
            loss += int(vals[start + j]) ** 2 + int(vals[start + n + j]) ** 2
            start += n * 2
        assert start == len(vals) and loss == actual["loss"]
        shift = np.array(data["shift"]) + np.array(data["delta"])[
            np.arange(16), list(map(int, code))
        ].sum(0)
        assert math.hypot(*shift) == pytest.approx(actual["shift"], abs=2e-11)
    worst = list(map(int, data["worst"]))
    assert (
        math.hypot(
            *(np.array(data["shift"]) + np.array(data["delta"])[np.arange(16), worst].sum(0))
        )
        > 0.05
    )


def test_drawing_and_cached_patch(data):
    fixed = unpack(data["fixed"]).reshape(9170, 4)
    links = unpack(data["bonds"], "<u2").reshape(13581, 2)
    scale = data["scale"]
    assert scale == 500 and len(data["options"]) == 16
    for digit in range(4):
        arms = [row[digit] for row in data["options"]]
        pose = np.vstack([fixed] + [unpack(t["x"]).reshape(12, 4) for t in arms])
        edges = np.vstack([links] + [np.array(t["edges"]) for t in arms])
        assert pose.shape == (9362, 4) and len(edges) == 13581 + 16 * 13
        degree = np.bincount(edges.ravel(), minlength=len(pose))
        np.testing.assert_array_equal(degree, np.where(pose[:, 0] == 1, 1, 4))
        for i, t in enumerate(arms):
            local = np.unique(t["edges"])
            xy = pose[local, 1:3] / scale
            angle = math.pi * i / 8
            target = np.array([math.cos(angle), math.sin(angle)]) * 51
            assert np.abs(xy - target).max() + 0.84 + 0.1 < 6
            carbon = pose[len(fixed) + 12 * i : len(fixed) + 12 * i + 12, 0]
            assert (carbon == 6).sum() == 2
    with pytest.raises(ValueError, match="pack"):
        v.encode([1.02], "<i2")
