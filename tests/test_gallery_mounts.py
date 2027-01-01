"""Verify the launch display, assembly hash and complete sweep from the public archive."""

import base64
import hashlib
import json
import math
from collections import Counter
from copy import deepcopy

import pytest

from scripts import gallery_mounts as g


def fixture():
    body = g.FILE.read_bytes()
    assert body.startswith(g.PREFIX) and body.endswith(b";\n")
    return json.loads(body[len(g.PREFIX) : -2])


def test_recover_every_byte():
    data, receipt = g.bundle(g.read_parts())
    assert data == g.FILE.read_bytes()
    assert g.encode(receipt) + b"\n" == g.REVIEW.read_bytes()
    assert hashlib.sha256(data).hexdigest() == receipt["sha256"]
    assert receipt["starts"] == 2496 and receipt["bytes"] == len(data) <= g.LIMIT
    assert (receipt["atoms"], receipt["bonds"], receipt["settings"]) == (48397, 73004, 39)


def test_cross_check_public_ranks_and_angular_indices():
    doc = g.view.read(g.view.SCORES, g.PIN)
    obj = fixture()
    assert obj["rigs"][obj["original"]] == [81.5, -5.75]
    assert len(set(map(tuple, obj["rigs"]))) == 39
    assert [p["key"] for p in obj["drawings"]] == list(g.view.LABELS)
    for wheel in obj["drawings"]:
        name = wheel["key"]
        assert wheel["mass"] == doc["drawings"][name]["mass_mDa"]
        assert wheel["selected"] == doc["rankings"][name][0]["index"]
        for r in doc["rankings"][name]:
            i = r["index"]
            assert r["placement_A"] == obj["rigs"][i]
            rows = wheel["groups"][i]
            assert [v["position"] for v in rows] == list(range(0, 16, 2))
            launches = [v for row in rows for v in row["starts"]]
            assert len(launches) == 16
            assert r["passing"] == sum(v["passed"] for v in launches)
            assert r["two_way"] == sum(all(v["passed"] for v in row["starts"]) for row in rows)
            assert r["work_eV"] == math.fsum(v["credit"] for v in launches)
            assert r["failed_checks"] == Counter(x for row in launches for x in row["faults"])
            for v in launches:
                assert v["passed"] == (not v["faults"])
                assert v["credit"] == (v["work"] if v["passed"] else 0)
                if "trace" in v:
                    assert len(bytes.fromhex(v["trace"])) == 32 and 0 < v["ps"] <= 672
            for row in rows:
                j = row["position"]
                assert row["driver"] == (j % 8) * math.tau / 8
                if row["output"] is None:
                    assert all(v["faults"] == ["unseated"] for v in row["starts"])
                else:
                    angle = (row["output"] - math.pi) * 8 / math.pi - 0.5
                    assert abs(angle - (5 - j) % 16) < 0.35


@pytest.mark.parametrize("column", ["z", "xyz", "bonds"])
def test_corrupt_gears(column):
    parts = deepcopy(g.read_parts())
    row = parts[-1]
    raw = bytearray(base64.b64decode(row[column]))
    raw[0] ^= 1
    row[column] = base64.b64encode(raw).decode()
    with pytest.raises(ValueError):
        g.check_parts(parts, g.view.read(g.view.PLAN, g.view.RULE))


def test_release_frame_matches_every_atom():
    import numpy as np

    from scripts import check_mount_poses as q

    points = np.array([[1, 0, 4], [0, 2, -3]], dtype=float)
    other = q.transform(points, math.pi / 2, 80.5, -5.75)
    expected = np.array([[80.5, 1, -1.75], [78.5, 0, -8.75]])
    assert q.compare(other, expected) < 1e-13
    for changed in (other[:-1], other[::-1], other + 1e-6, other * np.nan):
        with pytest.raises(ValueError):
            q.compare(changed, expected)
