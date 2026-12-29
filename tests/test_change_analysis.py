"""Recreate the local analysis, including the two poses that actually seat."""

import gzip
import json
from pathlib import Path

import pytest

from atompile import tooth_change as a

DOC = Path("reports/tooth-change.json")
RAW = Path("reports/tooth-change.json.gz")


def test_windows():
    check = a.verify(DOC, RAW)
    assert check["stable_counts"] == {"1": 138, "2": 6}
    assert check["derivative_error_pN_nm"] < 0.00028
    assert check["refinements"] == 144 and check["changed_lag"] == 0
    assert check["refinement_pN_nm"] < 3e-9
    for w in check["windows"]:
        assert all(all(v["usable"]) for v in w["entries"])


def test_rest_of_gear():
    doc = json.loads(DOC.read_bytes())
    records = json.loads(gzip.decompress(RAW.read_bytes()))
    exposures = []
    for row in records:
        b, a0 = row["cuts"][2:]
        exposures.extend((b["at_lags"][3], a0["at_lags"][2]))
    assert len(exposures) == 72
    assert sum(v["gap"] < 0.62 or v["support_nN"] > 8 for v in exposures) == 18
    for index, (active, rest) in enumerate(
        [
            (-177.757, -1157.694),
            (1110.500, 189.518),
            (-111.162, -1114.074),
            (855.175, -38.399),
        ]
    ):
        row = records[9 * index + 4]
        assert row["offset"] == 0
        cut, original = row["cuts"][2:]
        old, new = original["at_lags"][3], cut["at_lags"][2]
        patch = new["group_pN_nm"][0] - old["group_pN_nm"][0]
        full = new["total_pN_nm"][0] - old["total_pN_nm"][0]
        assert patch == pytest.approx(active, abs=0.00051)
        assert full - patch == pytest.approx(rest, abs=0.00051)
        assert full == pytest.approx(doc["windows"][index]["entries"][4]["effect"]["change_pN_nm"])


def test_wrong_tip_fails():
    row = json.loads(gzip.decompress(RAW.read_bytes()))[4]
    row["cuts"][2]["at_lags"][3]["group_pN_nm"][0] += 0.1
    with pytest.raises(ValueError, match="Inconsistent"):
        a.summarize(row, row["cuts"][3]["name"])


def obs(u, g):
    return dict(total_pN_nm=[u, 925.0], group_pN_nm=[g, 0.0])


def test_separation():
    aa, ba, ab, bb = obs(10, 1), obs(8, -1), obs(19, 3), obs(25, 9)
    effect = a.compare(aa, ba, ab, bb)
    assert effect["change_pN_nm"] == 15
    assert effect["cut_pN_nm"] == 2
    assert effect["seat_pN_nm"] == 13
    assert effect["interaction_pN_nm"] == 8
    other = a.compare(bb, ab, ba, aa)
    for key in ("change_pN_nm", "seat_pN_nm", "cut_pN_nm"):
        assert other[key] == -effect[key]
    bb["group_pN_nm"][1] = 7
    with pytest.raises(ValueError, match="Inconsistent"):
        a.compare(aa, ba, ab, bb)


def test_energy():
    r = obs(23, 15)
    r.update(derivatives_pN_nm=[[20, 23], [925, 925]], estimate_pN_nm=[24, 925])
    assert a.difference(r) == 1
    r["estimate_pN_nm"] = [25, 925]
    with pytest.raises(ValueError):
        a.difference(r)
    r["total_pN_nm"] = []
    with pytest.raises(ValueError):
        a.difference(r)


def test_missing_windows():
    with pytest.raises(ValueError, match="intervention"):
        a.analyze("3" * 16, [], [])
