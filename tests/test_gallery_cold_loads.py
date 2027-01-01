"""Every complete start requires five paired passes with a shared launch id."""

import json
from copy import deepcopy
from pathlib import Path

import pytest

from scripts.workshop import gallery_cold_loads as card


def complete():
    return dict(
        ok=True,
        passed=True,
        blocked=False,
        rejected=[],
        status="completed",
        work_eV=32.5,
        uniform_eV=24.5,
        power_nW=6.5,
        mean_torque_pN_nm=850,
        supply_eV=79,
    )


def test_step_mismatch_and_distinct_ids():
    q = card.record(complete())
    rows = [[[list(q), list(q)] for _ in range(5)] for _ in range(128)]
    assert card.coverage(rows) == ([128] * 5, list(range(128)))
    for j in range(5):
        rows[j * 2][j][j % 2] = card.record(
            dict(complete(), ok=False, passed=False, rejected=["support", "clearance"])
        )
    totals, ids = card.coverage(rows)
    assert totals == [127] * 5 and set(range(128)) - set(ids) == {0, 2, 4, 6, 8}
    for test in [
        rows[:-1],
        rows[:12] + [rows[12][:-1]] + rows[13:],
        rows[:-1] + [[[q] for _ in range(5)]],
    ]:
        with pytest.raises(ValueError):
            card.coverage(test)


def test_explained_failures():
    high = dict(complete(), ok=False, blocked=True, supply_eV=80.5)
    assert card.record(high)[:3] == [False, "completed", ["supply"]]
    assert not high["rejected"]
    assert card.record(dict(complete(), supply_eV=80))[0]
    stopped = dict(status="unseated", ok=False, blocked=False, passed=False, rejected=["clearance"])
    assert card.record(stopped) == [False, "unseated", ["clearance"]] + [None] * 5
    for change in (
        {"supply_eV": 80.01},
        {"supply_eV": True},
        {"supply_eV": None},
        {"ok": False},
        {"power_nW": float("nan")},
        {"rejected": ["support"]},
        {"status": "unseated"},
        {"uniform_eV": 33},
        {"status": "<tag>"},
    ):
        with pytest.raises(ValueError):
            card.record(complete() | change)


def test_pinned_engine_and_reference_counts():
    card.require(card.PINS)
    spec = json.loads(card.PLAN.read_bytes())
    card.require(spec["sources"])
    assert list(card.WHEELS) == [
        spec["entries"]["cold"],
        spec["references"]["previous"],
        spec["entries"]["equal"],
        spec["references"]["uniform"],
    ]
    refs = json.loads(Path("reports/cut-loads.json").read_bytes())["scores"]
    assert [refs[w]["robust"] for w in card.WHEELS[1::2]] == [71, 81]
    assert card.loads.CODE[63] == (7, "torque", "cold_reverse")
    assert card.loads.CODE[30] == (3, "torque", "cold_forward")


@pytest.mark.skipif(
    not card.OUT.exists() and not card.DATA.exists(), reason="Awaiting five-load measurements"
)
def test_full_record():
    report = json.loads(card.OUT.read_bytes())
    assert report["program"] == card.digest(Path(card.__file__))
    card.require(report["sources"])
    expected = json.loads(card.g.OUT.read_bytes())["scores"]
    raw = card.DATA.read_bytes()
    assert raw.startswith(card.PREFIX) and raw.endswith(b";\n") and b"<" not in raw
    data = json.loads(raw[len(card.PREFIX) : -2])
    assert report["sha256"] == card.digest(card.DATA) and report["bytes"] == len(raw)
    assert data["sources"] == report["sources"]
    assert data["starts"] == list(map(list, card.loads.CODE))
    assert data["columns"] == list(card.COLUMNS)
    assert data["steps_fs"] == [5, 1.25] and data["loads_pN_nm"] == [650, 787.5, 925, 1062.5, 1200]
    assert card.figures(data["wheels"], data["sources"]) == raw
    assert report["measurements"] == 5120 and report["pairs"] == 4 and report["atoms"] == 13880
    assert report["complete"] == [expected[w]["robust"] for w in card.WHEELS]
    assert report["nominal"] == list(card.NOMINAL)
    for w, record in zip(card.WHEELS, data["wheels"], strict=True):
        assert w == record["pattern"]
        counts, ids = card.coverage(record["starts"])
        assert counts == expected[w]["counts"] == record["counts"]
        assert [data["starts"][i] for i in ids] == expected[w]["throughout"]
        for j, mask in enumerate(expected[w]["load_masks"]):
            for i, band in enumerate(record["starts"]):
                assert bool(int(mask, 16) & (1 << i)) == all(v[0] for v in band[j])
                for row in band[j]:
                    assert row[0] == (row[1] == "completed" and not row[2])
                    if row[0]:
                        assert 0 < row[5] <= 80
                        assert 0 < row[6] <= row[4] + 1e-10
    broken = deepcopy(data["wheels"])
    broken[0]["driver"] = "0" * 64
    with pytest.raises(ValueError):
        card.figures(broken, data["sources"])
    with pytest.raises(ValueError):
        card.figures(data["wheels"], dict(test="</script>"))
