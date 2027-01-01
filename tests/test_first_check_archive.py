"""Count the cost of each attempt a second way, including budget truncation."""

import gzip
import json
from pathlib import Path

import pytest

from scripts.workshop import first_check as study

f = study.f


@pytest.fixture(scope="module")
def panel():
    data = f.game.load()
    return data, study.panels(data)


def test_sources():
    plan = study.settings()
    assert len(plan["policies"]) == 14 and plan["main"] == "gpt-oss/league"
    assert plan["variants"] == ["neither", "designer", "tester", "both"]


@pytest.mark.parametrize("descending", [False, True])
@pytest.mark.parametrize("hint", [True, False])
def test_full_panel(panel, descending, hint):
    data, screens = panel
    moves = [i % 48 for i in range(len(screens))]
    checks = []
    for i, (ok, _, _) in enumerate(screens):
        live = f.game.indices(ok)
        checks.append([live[(i + 13 * j) % len(live)] for j in range(48)])
    if not hint:
        checks = None
    meta, rows = study.entry(data, screens, moves, checks, reverse=descending, backwards=hint)
    assert meta["verified"] == meta["first"] + meta["later"] == sum(r[2] >= 0 for r in rows)
    assert meta["calls"] <= 128 * 2048


@pytest.mark.parametrize("dec", [False, True])
def test_independent_termination(dec):
    full = study.FULL
    blank = (0, 0, [0] * 48)
    assert study.whole(blank, None, None, dec) == (128, 1, -1, -1)
    assert study.whole((full, 1, [1] * 48), None, None, dec) == (0, 0, -1, -1)
    assert study.whole((1, 1, [0] * 48), None, [0] * 48, dec) == (48, 48, -1, -1)
    one = full ^ (1 << 35)
    assert study.whole((one, 3, [full] * 48), 12, None, dec) == (128, 1, 12, 35)
    ab = [full] * 48
    ab[0 if not dec else 47] = 0
    assert study.whole((one, 3, ab), None, [0] * 48, dec) == (128, 2, -1, -1)


def test_pairing():
    a = [(128, 1, 2, 5), (128, 4, -1, -1), (23, 2, 0, 1), (128, 2, -1, -1)]
    b = [(128, 1, 2, 5), (115, 4, 6, 4), (128, 2, -1, -1), (128, 3, -1, -1)]
    assert study.compare(a, b) == dict(
        common=1,
        gained=1,
        lost=1,
        neither=1,
        net=0,
        extra_calls=92,
        extra_attempts=1,
        changed_solution=0,
    )
    with pytest.raises(ValueError):
        study.compare(a, b[1:])


@pytest.mark.skipif(not study.OUT.exists(), reason="Await the complete two-model answer sets")
def test_published():
    plan = study.settings()
    report = json.loads(study.OUT.read_bytes())
    assert report["code"] == study.digest(Path(study.__file__).read_bytes())
    assert report["actor"] == study.digest(Path(f.__file__).read_bytes())
    payload = gzip.decompress(study.RAW.read_bytes())
    assert study.digest(payload) == report["archive"]
    assert report["source"] == study.digest(study.grades.SCORE.read_bytes())
    runs = json.loads(payload)
    assert set(runs) == set(plan["orders"])
    for schedule, detail in runs.items():
        values = report["schedules"][schedule]
        only = detail.pop("neither")
        assert set(detail) == set(plan["policies"])
        assert len(only) == 2048 and values["neither"]["calls"] == sum(v[0] for v in only)
        for key, item in detail.items():
            outcome = values["players"][key]
            for kind, rows in item.items():
                assert len(rows) == 2048 and all(
                    0 <= cost <= 128
                    and 0 <= attempts <= min(48, cost)
                    and ((0 <= m < 48 and 0 <= s < 128) or m == s == -1)
                    for cost, attempts, m, s in rows
                )
                assert f.summary(rows) == {k: v for k, v in outcome[kind].items() if k != "tape"}
            assert study.compare(item["designer"], item["both"]) == outcome["hint_effect"]
            assert study.compare(only, item["both"]) == outcome["joint_effect"]
            assert study.compare(item["tester"], item["both"]) == outcome["designer_effect"]
    assert (
        report["primary"]
        == report["schedules"]["increasing"]["players"][plan["main"]]["hint_effect"]
    )
    assert report["success"] is (report["primary"]["net"] > 0)
