"""Account for common passes and keep repeated seeds clustered by installation."""

import math
from pathlib import Path

import numpy as np
import pytest

from nanollm.workshop import shim_archive, shims, two_archive


@pytest.fixture
def mod(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    from workshop import shim_work

    return shim_work


def test_energy_is_ratio_of_sums(mod):
    # Two sites, two seeds and one start.  A large nonshared value must cancel.
    ok = np.array([[[True], [True]], [[False], [True]]])
    a = (
        ok,
        np.array([[[2.0], [4.0]], [[200.0], [3.0]]]),
        np.array([[[4.0], [5.0]], [[500.0], [3.0]]]),
    )
    b = (np.ones_like(ok), np.full_like(a[1], 2.0), np.full_like(a[2], 4.0))
    result = mod.shared(a, b, np.array([[0, 0], [0, 1], [1, 1]]))
    assert result["passed_by_seed"] == [[1, 2], [2, 2]]
    assert result["common_by_seed"] == [1, 2] and result["sites"] == 2
    e = result["energy"]
    assert e["league"] == dict(load_ev=9.0, supply_ev=12.0, fraction=0.75)
    assert e["reference"] == dict(load_ev=6.0, supply_ev=12.0, fraction=0.5)
    assert e["fraction_delta"] == 0.25
    assert e["interval"] == pytest.approx(np.percentile([6 / 9 - 0.5, 0.25, 0.5], [5, 95]))
    ok[0] = False
    e = mod.shared(a, b, np.array([[0, 0], [1, 0]]))["energy"]
    assert e["empty"] == 1 and e["interval"] == [0.5, 0.5]
    ok[:] = False
    assert mod.shared(a, b, np.array([[0, 0]]))["energy"] is None


def fake(mod):
    site = next(v for v in shims.sites()["train"] if len(set(shims.choices(v))) == 3)
    labels = [dict(passed=[1] * 8, work=0.4)] * 6
    row = shim_archive.game_row("test", 0, site, labels)
    physical = []
    for j, b in enumerate(dict.fromkeys(shims.choices(site))):
        for d in mod.game.STARTS:
            for idx, case in enumerate(site.trials()):
                mode = shims.mode("test")
                if d == "speed":
                    n, dt = two_archive.rows.speed_grid(case, mode)
                else:
                    duration = case["pitch_ps"] * mode["pitches"]
                    n = 2 * math.ceil(0.5 * duration / mode["dt"])
                    dt = duration / n
                item = two_archive.measurement(
                    row["id"],
                    j,
                    d,
                    idx,
                    b,
                    case,
                    mode,
                    dict(
                        status="completed",
                        steps=n,
                        requested_steps=n,
                        dt_ps=dt,
                        failed=[],
                        failures=[],
                        credit=0.8 if d == "speed" else 0.5,
                        ideal_work_ev=16.0,
                        load_work_ev=8.0,
                        positive_work_ev=9.0,
                        delta_energy_ev=-1.0,
                        admissible=True,
                    ),
                )
                physical.append(item)
    return row, physical


def test_match_repeated_candidate(mod):
    row, physical = fake(mod)
    machines = mod.recover({row["id"]: row}, reversed(physical))
    assert len(machines) == 3
    acts = {
        ("league", s): {"candidate": row["candidate"][n + 3]} for n, s in enumerate(mod.pairs.SEEDS)
    }
    ok, work, supply = mod.select([(row, acts)], machines, "league", "torque")
    assert ok.shape == (1, 3, 4) and ok.all() and (work == 8.0).all() and (supply == 10.0).all()


@pytest.mark.parametrize(
    "field",
    [
        "missing",
        "extra",
        "clock",
        "load_pn_nm",
        "load_work_ev",
        "delta_energy_ev",
        "credit",
        "passed",
        "moved",
    ],
)
def test_reject_a_different_start(mod, field):
    row, physical = fake(mod)
    if field == "missing":
        physical.pop()
    elif field == "extra":
        physical.append(physical[0])
    elif field == "passed":
        row["passed"][0][1] = 0
    elif field == "moved":
        row["passed"][0][1] = 0
        row["score"][0] = 7 / 16
        row["work"][0] = 0.3
        physical[0].update(admissible=False, credit=0)
    else:
        physical[0][field] = dict(
            clock=42, load_pn_nm=-2.0, load_work_ev=7.0, delta_energy_ev=0, credit=0.5
        )[field]
    with pytest.raises(ValueError):
        mod.recover({row["id"]: row}, physical)
