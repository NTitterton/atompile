"""Regression tests for the two neighboring loads with known and synthetic gears."""

from types import SimpleNamespace

import pytest

from atompile import split_window as w
from scripts.workshop import split_window as run


def lineup():
    cfg = w.settings()
    search = w.light.read(w.split.SEARCH, cfg["sources"][str(w.split.SEARCH)])
    return w.roster(cfg, search), cfg, search


def reading(n, mass, stop=None):
    failed = stop is not None
    return dict(
        mass_mDa=mass,
        fallback=False,
        zero="resolved",
        nominal_pN_nm=n,
        valid=8 - int(failed),
        passed=not failed,
        returned=8 - int(failed),
        successes=8 - int(failed),
        margin_mdeg=None if failed else 0.0,
        directions={
            tag: dict(
                load=n if tag.endswith("+") else -n,
                status="stopped" if tag == stop else "resolved",
                valid=tag != stop,
                returns=tag != stop,
                passed=tag != stop,
                margin_mdeg=None if tag == stop else 0.0,
                along_mdeg=None if tag == stop else (20 if tag.endswith("+") else 40),
            )
            for tag in w.TAGS
        },
    )


def test_lineage_and_reverse():
    budget, _, _ = lineup()
    assert list(budget.values()) == [122196375, 121998151, 121996135, 121984124, 121972113]
    env = SimpleNamespace(parts=budget)
    direct = run.tasks(env, False)
    assert len(direct) == len(set(direct)) == 10
    assert {v[0] for v in direct} == {"low", "high"}
    assert run.tasks(env, True) == direct[::-1]


def test_changed_lineage():
    _, cfg, search = lineup()
    search["panels"]["grown-032-1"]["choices"]["reference"]["margin"]["reference"] = 0
    with pytest.raises(ValueError, match="lineage"):
        w.roster(cfg, search)


def test_swapped_ticket():
    _, cfg, search = lineup()
    search["tickets"]["grown-032-1"]["reference"] = w.PARENT
    with pytest.raises(ValueError, match="assignment"):
        w.roster(cfg, search)


def test_measured_at_center():
    cfg = w.settings()
    for name, path, count in [(w.CONTROL, run.cuts.OUT, 8), (w.PARENT, run.evolved.OUT, 6)]:
        doc = w.light.read(path, cfg["sources"][str(path)])
        record = doc["results"][name]
        assert len(w.outcomes(record, 1070, w.MASS[name])) == count
        with pytest.raises(ValueError):
            w.outcomes(record, 1075, w.MASS[name])


def test_lightest_is_not_a_control_and_one_miss_rules_out_a_drawing():
    budget, _, _ = lineup()
    table = {
        k: {name: reading(n, mass) for name, mass in budget.items()} for k, n in w.PHASES.items()
    }
    best, second, third = sorted(budget, key=budget.get)[:3]
    scores = w.grade(budget, table)
    assert scores["lightest"] == best and scores["qualified"] == [best, second, third]
    assert scores["attempts"] == 120 and scores["primary"]
    assert not scores["by_wheel"][w.CONTROL]["within_budget"]
    table["middle"][best] = reading(1070, budget[best], "26-")
    scores = w.grade(budget, table)
    item = scores["by_wheel"][best]
    assert item["levels_pN_nm"] == [1065, 1075] and item["passes"] == 23
    assert item["changes"]["low"]["gained"] == ["26-"]
    assert scores["lightest"] == second
    for name in (second, third):
        table["high"][name] = reading(1075, budget[name], "04+")
    scores = w.grade(budget, table)
    assert scores["by_wheel"][third]["changes"]["high"]["lost"] == ["04+"]
    assert not scores["primary"] and scores["lightest"] is None
    assert scores["passing"] == dict(low=5, middle=4, high=3)
    del table["high"][second]
    with pytest.raises(ValueError):
        w.grade(budget, table)


def test_failed_release_with_valid_angle():
    sample = reading(1065, 100)
    sample["directions"]["15-"].update(passed=False, returns=False)
    sample.update(successes=7, returned=7, passed=False)
    assert w.outcomes(sample, 1065, 100) == set(w.TAGS) - {"15-"}


@pytest.mark.parametrize(
    "field,value",
    [
        ("load", 1065),
        ("status", "stopped"),
        ("valid", False),
        ("passed", False),
        ("along_mdeg", float("inf")),
        ("margin_mdeg", 0.2),
        ("along_mdeg", 41.0),
    ],
)
def test_bad_reading(field, value):
    sample = reading(1065, 100)
    sample["directions"]["04-"][field] = value
    with pytest.raises(ValueError):
        w.outcomes(sample, 1065, 100)


def test_zero_is_compared_across_loads(monkeypatch):
    entry = {
        "zero": {"record": None},
        "plan": "k",
        "magnitude": 1075,
        "loads": {k: {"record": None, "release": None} for k in w.TAGS},
    }
    base = {"test": entry}
    data = {"high": base, "low": {"test": {**entry, "zero": {"record": 1}}}}
    env = SimpleNamespace(parts=base, spec={}, plan="k")
    monkeypatch.setattr(run, "apply", lambda *args: {})
    with pytest.raises(ValueError, match="Unloaded state"):
        run.compare(data, base, env)


def test_cannot_select_nominal_torque_before_measurement():
    with pytest.raises(SystemExit):
        run.main(["measure", "--nominal", "a" * 64])
    with pytest.raises(SystemExit):
        run.main(["verify"])
