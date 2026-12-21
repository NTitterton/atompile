"""Exercise the deployment rule and controls without any private files."""

import importlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from nanollm.gears import screen
from nanollm.posttrain.moving_arena import MovingBrief


@pytest.fixture
def experiment(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    return importlib.import_module("portfolio")


def sample():
    b = MovingBrief("S8-H16", 1, 4, 1, 2, -360, 18, 6, "delivery")

    def stress(points, load, pitch):
        assert [tuple(q) for q in points] == [b.point("020"), b.point("000")]
        assert load == -360 and pitch == 18
        shape = (2, 36)
        readings = dict(
            state=np.zeros(shape, dtype=int),
            completion=np.ones(shape),
            delivery_fraction=np.full(shape, 0.6),
            energy_error_fraction=np.zeros(shape),
            ratio_fraction=np.ones(shape),
            peak_phase_teeth=np.full(shape, 0.1),
            phase_std_teeth=np.full(shape, 0.02),
            min_r_over_sigma=np.ones(shape),
            peak_reaction_nn=np.full(shape, 3.0),
        )
        # Half the tighter attempts fail under overload, otherwise ideal.
        idx = screen.GROUPS["closer"] & screen.GROUPS["overload"]
        for k, x in readings.items():
            if k == "state":
                x[0, idx] = 3
            elif k == "completion":
                x[0, idx] = 0
            else:
                x[0, idx] = np.nan
        readings["peak_reaction_nn"][1, screen.CENTER] = 7
        return readings

    return b, SimpleNamespace(mesh=b.mesh, stress=stress)


def zero():
    return {k: 0.0 for k in screen.COLUMNS}


def test_actions_and_stresses():
    b, m = sample()
    codes = ["020", "000", "020"]
    h = screen.measurements(b, codes, m)
    assert list(h) == ["020", "000"]
    left, right = h.values()
    assert len(left) == 50
    assert left["closer_reaction"] == pytest.approx(1.75)
    assert left["all_passed"] == left["all_completed"] == pytest.approx(30 / 36)
    assert left["all_delivered"] == pytest.approx(0.50)
    assert left["closer_gap"] == pytest.approx(0.5)
    assert left["closer_passed"] == pytest.approx(0.5)
    assert left["minimum"] == -1
    assert left["league"] == pytest.approx(
        0.25 * (left["nominal_utility"] + left["all_utility"]) - 0.5
    )
    assert right["nominal_passed"] == 0 and right["all_completed"] == 1
    assert right["all_delivered"] == pytest.approx(35 * 0.6 / 36)
    r = screen.Ranker.from_dict(dict(zero(), all_delivered=1.0))
    assert r.select(b, iter(codes), m) == "000"
    assert r.choose(codes, h) == dict(
        v1="020", plurality="020", league="000", delivered="000", learned="000"
    )
    with pytest.raises(ValueError):
        screen.measurements(b, [], m)
    with pytest.raises(ValueError):
        screen.measurements(b, ["000"], SimpleNamespace(mesh="H16-S16"))


def test_tie_order_and_disallowed_information():
    a, b = zero(), zero()
    b["league"] = 1e-12
    r = screen.Ranker.from_dict(dict(zero(), league=1.0))
    assert r.choose(["b", "a", "a"], {"a": a, "b": b})["plurality"] == "a"
    assert set(r.choose(["a", "b"], {"b": b, "a": a}).values()) == {"a"}
    with pytest.raises(ValueError):
        r.choose(["a"], {"a": dict(a, delivery_at_5fs=0.3)})
    with pytest.raises(ValueError):
        r.choose(["a"], {"a": a, "b": b})
    with np.errstate(invalid="raise"), pytest.raises(ValueError, match="Nonfinite feature"):
        r.score(dict(b, minimum=float("inf")))
    with pytest.raises(ValueError):
        screen.Ranker.from_dict(dict(a, league=np.nan))


def test_ridge_no_intercept_and_rms():
    x = np.zeros((5, len(screen.COLUMNS)))
    x[:, 0] = [-2, 2, 4, -8, 11]
    y = 3 * x[:, 0]
    assert screen.fit(x, y, 1).weights[0] == pytest.approx(1.5)
    x[:, 0] *= 10
    r = screen.fit(-x, -y, 1)
    assert r.weights[0] == pytest.approx(0.15)
    assert not any(r.weights[1:])
    mesh = ["a", "a", "b", "b", "b"]
    _, d = screen.train(x, y, mesh, [1, 0.1])
    assert d["penalty"] == 0.1
    assert d["grid"][0]["mse"] == pytest.approx(np.square(y).mean() / 4)
    x[:, 0] = 0
    _, d = screen.train(x, y, mesh, [0.1, 1])
    assert d["penalty"] == 1
    with pytest.raises(ValueError):
        screen.train(x, y, ["a"] * 5, [1])


def test_reject_test_label(experiment):
    r = dict(split="test", id="a" * 64, mesh="S8-H16", code="020", by="v1", primary=0.5, **zero())
    text = experiment.tables.csv_text([r])
    with pytest.raises(ValueError, match="Test outcomes forbidden"):
        experiment.decode(text, experiment.settings())


def test_same_design_for_all_conditions(experiment):
    scoring = importlib.import_module("portfolio_results")
    q = dict(id="a", slot=0, brief=dict(mesh="S8-H16", pitch=18, load=360, goal="tracking"))
    data = dict(requests=[q], settings=dict(test=dict(cells=1, take=1)))
    choices = dict(a=dict(learned="A", league="B", v1="B", delivered="B", plurality="A"))
    outcomes = {}
    for code, results in [("A", [0.8, 0.7, 0, 0]), ("B", [0, 0, 0.6, 0.6])]:
        outcomes["a", code] = {
            name: dict(
                token=code + name,
                delivery=frac,
                admissible=frac > 0,
                status="completed",
                failed=[] if frac else ["reaction"],
            )
            for name, frac in zip(experiment.tables.CASES, results, strict=True)
        }
    p = experiment.settings()["test"]
    out = scoring.study(data, choices, {"a": ["B", "A", "A"]}, outcomes, p)
    assert out["distinct_placements"] == 2 and out["unique_motions"] == 8
    assert out["summary"]["ceiling"]["delivery"] == pytest.approx(1.5 / 4)
    c = out["learned_minus"]["league"]
    assert c["overall"]["common"] == 0 and c["overall"]["gained"] == c["overall"]["dropped"] == 2
    assert c["percentiles"] == pytest.approx([0.075, 0.075])
    with pytest.raises(ValueError, match="Missing candidates"):
        scoring.study(data, choices, {"a": ["A"]}, outcomes, p)


def test_fit_and_choices_reproduce_from_portable_inputs(experiment):
    record, proposals = experiment.recover(Path("reports"))
    assert (
        record["choice_sha256"]
        == "4316ff8af0c4ffbfe321147abed1bd496db6c0609c63e45f1428fcd6f50e78f8"
    )
    assert len(proposals) == 384 and record["summary"]["placements"] == 1713
    assert record["tuning"]["penalty"] == 1.0
    assert len(record["tuning"]["grid"]) == 5
    assert all(not req["target"] for req in proposals.values())
