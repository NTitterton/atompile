"""Phase isolation, sensor masking, baselines and strict ordering for the large drive."""

import numpy as np
import pytest

from nanollm.transmission import commission as study
from nanollm.transmission import commission_choices as choices


@pytest.fixture
def spec():
    p = study.plan()
    return dict(plan=p, windows={r: study.windows(p, r) for r in study.ROLES})


def test_fixed_sampling_and_holdout(spec):
    pre = list(study.schedule(spec, False))
    test = list(study.schedule(spec, True))
    assert len(set(pre + test)) == len(pre) + len(test) == 6656
    assert len(set(test)) == 1728
    assert all(k[2] == "read" and k[3] == "111" for k in pre if k[0] == "test")
    assert {k[2] for k in test} == {"warm", "half", "cold"}
    assert [len(spec["windows"][r]) for r in study.ROLES] == [128, 96, 32, 64]
    assert len(set(c["load"] for g in spec["windows"].values() for c in g)) == 16
    assert len({(c["span"], c["axial"]) for g in spec["windows"].values() for c in g}) == 320
    for i, c in enumerate(spec["windows"]["test"]):
        assert c["repeated"] == (i % 4 == 1)
        assert c["window"] == i and 0 <= c["start"] < 32
        assert 0.99 <= c["scale"] <= 1.01
        assert 140.4 <= c["span"] <= 141.0 and 3 <= c["axial"] <= 5
        arms = [study.request(spec, ("test", i, "warm", code)) for code in study.CODES]
        assert len({tuple(q[0]) for q in arms}) == 18
        assert len({q[1:] for q in arms}) == 1
        control, start, pt, n = arms[study.CODES.index("111")]
        assert control == [60, 57, c["span"], c["axial"], 3] and start == c["start"] and n == 96
        assert pt.dt_ps == 0.02 and pt.start == 0 and pt.loads == (c["load"],)
        if c["repeated"]:
            assert study.request(spec, ("test", i, "half", "111"))[2].dt_ps == 0.01
        else:
            with pytest.raises(ValueError):
                study.request(spec, ("test", i, "cold", "111"))


def test_sensor_visibility_and_masked_choices(spec):
    case = spec["windows"]["test"][0]
    changed = dict(case, role="play", window=201, start=111, scale=1.009241)
    reading = dict(status="completed", failures=["settled"], throughput=0.9, late_throughput=0.89)
    p = choices.prompt(case, reading)
    assert "111" in p and "0.8900" in p and str(case["load"]) in p
    assert choices.prompt(changed, dict(reading, choice="010", credit=0.08, clock=7)) == p
    assert choices.prompt(changed, dict(reading, late_throughput=0.93)) != p
    assert "unseated" in choices.prompt(case, dict(status="unseated", failures=["unseated"]))
    with pytest.raises(ValueError):
        study.program(spec["plan"], case, "222")
    with pytest.raises(ValueError):
        study.request(spec, ("test", 2, "read", "000"))


def test_utility_and_choice():
    assert study.utility(dict(admissible=False)) == 0
    assert study.utility(
        dict(admissible=True, credit=0.8, delivery_fraction=1.003)
    ) == pytest.approx(0.83)
    val = np.zeros((32, 18))
    val[:, 1] = 0.51
    val[:, 2] = 0.67
    names = ["parent", *[f"sft-{i}" for i in range(1, 7)], *[f"rl-{i}" for i in range(1, 9)]]
    curve = []
    for i, name in enumerate(names):
        j = i // 5
        curve.append(
            dict(name=name, predictions=[study.CODES[j]] * 32, utility=float(val[:, j].mean()))
        )
    c = choices.rank_epochs(curve, val)
    assert c == dict(parent="parent", supervised="sft-5", self_play="rl-4", recommended="rl-4")
    with pytest.raises(ValueError):
        choices.rank_epochs(curve[:-1], val)
    curve[-1]["utility"] += 1e-6
    with pytest.raises(ValueError):
        choices.rank_epochs(curve, val)


def test_cannot_seal_inconsistent_epoch():
    data = choices.Data(dict(test=["a", "b"]), dict(validation=np.zeros((32, 18))), {}, "000")
    names = ["parent", *[f"sft-{i}" for i in range(1, 7)], *[f"rl-{i}" for i in range(1, 9)]]
    h = [dict(name=k, utility=0.0, predictions=["000"] * 32) for k in names]
    fit = dict(
        choice=choices.rank_epochs(h, data.rewards["validation"]), history=h, inputs=data.receipt()
    )
    seal = dict(
        predictions={k: ["110", "111"] for k in choices.COHORTS},
        choice=fit["choice"],
        inputs=data.receipt(),
    )
    assert choices.check_predictions(seal, data, fit)["recommended"] == "parent"
    seal["predictions"]["recommended"][0] = "001"
    with pytest.raises(ValueError):
        choices.check_predictions(seal, data, fit)
    seal["predictions"]["recommended"][0] = "x"
    with pytest.raises(ValueError):
        choices.check_predictions(seal, data, fit)


def test_missing_seal_stops_before_integration(tmp_path):
    with pytest.raises(FileNotFoundError):
        choices.locked(tmp_path, {}, "unknown")


def test_first_matched_grid_is_stable(spec):
    # No native binaries or third-party CAD required for any of the ordering checks.
    control = study.request(spec, ("supervision", 0, "read", "111"))
    assert control[-1] == 8
    assert study.request(spec, ("supervision", 0, "warm", "111"))[:-1] == control[:-1]
    assert study.request(spec, ("supervision", 0, "warm", "111"))[-1] == 32
