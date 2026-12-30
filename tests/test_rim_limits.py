"""The shaft, load sharing and return path determine what the test means."""

import pytest

from atompile import limit_states as st

a = st.a


def test_book():
    assert sum(a.TRIALS.values()) == 56
    assert sum(a.TESTS.values()) == 486
    assert sum(a.MAXIMUM.values()) == 1015
    with pytest.raises(ValueError):
        a.evidence(sha256="000")
    with pytest.raises(ValueError):
        list(a.trials(None, "unknown"))
    with pytest.raises(ValueError):
        a.design_event(None, savings=True)
    with pytest.raises(ValueError):
        a.design_event(None, levels=("low", "low"))


def test_challenge(monkeypatch):
    data = {}
    for name, arm, mass, ok in [
        ("control", "control", 1000, (1, 1, 1)),
        ("first", "free", 119000000, (1, 0, 1)),
        ("also", "ring", 119000000, (1, 0, 1)),
        ("large", "free", 128000000, (1, 1, 1)),
    ]:
        data[name] = dict(
            arm=arm,
            mass_mDa=mass,
            levels={
                level: dict(passed=bool(v)) for level, v in zip(a.service.LEVELS, ok, strict=True)
            },
        )
    monkeypatch.setattr(a, "grade", lambda db, study: dict(bodies=data))
    monkeypatch.setattr(
        a, "plans", lambda db: dict(service=dict(torques=a.service.schedule(120, 80)))
    )
    assert a.design_event(None)["lightest"] == ["large"]
    assert a.design_event(None, savings=10)["minimum_mDa"] is None
    high = a.design_event(None, savings=10, levels=("high",))
    assert high["qualifying"] == ["also", "first"] and high["required_pN_nm"] == [480]
    assert a.design_event(None, method="ring", levels=("low",))["lightest"] == ["also"]


def test_release_follows_its_push():
    loads = {k: dict(release={"release": True}) for k, _ in st.patterns("service", {})}
    case = dict(zero={}, loads=loads)
    schedule = list(st.sequence("service", case))
    assert len(schedule) == 17
    assert schedule[0][0] == "zero"
    for at in range(1, len(schedule), 2):
        first, end = schedule[at : at + 2]
        assert first[2] == "zero" and end[2] == first[0] and end[3] == first[3]
        assert sum(first[3]) == 10**9
        assert end[0] == first[0] + ".off"


def test_precision_uses_matching_zero():
    doc = {f"{k}.{n}": {} for k, loads in a.precision.schedule().items() for n in loads}
    cases = {k: base for k, phase, base, _, _ in st.sequence("precision", doc) if phase != "zero"}
    assert cases["tight.-409"] == "tight.0"
    assert cases["fresh.409"] == "final.0"
    assert len(cases) == 14


def test_trial_count():
    class Empty:
        counts = {"states": {"opposed": 0}}

        def batches(self, name, study):
            return iter(())

    with pytest.raises(ValueError, match="Incomplete trial"):
        list(a.trials(Empty(), "opposed"))
