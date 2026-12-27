"""Check identity of the static and moving cohorts before any expensive solve."""

from dataclasses import replace

import pytest

from nanollm.rival import loading
from nanollm.workshop import fixed_load as study
from nanollm.workshop import permanent


def test_same_unadjusted_builds_and_errors():
    pin = study.settings()["permanent"]
    doc = permanent.locked(permanent.SEAL, pin)
    tests = permanent.panel("test", doc)[2]
    v = study.plan(pin)
    panel = v["study"]
    assert len(panel["calls"]) == 16 and len(panel["jobs"]) == 128
    assert set(v["panels"]) == {"test", "refine", "endurance"}
    assert panel["roles"] == ["trained", "original", "rule", "trained_intact"]
    seen = set()
    for i, lookup in enumerate(panel["calls"]):
        for role, indices in lookup.items():
            for j, direction in zip(indices, (1, -1), strict=True):
                job = panel["jobs"][j]
                design, stress, sign, core = loading.arguments(panel, job)
                assert design.program == doc["deployments"][role]
                assert job["labels"] == [f"{i:03}/{role}"]
                assert stress == replace(tests[i], pitch=0.0, diameter=0.0)
                assert core == 10 and sign == direction
                seen.add(j)
    assert seen == set(range(128))


def test_different_selection_or_missing_prefix():
    with pytest.raises(ValueError, match="digest"):
        study.plan("0" * 64)
    doc = permanent.locked(permanent.SEAL, study.settings()["permanent"])
    with pytest.raises(ValueError, match="complete"):
        study.schedule(doc, [])
    tests = permanent.panel("test", doc)[2]
    doc["deployments"]["trained"] = doc["deployments"]["original"]
    with pytest.raises(ValueError, match="distinct"):
        study.schedule(doc, tests)
