"""A score near a cutoff has to keep its full precision and matching zero."""

import copy
from pathlib import Path

import pytest

from atompile import torque_precision as p
from atompile.fetch import digest


@pytest.fixture(scope="module")
def calc():
    with pytest.MonkeyPatch.context() as mp:
        mp.syspath_prepend(str(Path("scripts").resolve()))
        from workshop import torque_precision

        yield torque_precision


@pytest.fixture(scope="module")
def old(calc):
    return calc.inputs()


def examples(old):
    original = p.earlier(old[0])
    records = {}
    for key, items in p.schedule().items():
        for n in items:
            row = copy.deepcopy(original["source." + str(n)])
            row.pop("release", None)
            name = key + "." + str(n)
            row["source"] = original[p.parent(key, n)]["record"]["state_sha256"]
            row["zero"] = original["source.0"]["record"]["state_sha256"] if n else None
            row["record"]["state_sha256"] = original["source." + str(n)]["record"]["state_sha256"]
            row["record"]["free_norm_eV_A"] = row["audit"]["free_norm_eV_A"] = 0.0
            row["record"]["solver"]["refine"]["residual_eV_A"] = 0.0
            original[name] = records[name] = row
    return records


def test_set(old):
    prior, shares, limits = old
    assert len(shares) == 8
    result = p.reduce_points(examples(old), prior, limits)
    assert result["cases"] == result["resolved"] == 16
    assert result["compared"] == result["preserved"] == result["tested"] == 14
    assert result["rows"]["fresh.409"]["inside"] is False
    assert result["rows"]["fresh.-409"]["inside"] is True
    assert result["maximum_change_mdeg"] == 0
    assert result["restart_minus_refined_mdeg"] == {"409": 0.0, "-409": 0.0}


def test_missed_target(old):
    initial, _, limits = old
    cases = examples(old)
    cases["final.0"]["record"]["solver"]["refine"]["residual_eV_A"] = 1.05e-9
    changed = p.reduce_points(cases, initial, limits)
    assert changed["compared"] == 6 and changed["resolved"] == 15
    assert changed["rows"]["fresh.409"]["inside"] is None
    cases = examples(old)
    cases["tight.-409"]["record"]["free_norm_eV_A"] = cases["tight.-409"]["audit"][
        "free_norm_eV_A"
    ] = 1.1e-8
    assert p.reduce_points(cases, initial, limits)["compared"] == 13


def test_precision_changes_decision(old):
    initial, _, limits = old
    cases = examples(old)
    row = cases["fresh.409"]
    row["record"]["shift"] = row["audit"]["shift"] = 39.9999 / p.trial.design.CONVERT
    changed = p.reduce_points(cases, initial, limits)
    assert changed["preserved"] == 13 and changed["rows"]["fresh.409"]["same"] is False
    assert changed["restart_minus_refined_mdeg"]["409"] < 0


@pytest.mark.parametrize("key", ["source", "zero"])
def test_different_reference(key, old):
    x = examples(old)
    x["final.408"][key] = "other"
    with pytest.raises(ValueError):
        p.reduce_points(x, old[0], old[2])


def test_missing(old):
    x = examples(old)
    del x["tight.0"]
    with pytest.raises(ValueError):
        p.reduce_points(x, old[0], old[2])


def test_complete(calc, old):
    if not calc.OUT.exists():
        pytest.skip("Awaiting tighter force tolerances")
    raw = calc.op.archive(calc.RAW, None, False)
    assert calc.rt.encode(calc.report(raw, old[0], old[2])) == calc.OUT.read_bytes()
    assert digest(calc.CFG) == calc.PIN
