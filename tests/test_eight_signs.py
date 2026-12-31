import pytest

from atompile import eight_signs as d
from atompile.fetch import digest


def test_spec_and_schedule():
    assert d.settings()["test"] == 196
    assert len(set(d.LABELS)) == 8
    for shift in d.SHIFTS:
        assert d.sequence(shift)[0] == shift
        assert sorted(d.sequence(shift)) == list(range(8))
    with pytest.raises(ValueError):
        d.sequence(True)
    for seed in d.SEEDS:
        for mode, n in (("teach", 6), ("game", 4)):
            for e in range(n):
                order = d.order(seed, e, mode)
                assert order == d.order(seed, e, mode)
                assert all(len(i) == 16 for i in order)
                assert sorted(x for batch in order for x in batch) == list(range(352))
                assert d.order(seed, e, mode) != d.order(seed, (e + 1) % n, mode)
            with pytest.raises(ValueError):
                d.order(seed, n, mode)


def test_old_data_only():
    with pytest.raises(ValueError):
        d.read("all-cuts")
    v = d.build()
    assert len(v["training"]) == 88
    assert sum(v["positives"].values()) == 491
    assert len(v["evaluation"]) == 196
    old = d.read("four-cuts")
    known = {r["carbon_sha256"] for r in old["drawings"].values()}
    assert known.isdisjoint({r["carbon_sha256"] for r in v["evaluation"]})
    assert all(set(r) == {"name", "carbon_sha256", "group", "inputs"} for r in v["evaluation"])
    for row in v["training"] + v["evaluation"]:
        assert set(row["inputs"]) == {"mass_mDa", "nominal_pN_nm", "estimate_udeg"}
        assert len(row["inputs"]["estimate_udeg"]) == 8


def test_signed_failures_count():
    old = d.read("four-cuts")
    sheet = old["results"]["one-15"]
    assert d.outcome(sheet) == [1, 1, 1, 1, 1, 1, 0, 1]
    sheet["directions"]["37+"]["passed"] = True
    with pytest.raises(ValueError, match="decision"):
        d.outcome(sheet)
    sheet["directions"].pop("37+")
    with pytest.raises(ValueError, match="eight signs"):
        d.outcome(sheet)


def test_mismatched_torque():
    doc = d.read("trim-exchange")
    doc["results"]["both-34-042"]["directions"]["37+"]["load"] = -1070
    with pytest.raises(ValueError, match="torque"):
        d.historical("trim-exchange", doc)


def test_changed_parent():
    panel = d.read("four-cuts-list")
    ranks = d.read("all-cuts-ranks")
    old = d.read("four-cuts")
    panel["features"]["angles_mdeg"]["37+"] += 0.0001
    with pytest.raises(ValueError, match="forecast"):
        d.prospective(panel, ranks, old)


def test_training_share():
    ranks = d.read("all-cuts-ranks")
    ranks["jobs"]["one-15"]["nominated"] = False
    with pytest.raises(ValueError, match="overlap"):
        d.prospective(d.read("four-cuts-list"), ranks, d.read("four-cuts"))


def test_misleading_unit():
    with pytest.raises(ValueError, match="masses"):
        d.features(122000, 1070, dict.fromkeys(d.LABELS, 40.0))
    with pytest.raises(ValueError, match="masses"):
        d.features(122000000, 1070, dict.fromkeys(d.LABELS, float("nan")))
    assert (
        d.features(122000000, 1070, dict.fromkeys(d.LABELS, 40.235))["estimate_udeg"] == [40235] * 8
    )


@pytest.mark.skipif(not d.PLAN.exists(), reason="Examples not yet extracted")
def test_sealed_inputs():
    d.locked(digest(d.PLAN))
    with pytest.raises(ValueError):
        d.locked("0" * 64)
