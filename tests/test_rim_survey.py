"""Check which double changes survived and how much an energy comparison can claim."""

import numpy as np
import pytest

from atompile import rim_survey as u

Z = u.REF
X = "01" + "0" * 14
A = "11" + "0" * 14
B = "12" + "0" * 14


def result(mask, uniform=1, supply=4):
    values = np.tile(np.array([supply, supply, uniform], dtype=np.int64), (mask.bit_count(), 1))
    return u.score.Result((mask,) * 5, values, "b" * 64)


def steps(mask, right=None, *, a=1, b=1):
    return dict(
        zip(u.FINE, (result(mask, a), result(mask if right is None else right, b)), strict=True)
    )


@pytest.fixture(scope="module")
def enrolled():
    return u.schedule()


def test_coverage_and_controls(enrolled):
    layout = enrolled
    assert layout["measure"][0] == Z and len(layout["measure"]) == 1104
    assert len(layout["known"]) == 26 and set(layout["measure"]) & set(layout["known"]) == {Z}
    assert len(layout["order"]["single"]) == 48
    assert len(layout["order"]["double"]) == 1080
    assert layout["launches"] == 1413120 and layout["new"] == 1103
    assert all(w.count("0") == 14 for w in layout["order"]["double"])


def test_same_signed_angles_and_both_limits():
    ref = steps(0b11)
    pair = u.compared(result(7), ref, steps(0b111, 0b1011, a=3, b=3))
    assert pair["steps"] == dict.fromkeys(u.FINE, 3) and pair["robust"] == 2
    assert not pair["coverage"] and not pair["qualified"]
    other = u.compared(result(1), ref, steps(0b1101, a=2, b=3))
    assert other["coverage"] and other["qualified"] and other["shared"] == 1
    assert (other["gained"], other["lost"]) == (2, 1)
    assert other["work"]["5fs"]["candidate"] == [2, 4]
    assert not u.compared(result(7), ref, steps(7, a=3, b=1))["qualified"]
    no_match = u.compared(result(7), ref, steps(0b11100, a=3, b=2))
    assert no_match["coverage"] and not no_match["qualified"]
    assert no_match["work"]["5fs"] is None


def test_ratio_of_sums_and_integer_cross_products():
    left = result(3)
    right = u.score.Result(
        (3,) * 5, np.array([[1, 1, 1], [100, 100, 10]], dtype=np.int64), "b" * 64
    )
    fraction = u.fractions(left, right, 3)
    assert fraction["candidate"] == [11, 101] and fraction["change"] < 0
    assert not fraction["better"]
    large = (1 << 128) - 1
    a = result(large, 399999998, 399999999)
    b = result(large, 399999999, 400000000)
    assert u.fractions(a, b, large)["better"]
    assert not u.fractions(b, a, large)["better"]


def test_two_nomination_rules():
    order = dict(single=[X], double=[B, A])

    def row(robust, credit, lost, ok=True):
        return dict(robust=robust, credit=credit, lost=lost, qualified=ok)

    records = {Z: row(10, 100, 0, False), X: row(11, 10, 0), A: row(14, 30, 4), B: row(14, 30, 5)}
    assert u.choose(order, records) == dict(full=A, matched=X)
    records[B]["credit"] += 1
    assert u.choose(order, records) == dict(full=B, matched=X)
    records[X]["lost"] = 4
    assert u.choose(order, records) == dict(full=B, matched=A)
    for r in records.values():
        r["qualified"] = False
    assert u.choose(order, records) == dict(full=B, matched=None)
    with pytest.raises(ValueError):
        u.choose(dict(order, single=[A]), records)
    with pytest.raises(ValueError):
        u.overview([], records)


def test_replay_every_previously_measured_gear():
    cfg = u.settings()
    roster, coarse, old = u.inputs(cfg)
    observed = {w: u.compared(coarse[w], old[Z], v) for w, v in old.items()}
    assert u.rank(roster["shortlist"], observed)[0] == cfg["previous"]["search"]
    names = [Z, cfg["previous"]["learned"], cfg["previous"]["search"]]
    assert [observed[w]["robust"] for w in names] == [78, 73, 82]
    high = observed[names[-1]]
    assert high["coverage"] and not high["qualified"]
    assert [high["work"][k]["better"] for k in u.FINE] == [True, False]


def test_full_report_repetition():
    if not u.REPORT.exists():
        pytest.skip("Awaiting all omitted field runs")
    doc = u.read(u.digest(u.REPORT), deep=True)
    assert len(doc["tables"]) == 1129
    assert doc["primary"] == (doc["strict_outside"] > 0) == (doc["excess"] > 0)
    assert doc["limits"]["24"] == doc["prior"]["search"]
    assert doc["groups"]["double"]["best"] == doc["nominations"]["full"]
