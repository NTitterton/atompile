"""The two presentations swap each competing pair and keep the same question."""

import pytest

from atompile import practice_pairs as p


def test_fixed_bias_cancels_and_context_can_still_matter():
    # Fixed offsets swamp all three differences in the first presentation.
    first = [20.0, 18.0, 50.0, -20.0, -18.0, 0.0]
    second = [21.0, 17.0, 50.0, -21.0, -17.0, 0.0]
    assert p.preferences(first, first) == ("+++", "---", "===")
    assert p.preferences(first, second) == ("+++", "---", "-+=")
    # Different prompt-wide constants and arbitrary shared position offsets.
    for x, y in [(18.0, -11.0), (0.0, 0.0)]:
        bias = [-80, 31, 27, 8, 3, 15]
        original = [v + x + b for v, b in zip(first, bias, strict=True)]
        moved = [v + y + b for v, b in zip(second, bias, strict=True)]
        assert p.preferences(original, moved)[2] == "-+="
    assert p.preferences(second, first)[2] == "+-="
    with pytest.raises(ValueError):
        p.preferences(first[:5], second)
    with pytest.raises(ValueError):
        p.preferences(first, second[:-1] + [float("nan")])


def test_actual_order_and_inventory():
    rows = p.packet.questions()
    same = [[float(i) for i in range(6)]] * len(rows)
    signs = p.encode(rows, same)
    assert set(signs) == set(p.EVENTS)
    assert signs["output"] == dict(original="-" * 144, rotated="+" * 144, combined="=" * 144)
    assert p.agreement(signs["light"]) == dict(
        comparisons=144, same=0, reversed=144, one_or_both_tied=0, combined_tied=144
    )
    with pytest.raises(ValueError):
        p.encode(rows + rows[:1], same + same[:1])
    with pytest.raises(ValueError):
        p.encode(rows, same[:-1])


@pytest.mark.parametrize("event", p.scorer.OPTIMIZE)
def test_same_primary_different_tie_break(event):
    q = dict(
        event=event,
        choices=[dict(none=False, qualified=True, rank=[r, k]) for k, r in enumerate([2, 2, 1])]
        + [dict(none=i == 2, qualified=False, rank=None) for i in range(3)],
    )
    assert p.target(q, 0, 1) == ("performance", "=")
    assert p.target(q, 1, 2) == ("performance", "-")
    assert p.target(q, 0, 3) == ("eligibility", "+")
    assert p.target(q, 4, 0) == ("eligibility", "-")
    assert p.target(q, 3, 4) == ("neither", "=")
    assert p.target(q, 5, 2) == ("none", "=")


@pytest.mark.parametrize("event", p.scorer.GAMES)
def test_actual_machine_results(event):
    q = dict(
        event=event, choices=[dict(passed=[1] * i + [0] * (8 - i)) for i in [8, 3, 6, 8, 2, 6]]
    )
    assert p.target(q, 0, 1) == ("perfect", "+")
    assert p.target(q, 1, 2) == ("partial", "-")
    assert p.target(q, 2, 5) == ("partial", "=")
    assert p.target(q, 0, 3)[1] == "="
    assert p.contests([dict(q, id=name) for name in p.identifiers(event)], event)[1] == {
        "equal": 96
    }


def test_equal_questions_half_ties_and_seeds():
    # Three contests on one question, a single comparison on another.
    kept = [("x", i, "partial", "+") for i in range(3)] + [("y", 3, "perfect", "-")]
    s = dict(original="++++", rotated="---+", combined="+++=")
    t = p.stats(kept, [s])
    assert t["views"]["original"]["accuracy"] == 0.5
    assert t["views"]["combined"] == dict(better=3, worse=0, tied=1, accuracy=0.75)
    assert t["gain"] == 0.5
    assert (t["improved"], t["declined"]) == (2, 0)
    r = dict.fromkeys(p.VIEWS, "---+")
    assert p.stats(kept, [r, s])["views"]["combined"]["accuracy"] == 0.375
    assert p.stats([], [s]) is None


def test_repeat_and_blind_record(monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("Answers should not be needed")

    monkeypatch.setattr(p.scorer, "load", fail)
    packet = p.record()
    assert set(packet["preferences"]) == set(p.PLAYERS)
    assert len(packet["preferences"]) == 29
    for group, events in packet["agreement"].items():
        for d in events.values():
            assert d["comparisons"] == d["same"] + d["reversed"] + d["one_or_both_tied"]
            assert d["comparisons"] == len(p.GROUPS[group]) * 144
    if p.RECORD.exists():
        assert p.packet.encode(packet) == p.RECORD.read_bytes()


def test_repeat_grade():
    if not p.RESULT.exists():
        pytest.skip("Awaiting the answer key and paired comparisons")
    report = p.scorer.parse(p.RESULT.read_bytes())
    assert (
        p.packet.encode(p.grade(report["preferences"], report["answers"])) == p.RESULT.read_bytes()
    )
    for event, result in report["events"].items():
        assert result["eligible"] + sum(result["skipped"].values()) == 144
        if event in p.scorer.OPTIMIZE:
            assert result["skipped"]["none"] == 48


def test_whole_report_has_one_denominator_per_question():
    items = []
    for event in p.EVENTS:
        if event in p.scorer.GAMES:
            choices = [dict(passed=[int(i < 3)] * 8) for i in range(6)]
        else:
            choices = [
                dict(none=i == 5, qualified=i < 3, rank=[i] if i < 3 else None) for i in range(6)
            ]
        items.extend(dict(event=event, id=name, choices=choices) for name in p.identifiers(event))
    series = dict(original="+" * 144, rotated="-" * 144, combined="=" * 144)
    votes = {m: dict.fromkeys(p.EVENTS, series) for m in p.PLAYERS}
    events = p.evaluate(items, votes)
    assert set(events) == set(p.EVENTS)
    for k, e in events.items():
        valid = 144 if k in p.scorer.GAMES else 96
        assert e["eligible"] == valid
        joined = e["groups"]["rebuild.league"]
        assert joined["by_side"]["-"] is None
        single = e["players"]["base"]
        assert single["views"]["combined"]["tied"] == valid
        assert single["questions"] == 48 and single["gain"] == 0.0
        assert joined["all"]["views"]["rotated"]["worse"] == 3 * valid
        assert joined["all"]["views"]["original"]["accuracy"] == 1.0
        assert joined["all"]["views"]["combined"]["accuracy"] == 0.5
