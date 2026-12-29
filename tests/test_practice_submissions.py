"""Use published predictions without any access to the answer key."""

from collections import Counter

import pytest

from atompile import practice_scores as a


@pytest.fixture(scope="module")
def entries():
    if not (a.REPORT.exists() and a.REPLAY.exists()):
        pytest.skip("Pending repeat")
    record = "de27942e578a821d3607458b1af3d784008f0e74ce215edbd869fbae06bbbd20"
    note, data = a.load(record)
    a.verify_replay(
        note, record, "ca7891ca35b747fd91120c6a319c7e7a7fbeb5e2fec7b7b1368dbdd4bfcf72a1"
    )
    rows = a.questions()
    return note, rows, a.validate_scores(data, rows)


def test_old_inputs(entries):
    note, _, _ = entries
    same = ["repair.original", "exchange.original", "exchange.rotated"]
    earlier = note["previous"]
    assert set(earlier) == set(same) | {"mount.original"}
    assert sum(x["decisions"] for x in earlier.values()) == 1920
    assert all(
        earlier[k]["exact_required"]
        and earlier[k]["different_scores"] == 0
        and earlier[k]["different_letters"] == 0
        for k in same
    )
    assert earlier["mount.original"]["different_scores"] == 480
    assert earlier["mount.original"]["different_letters"] == 28


def test_relettering(entries):
    _, rows, choices = entries
    expected = {
        "base": [9, 21, 35, 0, 0, 0],
        "shims.supervised": [106, 66, 98, 0, 13, 0],
        "shims.direct": [96, 50, 70, 0, 0, 0],
        "shims.league": [58, 39, 57, 3, 3, 0],
        "rebuild.supervised": [39, 57, 77, 11, 1, 0],
        "rebuild.direct": [25, 55, 85, 16, 4, 0],
        "rebuild.league": [25, 50, 88, 22, 1, 0],
        "sectors.supervised": [6, 40, 71, 11, 54, 2],
        "sectors.direct": [18, 30, 91, 31, 2, 11],
        "sectors.league": [17, 32, 91, 27, 2, 10],
    }
    paired = Counter()
    same = Counter()
    for player, values in choices.items():
        if player == "base":
            method = player
        else:
            family, fit = player.split(".")
            method = family + "." + fit.split("-")[-1]
        answers = {(q["view"], q["id"]): i for q, i in zip(rows, values, strict=True)}
        for q in rows:
            if q["view"] != "rotated":
                continue
            original = answers["original", q["id"]]
            rotated = answers["rotated", q["id"]]
            key = (method, q["event"])
            paired[key] += 1
            same[key] += int((rotated + 3) % 6 == original)
    assert sum(paired.values()) == 28 * 288
    for method, expected_counts in expected.items():
        events = ["output", "light", "diameter", "mount", "repair", "exchange"]
        assert all(paired[method, e] == (48 if method == "base" else 144) for e in events)
        assert [same[method, e] for e in events] == expected_counts


def test_forecasts(entries):
    _, rows, choices = entries
    counts = Counter(
        v
        for values in choices.values()
        for q, v in zip(rows, values, strict=True)
        if q["event"] == "forecast"
    )
    assert sum(counts.values()) == 2688 and counts[0] == 0
