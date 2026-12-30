"""Check inference receipts and the completeness of return-repair nominations."""

from copy import deepcopy

import pytest

from nanollm.workshop import return_players as r


def inventory():
    if not r.inventory.PLAN.exists():
        pytest.skip("Awaiting return inventory")
    return r.digest(r.inventory.PLAN)


def test_two_requests(tmp_path, monkeypatch):
    pin = inventory()
    drawing, linear = r.sources(pin)
    row = drawing["row"]
    size = len(row["chains"])
    notes = {}
    scores = {}
    for view in r.VIEWS:
        notes[view] = dict(
            prefix="b" * 64,
            tokens=dict(
                rows=1,
                trades=88,
                endpoints=size,
                observations=r.query(row, view),
                inputs="a" * 64,
                positions="e" * 64,
            ),
        )
        scores[view] = {k: [[0.0] * r.task.choices.width(k, size)] for k in r.task.choices.PLAYERS}
    assert notes["original"] != notes["reverse"]
    note = r.decisions(pin, drawing, linear, notes, scores)
    assert note["primary"]["moves"]["base"] == 0
    assert note["unique"] == sorted({*note["primary"]["moves"].values()})
    with pytest.raises(ValueError):
        r.decisions(pin, drawing, linear, notes, {"original": scores["original"]})
    wrong = deepcopy(notes)
    wrong["original"] = wrong["reverse"]
    with pytest.raises(ValueError):
        r.decisions(pin, drawing, linear, wrong, scores)
    with pytest.raises(ValueError):
        r.receipt(row, "other", notes["original"])
    target = tmp_path / "decisions.json"
    monkeypatch.setattr(r, "PICKS", target)
    target.write_bytes(r.inventory.canonical(note))
    original = r.digest(target)
    assert r.locked(pin, original)[1] == note
    note["primary"]["moves"]["base"] = 1
    target.write_bytes(r.inventory.canonical(note))
    with pytest.raises(ValueError):
        r.locked(pin, original)
    with pytest.raises(ValueError):
        r.locked(pin, r.digest(target))
    monkeypatch.setattr(r, "ORIGINAL", "c" * 64)
    with pytest.raises(ValueError):
        r.sources(pin)


def test_published_choices():
    if not r.PICKS.exists():
        pytest.skip("Awaiting both GPT-OSS passes")
    _, report = r.locked(inventory(), r.digest(r.PICKS))
    assert set(report["primary"]["moves"]) == set(r.task.contest.METHODS)
    assert 1 <= len(report["unique"]) <= 6
    assert report["diagnostics"]["submitted"] == 26
    assert report["requests"]["original"]["prefix"] != report["requests"]["reverse"]["prefix"]
