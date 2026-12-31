"""Use the same proposal index and opening at all resolutions."""

import json
from copy import deepcopy

import pytest

from nanollm.workshop import neighbor_steps as sim

f = sim.assess
r = f.assessment
m = r.m


def proposals():
    words, _, _ = m.panel.training()
    note = dict(
        words=f.g.stamp(words),
        picks=dict(
            controls={k: [0] * len(words) for k in m.RULES},
            cases={"observed": {"actions": {k: [2] * len(words) for k in m.MODELS}}},
        ),
    )
    return words, note


def test_requested_edits_do_not_change():
    words, note = proposals()
    cases = f.requested(words, note)
    names = f.unique(cases)
    assert len(names) == 3 * 512
    chunks = sim.blocks(names)
    assert len(chunks) == 96
    assert [w for row in chunks.values() for w in row] == names
    assert all(c["neighbors"] == c["table"] for c in cases)
    note["picks"]["controls"]["neighbors"][0] = 1
    selected = f.requested(words, note)
    assert len(f.unique(selected)) == len(names) + 1
    assert len(sim.blocks(f.unique(selected))) == 97
    assert selected[0]["neighbors"] == f.g.edits(words[0])[2]
    with pytest.raises(ValueError):
        f.requested(words[::-1], note)
    with pytest.raises(ValueError):
        sim.blocks(names[::-1])
    words[1] = words[0]
    with pytest.raises(ValueError):
        f.requested(words, note)


def test_matched_starts_only_and_reversal():
    words, note = proposals()
    cases = f.requested(words, note)[: f.DIRECT]

    def pair(word):
        def flag(n):
            return f.s.Outcome(n, 0, "0" * 64).pack()

        if word in {v["draft"] for v in cases}:
            return [word, flag(7), flag(7)]
        if word in {v["table"] for v in cases}:
            return [word, flag(15), flag(60)]
        return [word, flag(63), flag(31)]

    records = [pair(w) for w in f.unique(cases)]
    report = f.summary(cases, records)
    assert report["drawings"] == 12
    assert report["counts"]["changed"] == 4 * 5
    assert report["results"]["5fs"]["methods"]["neighbors"]["mean"] == 1
    assert report["results"]["1.25fs"]["methods"]["table"]["mean"] == 1
    assert report["results"]["both"]["methods"]["table"]["mean"] == 0
    assert report["results"]["both"]["methods"]["corrected-league"]["mean"] == 2
    assert (
        report["results"]["both"]["paired"]["corrected-league-minus-neighbors"]["fallback"]["mean"]
        == 2
    )
    by_step, _ = f.classify(cases, records)
    shifts = f.comparison(cases, records, by_step["5fs"])
    assert shifts["both"]["table"]["switched"] == 4
    assert shifts["both"]["table"]["became_worse"] == 4
    assert shifts["both"]["corrected-league"]["switched"] == 0
    changed = deepcopy(by_step["5fs"])
    changed[0]["methods"]["table"]["action"] = 1
    with pytest.raises(ValueError, match="Different submitted"):
        f.comparison(cases, records, changed)
    with pytest.raises(ValueError):
        f.classify(cases, records[:-1])
    with pytest.raises(ValueError):
        f.summary(cases, records[::-1])


def test_committed_panel_replay():
    if not sim.OUT.exists():
        pytest.skip("Awaiting fine estimates")
    doc = json.loads(sim.OUT.read_bytes())
    assert doc["choices"] == sim.digest(m.panel.PICKS)
    assert doc["grade"] == sim.digest(r.OUT)
    assert doc["measurements"] == doc["repeats"] == 256 * doc["drawings"]
    actual = sim.archive("check", doc["choices"], doc["grade"], None, 10)
    assert sim.io.encode(actual) == sim.OUT.read_bytes()
