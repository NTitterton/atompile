"""Every candidate, tie rule and submitted pair can be reconstructed from tables."""

import json
from copy import deepcopy

import pytest

from atompile import rim_edits as g
from nanollm.workshop import response_points as p


def read():
    data = {k: v.to_pylist() for k, s, v in p.proposals()}
    return data["parents"], data["steps"], data["proposals"], data["history"][0]


def test_restore():
    parents, steps, options, history = read()
    assert (len(parents), len(steps), len(options)) == (2, 56, 606)
    cfg = p.settings()["reinforce"]
    trees, plan = g.restore(cfg, parents, steps, options)
    assert g.policy.fingerprint(trees) == history["history_sha256"]
    assert plan == json.loads(history["nominees_json"])
    assert len(plan["finalists"]) == 18
    total = sum(v["accepted"] for v in plan["costs"].values())
    assert total == sum(r["selected"] for r in options)
    assert sum(len(v) for v in plan["slots"].values()) == 40


def test_change():
    parents, steps, options, _ = read()
    cfg = p.settings()["reinforce"]
    for bad_steps, bad_options in [
        (steps[1:], options),
        (steps, options[:-1]),
        (steps, options + options[:1]),
        (steps[::-1], options),
        (steps, options[::-1]),
    ]:
        with pytest.raises(ValueError):
            g.restore(cfg, parents, bad_steps, bad_options)
    for key, value in [
        ("index", -1),
        ("selected", not options[0]["selected"]),
        ("added_mDa", -1),
        ("end", "a" * 64),
        ("fill", [[1]]),
    ]:
        other = deepcopy(options)
        other[0][key] = value
        with pytest.raises(ValueError):
            g.restore(cfg, parents, steps, other)
