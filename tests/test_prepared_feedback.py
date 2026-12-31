"""Test the matched success condition and cost comparison without a simulator."""

import hashlib
import json
import struct
from itertools import product
from pathlib import Path

import pytest
from test_shaft_spacing import example

from atompile import prepared_feedback as r
from atompile.fetch import digest


def test_setup_is_from_spacing_only():
    path = Path("configs/prepared-feedback.json")
    cfg = json.loads(path.read_bytes())
    assert digest(path) == r.PIN
    r.validate(cfg)
    assert all(digest(Path(k)) == v for k, v in cfg["sources"].items())
    assert len(set(r.GROUPS)) == 128
    total = sum(round(r.base.TIME * 1000 / h) for h in cfg["steps_fs"])
    assert total * r.base.WINDOWS * len(r.PROFILES) * len(r.NAMES) * 32 == r.LIMIT
    for key, v in {
        "traversals": 1,
        "motor_pN_nm": 540,
        "positions": 8,
        "controller_ps": 6,
        "feedback_ps": 42,
        "intervals": 1,
        "profiles": list(reversed(cfg["profiles"])),
        "primary": dict(cfg["primary"], positions=list(r.spacing.EVEN)),
    }.items():
        with pytest.raises(ValueError):
            r.validate(dict(cfg, **{key: v}))
    for angle in ("nominal", "middle"):
        opts = r.setup(dict(setting=angle, span_A=80.0))
        assert set(opts) == set(r.PANEL)
        assert opts["chosen"] == (80.0, angle) and opts["original"] == (81.5, "nominal")
        assert opts["plus"] == (80.0, angle + "-plus") and opts["minus"] == (80.0, angle + "-minus")
    for val in [None, dict(setting="unloaded", span_A=81.5), dict(setting="middle", span_A=78.6)]:
        with pytest.raises(ValueError):
            r.setup(val)


def population(labels):
    return {
        n: {
            label: {h: {key: example() for key in r.spacing.prior.JOBS} for h in r.base.PANELS}
            for label in labels
        }
        for n in r.NAMES
    }


def test_loss_and_rescue_are_matched_in_both_directions():
    tests = population(r.PROFILES)
    control = population(r.PANEL)
    name, other = r.NAMES
    a, b = r.base.PANELS
    pos, neg = r.base.COLD
    first = tests[name][r.TARGET]
    first[a][1, pos] = example(False)
    first[b][3, neg] = dict(example(False), first=True, first_failure=2)
    first[b][0, pos] = example(False)
    control[name]["chosen"][a][5, neg] = example(False)
    control[name]["chosen"][b][1, pos] = example(False)
    # Exclude both mismatched successes from the matched delivery fraction.
    first[b][1, pos]["supply_eV"] = 10.0
    first[b][5, neg]["supply_eV"] = 11.0
    control[name]["chosen"][b][3, neg]["supply_eV"] = 12.0
    tests[name]["minus", "every12"][a][9, pos] = example(False)
    tests[other]["plus", "every12"][a][13, neg] = example(False)
    result = r.summarize(tests, control)
    odd = result["primary"]
    assert not result["all_odd"] and odd["starts"] == 16 and odd["passes"] == odd["reference"] == 14
    assert odd["retained"] == 13 and odd["first"] == 15
    assert odd["disagree"] == [(1, pos), (3, neg)]
    assert odd["gained"] == [(5, neg)] and odd["lost"] == [(3, neg)]
    for panel in r.base.PANELS:
        for v in odd["energy"][panel].values():
            assert v["supply_eV"] == 13 * 131.5 and v["delivery"] == pytest.approx(99 / 131.5)
    t = result["by_gear"]
    assert len(t[name]["all_three"]) == 28 and len(t[other]["all_three"]) == 31
    assert t[name]["lost"] == [(0, pos), (3, neg), (9, pos)] and t[name]["recovered"] == [(5, neg)]
    assert t[other]["lost"] == [(13, neg)]
    assert odd["by_step"][b]["first_failure"] == [0, 1, 0]
    del tests[other]["plus", "every12"][a][0, neg]
    with pytest.raises(ValueError):
        r.summarize(tests, control)


def test_cannot_substitute_a_success_on_another_controller():
    rows = population(r.PROFILES)
    base = population(r.PANEL)
    panel = rows[r.NAMES[0]][r.TARGET]
    for key in product(r.spacing.ODD, r.base.COLD):
        panel["5fs"][key] = example(False)
    score = r.summarize(rows, base)
    assert score["primary"]["passes"] == 0 and not score["all_odd"]
    assert all(v["delivery"] is None for v in score["primary"]["energy"]["5fs"].values())
    del rows[r.NAMES[1]]["chosen", "clock12"]
    with pytest.raises(ValueError):
        r.summarize(rows, base)


def test_digest_includes_last_partial_command_and_handoff():
    def signature(gains):
        return hashlib.sha256(struct.pack(f"<{len(gains)}d", *gains)).hexdigest()

    start = dict(result=dict(steps=201), travel=[[0, 0, k, 0, 0] for k in (1.5, 0.125, 1.25)])
    assert r.applied(start, [], 0.005) == signature([1.5, 0.125, 1.25])
    k = round(r.base.TIME / 0.005)
    head = dict(result=dict(steps=k), travel=[[0, 0, 1.25, 0, 0]] * 168 + [[0, 0, 1.5, 0, 0]])
    later = [dict(result=dict(steps=k)), dict(result=dict(steps=1))]
    assert r.applied(head, later, 0.005) == signature(
        [1.25] * 168 + [1.5] * (2 * k // 100 + 1 - 168)
    )
    with pytest.raises(ValueError):
        r.applied(head, later + [dict(result=dict(steps=k))], 0.005)
