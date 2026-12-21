"""Check every denominator, prevent target leakage and recover labels without a simulator."""

import importlib
import json
import math
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from atompile.tasks import Example
from nanollm.posttrain.arena import Payoffs
from nanollm.posttrain.moving_arena import MovingBrief


@pytest.fixture
def scripts(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    return tuple(
        importlib.import_module(n)
        for n in ("teach_robust", "check_robust", "machine_coverage", "robust_turns")
    )


def read(name):
    return json.loads(Path("reports", name + ".json").read_bytes())


def example(feasible=(True, True), *, nominal=0):
    e = Example(
        "train",
        "shaft/A",
        "bearing",
        "airebo",
        "A",
        (),
        "Find a sleeve.",
        ("000", "010", "020"),
        "000",
    )
    v = np.array([[0.9, -0.25, 0.65, 0.75], [0.7, 0.5, 0.8, 0.7], [0.7, 0.5, 0.8, 0.7]])
    for j, possible in enumerate(feasible, 1):
        if not possible:
            v[j, 3] = -0.1
    return e, Payoffs(e.actions, v, v > 0, nominal, 0)


def test_robust_preference_and_bit_order(scripts):
    teach, check, coverage, _ = scripts
    q, game = example()
    grid, sft, pair = teach.make(q, game)
    assert grid["pass_masks"] == [13, 15, 15]
    assert grid["robust_target"] == "010"
    assert pair["chosen"] == sft["completion"] == [dict(role="assistant", content="010")]
    assert pair["rejected_passes"] == 3 and pair["chosen_passes"] == 4
    assert pair["chosen_utility"] > pair["rejected_utility"]
    stats, sft2, pair2 = check.checked(grid, q.row())
    assert stats["nominal_fails"] == stats["changed"] == 1
    assert sft == sft2
    for side in ("chosen_utility", "rejected_utility"):
        assert pair2.pop(side) == pytest.approx(pair.pop(side))
    assert pair2 == pair
    summary = coverage.stats(game)
    assert summary["robust_choices"] == 2 and summary["one_robust_choice"] == 0
    assert not summary["nominal_best_passed_all"]
    assert summary["nominal_possible"] == summary["robust_possible"] == 1
    for bad in (dict(pass_masks=[15] * 3), dict(robust_target="000"), dict(prompt="Changed")):
        with pytest.raises(ValueError):
            check.checked(dict(grid, **bad), q.row())
    with pytest.raises(ValueError):
        teach.make(replace(q, split="test"), game)
    with pytest.raises(ValueError):
        teach.make(replace(q, answer="010"), game)


def test_unsolved_or_two_successes(scripts):
    teach, check, coverage, _ = scripts
    e, g = example((False, False))
    grid, sft, pair = teach.make(e, g)
    assert sft is pair is grid["robust_target"] is None
    assert check.checked(grid, e.row())[1:] == (None, None)
    assert coverage.stats(g)["robust_possible"] == 0
    e, g = example()
    g.scenario[0, 1] = 0.1
    g.feasible[0, 1] = True
    grid, sft, pair = teach.make(e, g)
    assert grid["robust_target"] == "010" and sft and pair is None
    assert check.checked(grid, e.row())[2] is None


def test_condition_order_and_full_drive_mask(scripts):
    teach, check, _, _ = scripts
    meta = teach.conditions()
    assert {k: len(v["rows"]) for k, v in meta.items()} == check.SIZES
    assert meta["drive"]["rows"][16] == [0] * 4 and meta["gear"]["rows"][13] == [0] * 3
    e, g = example()
    e = replace(e, task="drive", group="mesh/S8-S8")
    v = np.tile(g.scenario, (1, 9))
    game = Payoffs(g.actions, v, v > 0, 16, 0)
    grid, _, _ = teach.make(e, game)
    assert grid["pass_masks"] == [int("1101" * 9, 2), 2**36 - 1, 2**36 - 1]
    assert check.checked(grid, e.row())[2]["rejected_passes"] == 27


def combine(details):
    all_rows = Counter()
    for row in details.values():
        all_rows.update(row)
    return dict(all_rows)


def test_placement_audit_vs_frozen_snapshots():
    cover = read("machine-coverage")
    edition = read("machines")
    robust = read("robust")
    cfg = json.loads(Path("configs/robust.json").read_bytes())
    assert cover["snapshots"] == {"atompile": edition["parent"], "machines": edition["sha256"]}
    assert cfg["machines"] == robust["machines"] == edition["sha256"]
    assert robust["supplement"] == cfg["source"]
    counts = Counter()
    for part, tasks in cover["placements"].items():
        for name, g in tasks.items():
            r = g["total"]
            assert r == combine(g["by_part"])
            assert r["requests"] == edition["tasks"][part][name]
            assert (
                0
                <= r["one_robust_choice"]
                <= r["robust_possible"]
                <= r["nominal_possible"]
                <= r["requests"]
            )
            assert r["nominal_possible"] == r["nominal_best_passed_nominal"]
            assert r["robust_possible"] == r["robust_best_passed_all"]
            assert r["nominal_best_passed_all"] <= r["robust_possible"]
            assert r["robust_choices"] <= r["nominal_choices"] <= r["legal_choices"]
            assert r["checks"] == r["legal_choices"] * {"drive": 36, "bearing": 4, "gear": 27}[name]
            counts.update(r)
            if part == "train":
                s = robust["counts"][name]
                assert s["requests"] == r["requests"] and s["actions"] == r["legal_choices"]
                assert s["checks"] == r["checks"] and not s["rounded_argmax_changes"]
                assert s["all_pass"] == r["robust_possible"]
                assert s["nominal_fails"] == s["all_pass"] - r["nominal_best_passed_all"]
                assert s["nominal_fails"] <= s["changed"] <= s["all_pass"]
    assert (counts["requests"], counts["legal_choices"], counts["checks"]) == (
        30680,
        2286600,
        60376200,
    )
    assert cover["placements"]["test"]["drive"]["total"]["robust_possible"] == 241
    assert [
        (name, r["robust_possible"])
        for name, r in cover["placements"]["test"]["drive"]["by_part"].items()
        if r["robust_possible"]
    ] == [("H16-S16", 241)]
    assert combine(robust["counts"]) == dict(
        requests=14008,
        actions=1043400,
        checks=27768600,
        all_pass=8563,
        nominal_fails=3752,
        changed=6010,
        rounded_argmax_changes=0,
    )


def test_assembly_attempt_denominators():
    cover = read("machine-coverage")
    edition = read("machines")
    for name, by_phase in cover["programs"].items():
        for phase, section in by_phase.items():
            r = section["total"]
            assert r == combine(section["by_pair"])
            assert r["requests"] == (
                128
                if phase == "test" and name != "assembly"
                else edition["tasks"][phase]["assembly"]
            )
            if phase == "train":
                assert name == "assembly" and r["tested"] == 32 * r["requests"]
                assert r["teacher_passed"] == r["with_pass"] == 6786
                continue
            if name == "assembly":
                assert (
                    r["attempts"]
                    == r["requests"] * {"play": 32, "validation": 12, "test": 7}[phase]
                )
            else:
                assert r["attempts"] == r["distinct_choices_in_requests"] == 16 * r["requests"]
            assert r["with_pass"] <= r["with_partial_or_full"] <= r["requests"]
            assert r["with_pass"] <= r["all_conditions_passed"] <= r["attempts"]
            assert r["individual_passes"] <= r["conditions"]
            assert r["conditions"] % r["attempts"] == 0
            assert r["individual_passes"] >= r["all_conditions_passed"] * (
                r["conditions"] // r["attempts"]
            )


def test_physics_grouping_and_duration(scripts):
    turns = scripts[-1]
    from types import SimpleNamespace

    mesh = SimpleNamespace(
        key="S8-S8", driver=SimpleNamespace(teeth=8), follower=SimpleNamespace(teeth=8)
    )
    grid = SimpleNamespace(mesh=mesh, span=np.arange(25, dtype=float) + 50)
    brief = MovingBrief("S8-S8", 1, 2, 1, 1, 360, 18, 10, "tracking")
    cfg = json.loads(turns.CFG.read_bytes())

    def make(q):
        return {
            (phase, kind): settings
            for phase, kind, settings in turns.conditions(grid, q, "220", cfg)
        }

    spec = make(brief)
    assert len(set(spec.values())) == 9
    assert spec == make(replace(brief, goal="reaction", support=8))
    for key, trial in spec.items():
        phase, case = key
        assert trial.pitches == (2 if phase == "short" else 8)
        assert trial.dt == {"short": 0.02, "primary": 0.005, "refined": 0.0025}[phase]
        assert trial.cold == (case == "reverse")
        assert math.isclose(
            trial.load, {"nominal": 360, "near": 486, "far": 486, "reverse": -360}[case]
        )
        assert trial.pitch == (18 if case == "nominal" else 36)
        assert trial.span == 55 + {"near": -0.19, "far": 0.19}.get(case, 0)
    assert spec["primary", "nominal"] != make(replace(brief, pitch=54))["primary", "nominal"]
    assert spec["primary", "far"] == make(replace(brief, pitch=54))["primary", "far"]
    with pytest.raises(ValueError):
        make(replace(brief, mesh="H16-S16"))
