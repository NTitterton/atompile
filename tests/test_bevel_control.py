"""Check equal search budgets and launch identity for torque-limited co-design."""

import json
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    import bevel_control

    return bevel_control


def test_actions_and_error_schedule(study):
    ctx = study.settings()
    menu = study.catalog(*ctx)
    assert len(menu) == 82
    assert {m.limit for _, m in menu[:81]} == {2} and menu[-1][1].limit == 3
    assert menu[40][0] == menu[-1][0] == (1.625, 1.125, 0, 0, 2)
    assert all(m == replace(menu[40][1], bias=m.bias, gain=m.gain) for _, m in menu[:81])
    panels = study.cases(*ctx)
    assert len(set(tuple(v) for k in study.STAGES[:3] for v in panels[k])) == 96
    assert panels["duration"] == panels["repeat"] == panels["test"][:8]
    jobs = list(study.agenda(ctx, "train", None))
    assert len(jobs) == 5184 and sum(t.trial.steps for _, t in jobs) == 156370500
    assert Counter((i, t.case) for i, t in jobs) == {
        (i, k): 4 for i in range(81) for k in range(16)
    }
    assert (
        len(
            {
                study.data.path_id(
                    dict(trial=asdict(t.trial), motor=asdict(t.setting), design=asdict(t.design))
                )
                for _, t in jobs
            }
        )
        == 5184
    )
    assert {(t.trial.cold, np.sign(t.trial.load)) for _, t in jobs[:4]} == {
        (True, -1),
        (True, 1),
        (False, -1),
        (False, 1),
    }
    repeated = dict(ctx[0], test=ctx[0]["train"])
    with pytest.raises(ValueError, match="Repeated"):
        study.cases(repeated, *ctx[1:])


def test_design_components_and_duplicates(study):
    ctx = study.settings()
    winners = dict(game=75, mean=49)
    labels = study.roles(ctx, winners)
    assert labels == dict(game=75, mean=49, baseline=40, mount=76, controller=39, extra=81)
    lock = dict(winners=winners, roles=labels)
    for stage, want in (("test", 1536), ("repeat", 192), ("duration", 64)):
        panel = list(study.agenda(ctx, stage, lock))
        assert len(panel) == want
        for _, t in panel:
            q = t.trial
            small = replace(q, pitches=8)
            assert small.end / small.steps == q.end / q.steps
    with pytest.raises(ValueError, match="roles"):
        study.ids(ctx, "test", dict(lock, roles=dict(labels, mount=75)))
    tie = dict(game=40, mean=40)
    lock = dict(winners=tie, roles=study.roles(ctx, tie))
    assert study.ids(ctx, "test", lock) == [40, 81]
    assert study.ids(ctx, "duration", lock) == [40]
    with pytest.raises(ValueError):
        study.roles(ctx, dict(game=81, mean=0))


def test_full_information_and_validation(study):
    ctx = study.settings()
    np.testing.assert_allclose(
        study.utility(np.array([[1, 1, 0, 1], [0.8, 0.8, 0.8, 0.8]])), [0.1875, 0.8]
    )
    with pytest.raises(ValueError):
        study.utility(np.array([1, 1]))
    panel = np.full((81, 16), 0.1)
    panel[:4] = 0.99
    panel[:4, 0] = 0
    panel[4:8] = 0.83
    r = study.train(ctx[0], panel)
    assert r["shortlist"] == {"mean": [0, 1, 2, 3], "game": [4, 5, 6, 7]}
    assert sum(r["designer"]) == pytest.approx(1)
    assert len(r["tester"]) == 120 and sum(r["tester"]) == pytest.approx(1)
    assert r["exposure"][0] > 1 / 16
    assert 0 <= r["curve"][-1]["gap"] < 0.02
    val = np.full((8, 16), 0.8)
    val[4] = 0.96
    val[4, :3] = 0
    val[6:] = 0.81
    v = study.choose(ctx, val, r)
    assert v["winners"] == dict(game=6, mean=0)
    with pytest.raises(ValueError):
        study.choose(ctx, val[:-1], r)


def test_motor_receipt_and_long_prefix(study):
    ctx = study.settings()
    _, m, base = ctx
    row = json.loads(Path("reports/bounded-bevel-examples.json").read_bytes())["rows"][0]
    t = next(study.engine.agenda(m, base))
    sample = dict(row, index=0, endpoint=row["first_turn"].copy())
    study.checked(ctx, (0, t), sample)
    with pytest.raises(ValueError):
        study.checked(ctx, (0, t), dict(sample, endpoint=dict(sample["endpoint"], steps=0)))
    with pytest.raises(ValueError):
        study.checked(ctx, (0, t), dict(sample, credit=2))
    long = dict(sample, trial=dict(sample["trial"], pitches=24))
    assert study.continuation([sample], [long]) == dict(count=1, steps=sample["steps"])
    with pytest.raises(ValueError):
        study.continuation([sample], [dict(long, endpoint={"sha256": "0" * 64})])


def mock_panel(study, ctx, label, stage):
    """Use fabricated summaries to test bookkeeping without reading any locked outcome."""
    pilots = json.loads(Path("reports/bounded-bevel-examples.json").read_bytes())["rows"]
    good = [r for r in pilots if not r["violations"]][0]
    rows = []
    for i, t in study.agenda(ctx, stage, label):
        r = dict(
            good,
            index=i,
            case=t.case,
            stage=stage,
            controller=t.controller,
            design=asdict(t.design),
            trial=asdict(t.trial),
            motor=asdict(t.setting),
            dt_ps=t.trial.dt,
            endpoint=good["first_turn"],
            credit=0.8,
            delivery=0.8,
        )
        if i == 40 and t.case == 0 and t.trial.cold and t.trial.load > 0:
            r.update(violations=["mesh"], credit=0)
        rows.append(r)
    return rows


def test_four_launch_comparison(study):
    import bevel_control_results as results

    ctx = study.settings()
    choices = dict(game=75, mean=75)
    lock = dict(winners=choices, roles=study.roles(ctx, choices))
    cfg = ctx[0]
    sets = {stage: mock_panel(study, ctx, lock, stage) for stage in study.STAGES[2:]}
    r, table = results.evaluate(ctx, lock["roles"], sets)
    assert len(table.splitlines()) == 1 + sum(map(len, sets.values()))
    assert r["primary"]["change"] == pytest.approx((0.8 - 0.15) / 64)
    assert r["primary"]["gained"] == 1 and r["primary"]["common"] == 63
    assert r["primary"]["common_launches"]["count"] == 255
    assert r["panels"]["test"]["game_minus"]["mean"]["change"] == 0
    assert r["panels"]["test"]["measurements"]["40"]["complete"] == 63
    assert r["resolution"]["40"]["changed_complete"] == 0
    assert r["continuation"]["count"] == 64
    with pytest.raises(ValueError):
        results.group(cfg, "test", lock["roles"], sets["test"][:-1])
    examples = sets["test"].copy()
    examples[2] = dict(examples[2], design=examples[-1]["design"])
    with pytest.raises(ValueError):
        results.group(cfg, "test", lock["roles"], examples)
