from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from nanollm import edit_repeat as repeat
from nanollm.library import physical
from nanollm.synthesis import space


class Domain:
    cuts = (0, 9, 14)
    choices = space.Domain.choices

    def build(self, window, program):
        a, b, x, z, c = program
        mesh = SimpleNamespace(
            driver=SimpleNamespace(atoms=range(100 - a)),
            follower=SimpleNamespace(atoms=range(100 - b)),
        )
        return mesh, SimpleNamespace(
            span=window.span + space.SPACING[x], axial=window.axial + space.AXIAL[z], clock=c
        )


def fields(q):
    menus = Domain().choices(q.window.pair)
    p = [np.full(len(menu), -np.log(len(menu))).tolist() for menu in menus]
    other = deepcopy(p)
    other[-1][-1], other[-1][0] = np.log(1.25 / len(menus[-1])), np.log(0.75 / len(menus[-1]))
    return dict(request=q.record(), supervised=p, self_play=other)


def failed(i, q, cfg, programs):
    fail = dict(steps=0, status="unseated", utility=-1, admissible=False, accurate=False)
    return dict(
        index=i,
        request=q.record(),
        conditions=space.stresses(cfg, q, "test", i),
        attempts=[
            dict(program=p, utility=-1, outcomes=[dict(fail) for _ in range(4)]) for p in programs
        ],
    )


def test_paired_cut_sampler_keeps_individual_mounts_and_checks_order():
    reqs = repeat.requests()
    labels = [fields(q) for q in reqs]
    choices = repeat.targets(Domain(), reqs, labels, fresh=True)
    assert len(choices) == len(set(reqs)) == 128
    assert choices == repeat.targets(Domain(), reqs, labels, fresh=True)
    assert choices != repeat.targets(Domain(), reqs, labels, fresh=False)
    for q, (a, b, c, d, e, f) in zip(reqs, choices, strict=True):
        assert a[:2] == d[:2] == [0, 0]
        assert b[:2] == e[:2] == [9, 9]
        assert c[:2] == f[:2]
        assert a[2:] == b[2:] == c[2:] == [0, 0, 0]
        assert d[2:] == e[2:] == f[2:] == [0, 0, int(q.window.pair.split("-")[-1][1:]) - 1]
    with pytest.raises(ValueError, match="question"):
        repeat.targets(Domain(), reqs, labels[::-1], fresh=True)


def test_refuses_different_results_for_a_duplicate_and_changes_to_reversal():
    cfg = physical.read(physical.PLAN)
    q = repeat.requests()[0]
    programs = [[0, 0, 0, 0, 0]] * 6

    def extract(row):
        return list(repeat.check_window(cfg, Domain(), 0, q, programs, row))

    row = failed(0, q, cfg, programs)
    values = extract(row)
    assert len(values) == 24 and [r["method"] for r in values[::4]] == list(repeat.ARMS)
    assert [r["cold_start"] for r in values[:4]] == [False, False, False, True]
    changed = deepcopy(row)
    changed["attempts"][3]["outcomes"][2]["reason"] = "altered"
    with pytest.raises(ValueError, match="Duplicate"):
        extract(changed)
    row["conditions"][-1]["cold"] = False
    with pytest.raises(ValueError, match="stress panel"):
        extract(row)


def test_resamples_all_four_mesh_orders_and_credits_only_success():
    cfg = physical.read(physical.PLAN)
    reqs = repeat.requests()
    domain = Domain()
    choices = repeat.targets(domain, reqs, [fields(q) for q in reqs], fresh=True)
    rows = [failed(i, q, cfg, choices[i]) for i, q in enumerate(reqs)]
    for row in rows:
        for j, n in enumerate([0, 1, 0, 1, 3, 0]):
            for t, result in enumerate(row["attempts"][j]["outcomes"]):
                passed = t < n
                result.update(
                    status="completed",
                    delivery_fraction=0.5 if passed else 0.9,
                    load_work_ev=0.7,
                    accurate=passed,
                    admissible=passed,
                )
    summary = repeat.stats(domain, cfg, reqs, rows)
    assert summary["overall"][repeat.ADJUSTED_RL]["pass_count"] == 384
    assert summary["mesh"]["S16-S8"][repeat.ADJUSTED_RL]["reverse"] == 0
    assert summary["mesh"]["S8-S16"][repeat.ADJUSTED_RL]["edited"] == 32
    for result in summary["mesh"].values():
        assert result[repeat.SFT]["completed"] == 128
    c = summary["paired"]["self_play_adjusted_vs_supervised_adjusted"]
    assert c["common"]["passes"] == 128 and c["common"]["delivery"] == [0.5, 0.5]
    assert c["delivered_credit"]["interval"] == [0.25, 0.25]
    assert c["delivered_credit"]["wins"] == 128
    assert summary["change_in_self_play_advantage"]["delivered_credit"]["difference"] == 0.125
    assert repeat.common(rows, repeat.SFT, repeat.ADJUSTED_RL)["delivery"] is None
    with pytest.raises(ValueError, match="Incomplete"):
        repeat.stats(domain, cfg, reqs, rows[:127])
    with pytest.raises(ValueError, match="sequence"):
        repeat.stats(domain, cfg, reqs, rows[::-1])
