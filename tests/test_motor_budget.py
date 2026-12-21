"""Motor proposal budget, isolation, shared disturbances, paired credit and refinement."""

from copy import deepcopy

import pytest

from nanollm.library import motor_budget as study
from nanollm.library import motor_budget_report as report
from nanollm.library import physical, powered


def sample(i, req):
    return dict(
        index=i,
        request=req.record(),
        fixed=12,
        ranks={
            "league": list(range(16)),
            "supervised": [1, 2, 3, 0, *range(4, 16)],
            "lookup": [*range(4, 16), 0, 1, 2, 3],
            "random": list(reversed(range(16))),
        },
    )


def requests():
    return physical.operating_tests(physical.read(physical.PLAN), physical.read(physical.PREVIOUS))


def test_first_four_share_simulations_and_ties_keep_rank():
    p = study.plan()
    row = sample(0, requests()[0])
    ids, job = study.scheduled(p, row, "screen")
    assert ids == [*range(8), 12, 13, 14, 15]
    assert job == dict(pitches=4, dt=0.02, conditions=[{}])
    scores = {j: -1 for j in ids}
    picks = study.select(p, row, scores)
    for key in study.RANKS:
        assert picks[key + "1"] == picks[key + "4"] == row["ranks"][key][0]
    scores.update({2: 0.5, 3: 0.5, 4: 1})
    picks = study.select(p, row, scores)
    assert picks["league4"] == 2 and picks["lookup4"] == 4
    for invalid in (
        {**scores, 10: 0},
        {**scores, 3: float("nan")},
        {i: v for i, v in scores.items() if i},
    ):
        with pytest.raises(ValueError, match="screen"):
            study.select(p, row, invalid)
    with pytest.raises(ValueError, match="missing sealed"):
        study.scheduled(p, row, "test")
    assert study.scheduled(p, row, "test", picks)[0] == sorted(set(picks.values()))
    assert not study.scheduled(p, row, "refine", picks)[0]


def test_all_duties_preserve_the_draw_and_fine_step():
    p = study.plan()
    seen = set()
    for i, req in enumerate(requests()):
        row = sample(i, req)
        indices, job = study.scheduled(p, row, "test", {"fixed": 12})
        assert indices == [12]
        assert job["pitches"] == (16 if req.window.pair == "S8-S8" else 32)
        params = [powered.motor(req, c, job["dt"]) for c in job["conditions"]]
        draw = {(x.start, x.axial_delta, x.span_delta, x.scale) for x in params}
        assert len(draw) == 1 and seen.isdisjoint(draw)
        seen.update(draw)
        assert [v.loads[0] for v in params] == [req.load, 1.25 * req.load, req.load, -req.load]
        assert [v.pitch_ps for v in params] == [req.pitch, 0.875 * req.pitch, req.pitch, req.pitch]
        assert [v.get("cold", False) for v in job["conditions"]] == [False, False, True, True]
        keys, fine = study.scheduled(p, row, "refine", {"fixed": 12})
        assert bool(keys) == (i % 4 == 2)
        if keys:
            assert fine == dict(job, dt=job["dt"] / 2)


def panels():
    p = study.plan()
    rows = [sample(i, q) for i, q in enumerate(requests())]
    choices = []
    screen, base, refine = {}, {}, {}
    hit = dict(
        status="completed",
        admissible=True,
        failures=[],
        delivery_fraction=0.9,
        credit=0.8,
        load_work_ev=2,
        work_vs_ideal=0.8,
        peak_reaction_nn=3.1,
        mount_heat_ev=0.05,
    )
    miss = dict(status="unseated", admissible=False, credit=0.0, failures=["unseated"])
    for i, row in enumerate(rows):
        ids, _ = study.scheduled(p, row, "screen")
        scores = {k: float(k == 2) for k in ids}
        actions = study.select(p, row, scores)
        choices.append(dict(index=i, actions=actions))
        screen[i] = {k: [{"utility": v}] for k, v in scores.items()}
        base[i] = {
            k: [hit if k == 2 or d == 0 else miss for d in range(4)] for k in set(actions.values())
        }
        if i % 4 == 2:
            refine[i] = deepcopy(base[i])
    refine[2][2][2] = miss
    return dict(
        plan=p,
        rows=rows,
        choices=choices,
        panels=dict(screen=screen, test=base, refine=refine),
        totals={},
        seal="abc",
    )


def test_two_cycles_count_once_per_duty():
    data = panels()
    out = report.summarize(data)
    effect = out["primary"]
    assert effect["difference"] == pytest.approx(0.6)
    assert effect["interval"] == pytest.approx([0.6, 0.6])
    assert (effect["wins"], effect["losses"], effect["ties"]) == (96, 0, 0)
    assert out["familiar"]["policies"]["league4"]["passes"] == 384
    assert out["familiar"]["policies"]["league1"]["passes"] == 96
    common = out["familiar"]["paired"]["league4-league1"]["common"]
    assert common["shared"] == 96 and common["only"] == [288, 0]
    assert out["reversed"]["policies"]["league4"]["all_four"] == 32
    assert out["refinement"]["programs"]["losses"] == 1
    assert out["refinement"]["policies"]["league4"]["losses"] == 1
    assert out["refinement"]["policies"]["supervised4"]["losses"] == 1
    assert out["refinement"]["policies"]["league1"]["losses"] == 0


@pytest.mark.parametrize("change", ["credit", "shift", "off_menu", "extra", "missing", "refine"])
def test_cannot_erase_failure_or_move_results(change):
    data = panels()
    base = data["panels"]["test"]
    if change == "credit":
        base[0][0][1]["credit"] = 0.5
    if change == "shift":
        data["choices"][0]["actions"]["league4"] = 0
    if change == "off_menu":
        base[0][8] = base[0][0]
    if change == "extra":
        data["panels"]["screen"][1][2] *= 2
    if change == "missing":
        base.pop(8)
    if change == "refine":
        data["panels"]["refine"].pop(2)
    with pytest.raises(ValueError):
        report.summarize(data)
