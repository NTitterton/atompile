"""Schedule and publication integrity for the two possible power directions."""

from dataclasses import asdict

import numpy as np
import pytest

from nanollm.gears import backdrive as b
from nanollm.gears import reversing as r


def protocol():
    p = dict(
        seed=18,
        spread=dict(span=0.14, axial=0.65, scale=0.008),
        pitch_ps=[55, 65],
        load_pn_nm=[-520, -410, 410, 520],
        support_nn=8,
        dt_ps=0.02,
        parallel=asdict(b.Program(53, 59, 82.0, -5.0, 0, 0.5)),
        comparisons=[["staggered", "aligned"]],
        draws=128,
        bootstrap_seed=17,
    )
    return dict(
        plan=p,
        schedules=list(r.schedules(p)),
        programs={k: dict(program=asdict(x), flipped=g) for k, (g, x) in r.arms(p).items()},
    )


def test_paired_loads_and_repeats():
    s = protocol()
    assert len(s["schedules"]) == 96
    assert len(list(r.tasks(s))) == 480
    fresh = {t["case"] for t in s["schedules"] if t["mode"] == "rest"}
    assert sorted(i // 4 for i in fresh) == list(range(8))
    for i in range(0, len(s["schedules"]), 2):
        x, y = s["schedules"][i : i + 2]
        a, c = b.Trial(**x["spec"]), b.Trial(**y["spec"])
        assert a.swap() == c
        assert a.reference_work == c.reference_work
        assert a.cold == (x["mode"] == "rest")
        assert a.dt == (0.01 if y["mode"] == "half" else 0.02)
        assert int(a.start // 4) == x["case"] % 4


def test_projection_of_unseated_panel(tmp_path, monkeypatch):
    p = protocol()
    plan = tmp_path / "plan.json"
    r.atomic_json(plan, p["plan"])
    monkeypatch.setattr(r, "PLAN", plan)
    rows = []
    for t in r.tasks(p):
        _, spec, _ = r.trial(t, p)
        m = dict(
            status="unseated",
            reason="No initial collision-free mesh",
            steps=0,
            admissible=False,
            accurate=False,
            utility=-1.0,
        )
        rows.append(dict(task=t, metrics=m, credit=0.0, reference_work_ev=spec.reference_work))
    summary = r.summarize(p, rows)
    c = summary["comparisons"]["staggered_minus_aligned"]["S16"]
    assert c["common"] == 0 and c["delivery"] is None
    assert c["credit"]["interval"] == [0.0, 0.0]
    path = tmp_path / "archive.gz"
    r.archive(path, p, rows)
    assert r.check_archive(path, summary) == summary
    with pytest.raises(FileExistsError):
        r.archive(path, p, rows)
    summary["trials"] -= 1
    with pytest.raises(ValueError, match="comparison"):
        r.check_archive(path, summary)
    rows[3]["credit"] = 0.5
    with pytest.raises(ValueError, match="credited"):
        r.summarize(p, rows)
    rows[3]["credit"] = 0.0
    rows[0]["reference_work_ev"] *= 2
    with pytest.raises(ValueError, match="specification"):
        r.summarize(p, rows)


def test_contrasts_match_on_installation():
    def one(i, pass_, credit):
        return dict(
            task=dict(case=i),
            metrics=dict(admissible=pass_, delivery_fraction=credit),
            credit=credit,
        )

    a = [one(0, True, 0.8), one(1, True, 0.6)]
    c = [one(0, False, 0.0), one(1, True, 0.65)]
    idx = np.array([[0, 1], [1, 0]])
    result = r.contrast(a, c, idx)
    assert result["admissible"]["delta"] == 0.5
    assert result["credit"]["delta"] == pytest.approx(0.375)
    assert result["common"] == 1 and result["delivery"] == [0.6, 0.65]
    with pytest.raises(ValueError):
        r.contrast(a, c[::-1], idx)


@pytest.mark.skipif(not b.parts.REFERENCE.exists(), reason="Need the gear library")
def test_opposed_axial_error_translates_both_tracks():
    p = b.Program(53, 59, 82.0, -5.0, 0, 0.5)
    neutral = b.Trial("S8", 900, 50)
    for t in [neutral, neutral.swap()]:
        before, m1 = r.placement(p, t, True)
        after, m2 = r.placement(p, r.replace(t, ds=0.12, dz=0.41), True)
        np.testing.assert_array_equal(before.driver.atoms.xyz, after.driver.atoms.xyz)
        np.testing.assert_array_equal(before.follower.atoms.xyz, after.follower.atoms.xyz)
        assert m2.span - m1.span == pytest.approx(0.12)
        assert m2.axial - m1.axial == pytest.approx(0.41 if t.input == "S8" else -0.41)
