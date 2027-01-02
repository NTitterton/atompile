"""Identify invalid archives before accepting any new five-edit launch."""

import copy

import pytest

from nanollm.workshop import five_edits as run

g = run.g


def test_three_geometries_and_one_site():
    plan, _, drawings, jobs = run.prepare(False)
    assert plan["launches"] == len(jobs) == 1920 and plan["controls"] == 3840
    assert plan["scores"][g.FIVE]["robust"] == 82
    controls = {w: drawings[w] for w in g.CONTROLS.values()}
    for label in ("mass_mDa", "interior", "program", "follower", "name"):
        bad = copy.deepcopy(drawings)
        bad[g.FIVE][label] = (
            drawings[g.REF][label] if label in ("program", "follower", "name") else 99
        )
        with pytest.raises(ValueError):
            run.fixture(bad, controls)
    if g.PLAN.exists():
        run.file_plan(True)


def test_new_trials_match_their_phase_and_start(tmp_path):
    first, second = run.PHASES
    key = g.jobs()[0]
    for bad in ((g.SIX, 1, 1, "1fs"), (g.FIVE, -1, 1, "1fs"), (g.FIVE, 1, 1, "2fs")):
        with pytest.raises(ValueError):
            run.path(tmp_path, first, bad)
    (tmp_path / first).mkdir()
    path = run.path(tmp_path, first, key)
    info = {"plan": "abc"}
    record = dict(study=info, phase=first, key=list(key), result={"x": 1})
    run.m.common.save(path, record, run.cfg.LIMIT)
    assert run.load(tmp_path, first, key, info) == {"x": 1}
    with pytest.raises(ValueError):
        run.load(tmp_path, first, key, {})
    with pytest.raises(ValueError):
        run.collect(tmp_path, info, [key])
    (tmp_path / second).mkdir()
    other = run.path(tmp_path, second, key)
    run.m.common.save(other, dict(record, phase=second, result={"x": 0}), run.cfg.LIMIT)
    with pytest.raises(ValueError, match="Different launch"):
        run.collect(tmp_path, info, [key])


def test_recorded_result():
    if not g.OUT.exists() and not g.RAW.exists():
        pytest.skip("Requires the completed three-step comparison")
    doc = g.d.read(g.OUT, run.digest(g.OUT))
    assert doc["recorded"] == doc["repeated"] == 1920 and doc["reused"] == 3840
    assert doc["primary"] == doc["comparisons"]["parent"]["qualifies"]
    run.archive("check", None, doc["plan"], doc["third"], 0)
