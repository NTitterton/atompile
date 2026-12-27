"""Check masked training tables and five held-out comparisons on recorded synthetic replies."""

from __future__ import annotations

import copy
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict

import pyarrow as pa
import pytest
from test_repair_comparison import generations
from test_repair_dataset import measured_files

from atompile.fetch import digest
from atompile.snapshot import Snapshot
from nanollm.rival import game, league, repair
from nanollm.workshop import (
    assess,
    credit,
    credit_test,
    dataset,
    evidence,
    preferences,
    study,
    withhold,
)
from nanollm.workshop import credit_archive as files
from nanollm.workshop import credit_examples as lessons


def sample():
    parent, install, _ = repair.assignment(0)
    ident = "league.000.00"
    row = dict(
        id=ident,
        round=0,
        lane=0,
        parent=asdict(parent),
        installation=asdict(install),
        prompt="text",
        diagnosis=1,
        grade=0.0,
    )
    codes = ["001000059000003000", "001000059000001000", "001000059000000000", "005000059000000000"]
    samples = [
        dict(id=ident, candidate=j, code=code, grade=value)
        for j, (code, value) in enumerate(zip(codes, [0.4, 0.8, 0.4, 1.0], strict=True), 1)
    ]
    return row, samples


def test_eligible_pairs_keep_the_original_order_and_ineligible_examples():
    d, s = sample()
    pairs = dict(rounds=[[preferences.pair(s, 0.01)]], count=1)
    record = lessons.siblings({d["id"]: d}, s[::-1], pairs).to_pylist()[0]
    assert (record["winner"], record["loser"]) == (2, 1)
    assert record["chosen"] == s[1]["code"] and record["rejected"] == s[0]["code"]
    assert record["scores"][3] == 1
    s[1]["grade"] = 0.4
    with pytest.raises(ValueError, match="assignment"):
        lessons.siblings({d["id"]: d}, s, pairs)
    empty = lessons.siblings({d["id"]: d}, s, dict(rounds=[[]], count=0)).to_pylist()[0]
    assert not empty["eligible"] and empty["chosen"] is None and empty["winner"] is None


def one_lesson():
    d, s = sample()
    code = s[0]["code"]
    parent = d["parent"]
    key = "121376.league.000.0"
    decision = dict(
        id=key,
        seed=121376,
        arm="league",
        step=0,
        lane=0,
        input="x",
        parent=parent,
        installation=d["installation"],
        output=code,
        diagnosis=1,
    )
    target = dict(id=key, command=code, commanded=parent, parent_score=0.2, score=0.3)
    return {key: decision}, {key: target}, dict(gain=[key], random=[], shared=0)


def test_gain_requires_strict_improvement():
    d, t, m = one_lesson()
    assert lessons.lessons(d, t, m).to_pylist()[0]["gain"]
    next(iter(t.values()))["score"] = 0.2
    with pytest.raises(ValueError, match="gain"):
        lessons.lessons(d, t, m)


def test_replay_all_five_comparisons_without_solvers(tmp_path, monkeypatch):
    plan = copy.deepcopy(credit.settings())
    plan["evaluation"]["sessions"] = 6
    plan["train"]["rows"] = 1
    blind_plan = dict(withhold.settings(), sessions=6, batch=6)
    monkeypatch.setattr(credit, "settings", lambda: plan)
    monkeypatch.setattr(withhold, "settings", lambda: blind_plan)
    root, controls, sha, baseline = measured_files(tmp_path, monkeypatch)
    # The original comparison is independently packaged and recovered.
    exp = tmp_path / "release"
    x = exp / "repairs"
    exp.mkdir()
    origin = dataset.prepare(x, root, controls, sha, baseline)
    info = origin["models"]
    tests = tmp_path / "credit"
    blank = tmp_path / "blank"
    monkeypatch.setattr(credit_test, "ROOT", tests)
    monkeypatch.setattr(withhold, "ROOT", blank)
    monkeypatch.setattr(study, "ROOT", root)
    monkeypatch.setattr(repair, "ROOT", controls)
    for mod, tag in ((credit_test, "credit"), (withhold, "blind")):
        monkeypatch.setattr(mod, "SEAL", tmp_path / (tag + "-selection.json"))
        monkeypatch.setattr(mod, "REPORT", tmp_path / (tag + "-results.json"))
    models = dict(protocol=credit.PIN, reference=info, slots=credit_test.SLOTS)
    monkeypatch.setattr(credit_test, "prepare", lambda *a, **kw: (models, None))
    idx = list(range(6))
    with ThreadPoolExecutor(2) as pool:
        assess.repairs(tests, idx, models, pool, generations)
        entered, _ = credit_test.selection(tests, models)
        league.ensure(credit_test.SEAL, entered, verify=False)
        c = digest(credit_test.SEAL)
        credit_test.test(tests, c, entered, idx, pool, 1)
        withhold.answers(blank, idx, info, generations)
        hidden, _ = withhold.select(blank, info, pool)
        league.ensure(withhold.SEAL, hidden, verify=False)
        z = digest(withhold.SEAL)
        for i in idx:
            for label in repair.plan()["test"]["panels"]:
                withhold.test_session(blank, i, label, hidden, z, pool)

    def fail(*a, **kw):
        pytest.fail("No new solver calls during analysis")

    monkeypatch.setattr(game, "launch", fail)
    score = credit_test.measure(
        (tests, root / "evaluation", controls),
        (c, sha, baseline),
        (credit_test.SEAL, assess.SEAL, dataset.SEAL),
        models,
    )
    league.ensure(credit_test.REPORT, score, verify=False)
    diff = withhold.measure(blank, info, withhold.SEAL, z, root / "evaluation", assess.SEAL, sha)
    league.ensure(withhold.REPORT, diff, verify=False)
    measured = Snapshot(x)
    d, t, m = one_lesson()
    monkeypatch.setattr(files, "parents", lambda *a: (None, measured))
    monkeypatch.setattr(lessons, "supervise", lambda db: (lessons.lessons(d, t, m), m))
    monkeypatch.setattr(files.filtered, "masks", lambda: m)
    _, pairs = lessons.replay(measured)
    monkeypatch.setattr(preferences, "PAIRS", tmp_path / "pairs.json.gz")
    league.store(preferences.PAIRS, pairs)
    dest = tmp_path / "new-dataset"
    report = files.prepare(dest, exp, dict(rivals="a" * 64, repairs=measured.sha256), c, z)
    result = files.audit(dest, report["dataset"]["sha256"], exp, tmp_path / "replayed")
    assert result["counts"]["sessions"] == 30
    assert result["counts"]["preferences"] == 288
    db = Snapshot(dest)
    edits = files.read_table(db, "edits").to_pylist()
    assert len(edits) == 60
    for v in edits:
        assert ("No measurements supplied" in v["prompt"]) == v["policy"].startswith("blind_")
        assert len(v["probabilities"]) == 6
    rows = files.read_table(db, "receipts").to_pylist()
    assert not any("safetensors" in v["file"] for v in rows)
    rows[0]["file"] = "../injection"
    with pytest.raises(ValueError, match="Unexpected"):
        evidence.restore(
            pa.Table.from_pylist(rows, schema=evidence.SCHEMA),
            dict(credit=tmp_path / "cold", blind=tmp_path / "off"),
            files.inventory(),
        )
    assert not (tmp_path / "injection").exists()
