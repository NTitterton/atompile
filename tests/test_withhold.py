"""The blind condition can make two linked proposals before the first simulation."""

import copy
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from atompile.fetch import digest
from nanollm.gears.tournament import fingerprint
from nanollm.rival import game, league, program, repair
from nanollm.workshop import assess, study
from nanollm.workshop import withhold as blind


def synthetic(messages, policies):
    codes = ["005000059000003000" if policy == "league" else "000" * 6 for policy in policies]
    probs = np.zeros((len(messages), 6, 61))
    for i, c in enumerate(codes):
        for j, v in enumerate(program.Edit.parse(c).values):
            probs[i, j, v] = 1.0
    return dict(
        conditioning=fingerprint(dict(prompts=messages, policies=policies)),
        codes=codes,
        probabilities=probs.tolist(),
        tokens=[606] * len(messages),
    )


def test_balanced():
    groups = blind.groups()
    assert len(groups) == 8 and sum(groups, []) == list(range(96))
    assert all(len(batch) == 12 for batch in groups)


def test_no_feedback(tmp_path, monkeypatch):
    seen = []

    def respond(prompts, policies):
        assert all("No measurements supplied" in p and "peak_phase" not in p for p in prompts)
        seen.append(prompts)
        return synthetic(prompts, policies)

    def abort(*args):
        return dict(
            status="unseated",
            steps=0,
            reason="fixture",
            accurate=False,
            admissible=False,
            failed=["unseated"],
            utility=-1.0,
            credit=0.0,
        )

    spec = dict(blind.settings(), sessions=6, batch=6)
    monkeypatch.setattr(blind, "settings", lambda: spec)
    test = dict(assess.cfg(), sessions=6, resamples=16)
    monkeypatch.setattr(assess, "cfg", lambda: test)
    root = tmp_path / "blind"
    ref = tmp_path / "original"
    idx = blind.groups()[0]
    weights = dict(base=study.settings()["revision"], sft="A", league="B")
    monkeypatch.setattr(game, "launch", lambda *args: pytest.fail("Unnecessary launch"))
    answers, proof = blind.answers(root, idx, weights, respond)
    assert len(seen) == 2 and len(seen[0]) == 12
    assert seen[0][1] != seen[1][1]
    assert [r["build"][3] for r in answers[0]["league"]] == [-0.75, -1.5]
    assert blind.answers(root, idx, weights) == (answers, proof)
    with pytest.raises(ValueError):
        blind.answers(root, idx, dict(weights, league="bad"))
    monkeypatch.setattr(game, "launch", abort)
    first = tmp_path / "complete.json"
    second = tmp_path / "no-feedback.json"
    with ThreadPoolExecutor(2) as pool:
        assess.repairs(ref, idx, weights, pool, synthetic)
        complete, _ = assess.select(ref, weights)
        stripped, rows = blind.select(root, weights, pool)
        assert all(r["local"]["league"]["choice"] == 0 for r in rows)
        league.ensure(first, complete, verify=False)
        league.ensure(second, stripped, verify=False)
        a, b = digest(first), digest(second)
        with pytest.raises(ValueError, match="published"):
            blind.locked(second, "bad")
        book = blind.locked(second, b)
        assess.run_panel(ref, first, a, idx, pool=pool, reserve=1)
        for i in idx:
            for label in repair.plan()["test"]["panels"]:
                blind.test_session(root, i, label, book, b, pool)
    monkeypatch.setattr(game, "launch", lambda *args: pytest.fail("Verification must be read-only"))
    report = blind.measure(root, weights, second, b, ref, first, a)
    assert report["opening"]["league"]["same_deployment"] == 6
    assert report["panels"]["transfer"]["league_minus_supervised_gap"]["interval"] == [0.0, 0.0]
    bad = copy.deepcopy(stripped)
    bad["builds"][0]["league"][2] += 0.1
    with pytest.raises(ValueError):
        blind.test_session(root, 0, "transfer", bad, b, None)
    with pytest.raises(ValueError):
        blind.test_session(root, 0, "other", book, b, None)
