"""Both language-model commitments must stand before the reserved panel is opened."""

import copy
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from atompile.fetch import digest
from nanollm.gears.tournament import fingerprint
from nanollm.rival import game, league, program, repair, repair_results
from nanollm.workshop import assess, compare, study

CODE = "005000059000003000"


def generations(texts, policies):
    codes = [CODE if k == "league" else "000" * 6 for k in policies]
    p = np.zeros((len(codes), 6, 61))
    for j, code in enumerate(codes):
        for k, w in enumerate(program.Edit.parse(code).values):
            p[j, k, w] = 1
    return dict(
        conditioning=fingerprint(dict(prompts=texts, policies=policies)),
        codes=codes,
        probabilities=p.tolist(),
        tokens=[800] * len(codes),
    )


def test_sampling_preserves_each_opening():
    ix = compare.resample()
    assert ix.shape == (8192, 96)
    assert (ix % 6 == np.arange(96) % 6).all()
    assert len(set(ix.flatten())) == 96 and not np.array_equal(ix[0], ix[1])
    y = np.arange(96, dtype=float) / 200
    z = compare.paired(y + 0.05, y, ix)
    assert z["interval"] == pytest.approx([0.05, 0.05])
    assert z["higher"] == 96
    with pytest.raises(ValueError):
        compare.paired(y[1:], y, ix)
    with pytest.raises(ValueError):
        list(assess.batches(start=3))
    assert sum(list(assess.batches()), []) == list(range(96))


def test_argmax_and_prompt_order():
    players = assess.names()
    texts = ["a", "b", "c"]
    row = generations(texts, players)
    assert str(assess.verify_greedy(row, texts, players)[-1]) == CODE
    with pytest.raises(ValueError, match="observations"):
        assess.verify_greedy(row, list(reversed(texts)), players)
    row["codes"][-1] = row["codes"][0]
    with pytest.raises(ValueError, match="greedy"):
        assess.verify_greedy(row, texts, players)
    row["probabilities"][0][0][59] = 0.1
    with pytest.raises(ValueError, match="probabilities"):
        assess.verify_greedy(row, texts, players)


def test_feedback_and_matched_two_study_replay(tmp_path, monkeypatch):
    cfg = copy.deepcopy(repair.plan())
    cfg["sessions"]["per_opening"] = 1
    for key in ("select", "test"):
        cfg[key].update(pitches=1, dt=0.04)
    monkeypatch.setattr(repair, "plan", lambda: cfg)
    evaluation = copy.deepcopy(assess.cfg())
    evaluation.update(sessions=6, resamples=16)
    monkeypatch.setattr(assess, "cfg", lambda: evaluation)
    calls = []

    def respond(prompts, policies):
        calls.append(prompts)
        return generations(prompts, policies)

    def model(prompt):
        return dict(code=CODE, prompt_tokens=800, completion_tokens=6, vocabulary="9" * 64)

    def abort(*args):
        return dict(
            status="unseated",
            steps=0,
            reason="test",
            accurate=False,
            admissible=False,
            failed=["unseated"],
            utility=-1.0,
            credit=0.0,
        )

    monkeypatch.setattr(game, "launch", abort)
    origin = dict(base=study.settings()["revision"], sft="supervised", league="live")
    primary = tmp_path / "main"
    secondary = tmp_path / "controls"
    chosen = tmp_path / "deploy.json"
    control = tmp_path / "other.json"
    report = tmp_path / "report.json"
    indices = list(range(6))
    with ThreadPoolExecutor(2) as pool:
        first = assess.repairs(primary, indices, origin, pool, respond)
        assert len(calls) == 2 and len(calls[0]) == 18
        assert calls[0][0] == calls[0][2] == calls[1][0]
        assert calls[1][2] != calls[0][2]
        turns = first["records"][0]["arms"]["league"]["turns"]
        assert [z["build"][3] for z in turns] == [-0.75, -1.5]
        assert first["records"][0]["arms"]["league"]["choice"] == 0
        assert assess.repairs(primary, indices, origin, pool, respond) == first
        assert len(calls) == 2
        with pytest.raises(ValueError, match="batch"):
            assess.repairs(primary, indices, dict(origin, sft="other"))
        assert assess.repairs(primary, indices, origin, respond=respond, recompute=True) == first
        assert len(calls) == 4
        for i in indices:
            repair.session(secondary, i, pool, model)
        book, _ = assess.select(primary, origin)
        league.ensure(chosen, book, verify=False)
        sha = digest(chosen)
        other_sha = repair_results.seal(secondary, control, verify=False)
        with pytest.raises(ValueError):
            assess.run_panel(primary, chosen, "not the seal", indices, pool, 1)
        assess.run_panel(primary, chosen, sha, indices, pool, 1)
    repair_results.test(secondary, control, other_sha, indices, 1, verify=False, reserve=1)
    monkeypatch.setattr(game, "launch", lambda *args: pytest.fail("Test must be read-only"))
    assess.run_panel(primary, chosen, sha, indices)
    kwargs = (primary, origin, chosen, sha, secondary, control, other_sha, report)
    assert compare.measure(*kwargs, verify=False)["delta"] == 0
    assert compare.measure(*kwargs, verify=True)["interval"] == [0, 0]
    bad = copy.deepcopy(book["builds"][0])
    bad["sft"][2] += 0.01
    with pytest.raises(ValueError, match="builds"):
        assess.panel(primary, sha, 0, "transfer", bad)
