"""A stress tester picks among mounting errors without access to a trajectory."""

import copy
import json
import runpy
from pathlib import Path

import numpy as np
import pytest

from nanollm.rival import bench, challenge, game


class Scorer:
    def __init__(self, slot=0, preference=1):
        self.slot = slot
        self.preference = preference

    def offers(self, parent, options):
        assert isinstance(parent, game.Build)
        assert len(options) == 32
        assert len({(x.load, x.pitch) for x in options}) == 1
        v = np.ones(len(options))
        v[self.slot] *= self.preference
        return (v / v.sum()).tolist()


def players():
    return {s: Scorer() for s in game.settings()["training"]["seeds"]}


def brief():
    return json.loads(Path("examples/briefs/repair.json").read_bytes())


@pytest.mark.parametrize("load,period", [(925, 42), (650, 52), (1200, 32), (781.016, 41.0183)])
def test_no_change_to_load_or_speed(load, period):
    doc = brief()
    doc["installation"].update(load_pn_nm=load, pitch_ps=period)
    ref = copy.deepcopy(doc)
    result, chosen, first = challenge.select(doc, 57, players())
    assert doc == ref and chosen == first and result["choice"] == 0
    expected = game.draw(57, count=32)
    for r, draw in zip(result["installations"], expected, strict=True):
        assert r["load_pn_nm"] == load and r["pitch_ps"] == period
        proposed = {"machine": doc["machine"], "installation": r}
        b, s = bench.request(proposed)
        assert b == bench.request(doc)[0]
        assert s.start == draw.start
        assert (s.span, s.axial, s.diameter) == pytest.approx(
            (draw.span, draw.axial, draw.diameter)
        )
    altered = brief()
    altered["installation"].update(load_pn_nm=load, pitch_ps=period, start=7, sigma_multiplier=0.99)
    assert (result, chosen, first) == challenge.select(altered, 57, players())
    assert result["installations"] != challenge.select(doc, 58, players())[0]["installations"]


def test_geometric_average_and_record_integrity():
    testers = players()
    seeds = list(testers)
    testers[seeds[0]] = Scorer(3, 6)
    testers[seeds[1]] = Scorer(6, 3)
    testers[seeds[2]] = Scorer(6, 3)
    report, hard, first = challenge.select(brief(), 211, testers)
    # Relative weights 3 * 3 > 6. Averaging raw probabilities would favor slot 3.
    assert np.mean(report["probabilities"], axis=0).argmax() == 3
    assert report["choice"] == 6
    assert hard["installation"] == report["installations"][6]
    assert first["installation"] == report["installations"][0]
    assert first["machine"] == hard["machine"] == brief()["machine"]
    challenge.verify(json.loads(json.dumps(report)), report)
    for change in ("choice", "scores", "seeds", "installations", "probabilities"):
        edited = copy.deepcopy(report)
        if change == "choice":
            edited[change] = 3
        elif change == "probabilities":
            edited[change][0][3] = 0.5
        else:
            edited[change].reverse()
        with pytest.raises(ValueError):
            challenge.verify(edited, report)
    testers.pop(seeds[0])
    with pytest.raises(ValueError):
        challenge.select(brief(), 211, testers)


@pytest.mark.parametrize(
    "invalid", [[], [[1, 0]], [[1, 1]], [[np.nan, 1]], [[0.5, 0.5, 0]], [[[0.5, 0.5]]]]
)
def test_bad_distributions(invalid):
    with pytest.raises(ValueError):
        challenge.rank(invalid, 2)


def test_write_and_replay_menu(monkeypatch, tmp_path):
    run = runpy.run_path("scripts/rival/challenge.py")["run"]
    from nanollm.rival import checkpoint

    monkeypatch.setattr(checkpoint.Players, "open", lambda p, *, sha256, seed: Scorer(6, 2))
    folder = tmp_path / "chosen"
    args = (folder, brief(), None, "test", 84)
    run(*args, False)
    run(*args, True)
    with pytest.raises(FileExistsError):
        run(*args, False)
    for trial in (-1, True, 1.5):
        with pytest.raises(ValueError):
            challenge.menu(brief(), trial)
    with pytest.raises(ValueError, match="trial"):
        run(*args[:-1], 86, True)
    (folder / "uniform.json").write_bytes((folder / "selected.json").read_bytes())
    with pytest.raises(ValueError, match="uniform"):
        run(*args, True)


def test_measured_example():
    from nanollm.rival import evaluation as ev
    from nanollm.rival import portable

    case = json.loads(Path("reports/fixed-duty.json").read_bytes())
    models = json.loads(ev.CANDIDATES.read_bytes())["training"]
    report = case["menu"]
    parent, rows = challenge.menu(brief(), report["trial"])
    assert report["installations"] == [row["installation"] for row in rows]
    assert case["checkpoints"] == {
        str(s): models[ev.key("league", s)]["sha256"] for s in game.settings()["training"]["seeds"]
    }
    assert report["seeds"] == game.settings()["training"]["seeds"]
    assert np.allclose(
        challenge.rank(report["probabilities"], len(rows)), report["scores"], rtol=0, atol=1e-12
    )
    assert report["choice"] == int(np.argmax(report["scores"])) == 6
    for role, slot, choice, passed in [("selected", 6, 2, 4), ("uniform", 0, 1, 3)]:
        h = portable.replay(case[role]["session"], case[role]["result"])
        assert h.first == parent and h.choice == choice
        assert (h.first, h.installation) == bench.request(rows[slot])
        assert [r["edit"] for r in h.entries()][1:] == ["005000059005007000", "000000059003003000"]
        fine = case[role]["result"]["refinement"]
        assert fine["summary"]["passed"] == passed
