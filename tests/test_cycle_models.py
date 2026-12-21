"""Check the public reference policies against the locked five-way study."""

import json
from pathlib import Path

import pytest

from nanollm.gears import cycle_exam, cycle_models, turn_live


def read(name):
    return json.loads((Path("reports") / ("league-" + name + ".json")).read_bytes())


@pytest.mark.parametrize("branch", ["joint", "screen"])
def test_reference_player_never_opens_scores(tmp_path, monkeypatch, branch):
    ref = read("choices")["choices"]
    monkeypatch.setattr(cycle_models.resources, "SNAPSHOTS", tmp_path / "absent")
    if branch == "screen":
        monkeypatch.setattr(cycle_exam, "STATES", tmp_path / "absent.parquet")
    chosen = cycle_models.submit(branch)
    assert chosen == {k: r[branch + ".duel"] for k, r in ref.items()}


def test_match_full_table_and_pairing(tmp_path):
    result = read("evaluation")["results"]
    linear = tmp_path / "linear.json"
    cycle_exam.save(cycle_models.submit("linear"), linear)
    for key in ("joint", "screen", "first", "league"):
        alias = key + ".duel" if key in cycle_models.POLICIES else "v1." + key
        submitted = tmp_path / (key + ".json")
        cycle_exam.save(cycle_models.submit(key), submitted)
        verdict = cycle_models.score(submitted, linear)
        for role, method in (("submission", alias), ("opponent", "v1.learned")):
            expected = result["summary"][method]
            report = verdict[role]
            assert report["fine_flips"] == expected["fine_flips"]
            assert report["overall"]["worst_delivery"] == pytest.approx(expected["worst_delivery"])
            for part in ("overall", "by_condition", "by_gear"):
                group = (
                    [(report[part], expected[part])]
                    if part == "overall"
                    else [(v, expected[part][k]) for k, v in report[part].items()]
                )
                for a, b in group:
                    for name in (
                        "requests",
                        "attempts",
                        "passed",
                        "all_passed",
                        "status",
                        "failures",
                    ):
                        assert a[name] == b[name]
                    assert a["delivery"] == pytest.approx(b["delivery"], abs=1e-14)
        if key == "joint":
            p = result["primary"]
            assert verdict["paired"]["changed"] == p["changes"]
            assert verdict["paired"]["difference"] == pytest.approx(
                p["overall"]["difference"], abs=1e-14
            )
            assert verdict["paired"]["percentiles"] == pytest.approx(p["percentiles"], abs=1e-14)


def test_intrinsic_players_only_on_new_prompts():
    assert turn_live.player("short-league+screen") == ("short-league", "screen")
    with pytest.raises(ValueError):
        turn_live.player("short-league+joint")
    with pytest.raises(ValueError):
        cycle_models.load("first")
