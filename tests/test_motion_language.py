"""The motion selector and the large model must use the same recorded question."""

import csv
import gzip
import json
from pathlib import Path

import numpy as np
import pytest

from atompile.fetch import digest
from nanollm.gears import fast_command
from nanollm.gears import motion_language as combined
from nanollm.gears import turn_exam as exam
from nanollm.gears import turn_head as head
from nanollm.gears import turn_live as live


@pytest.fixture(scope="module")
def panel():
    rows = exam.questions()
    with gzip.open("reports/fast-choices.csv.gz", "rt") as fp:
        frozen = [r for r in csv.DictReader(fp) if r["role"] == "test"]
    assert [r["id"] for r in rows] == [r["id"] for r in frozen]
    return rows, frozen


@pytest.mark.parametrize("name", list(combined.POLICIES))
def test_motion_replay_matches_every_choice(panel, name):
    rows, frozen = panel
    key = name.replace("motion.", "fast_gpt.")
    export = json.loads(Path("reports/fast-choices.json").read_bytes())["exports"][key]
    weights = combined.path(name)
    assert digest(weights) == combined.POLICIES[name] == export["sha256"]
    assert combined.load(name).serialize() == weights.read_bytes()
    for seed in [None, *head.SEEDS]:
        r, picks = head.replay(rows, name, None, seed, 1.0, 10, 75)
        label = key if seed is None else key + "." + str(seed)
        assert picks == {r["id"]: r[label] for r in frozen}
        assert picks[r["id"]] == r["ranked"][0]["code"]
        assert r["mean_legal_mass"] is None and not r["adapters"]
        assert r["states"] == head.PIN and r["estimates"] == fast_command.PIN
        assert r["sha256"] == export["sha256"]
        assert np.isclose(sum(item["probability"] for item in r["ranked"]), 1.0)


def test_no_substitution(panel):
    q = panel[0]
    for seed, adapter, strength in [(18, None, 1.0), (None, "other", 1.0), (None, None, 0.2)]:
        with pytest.raises(ValueError):
            head.replay(q, "motion.league", adapter, seed, strength, 1, 2)
    for name in [
        "unknown",
        "motion.sft@618",
        "motion.league@617@617",
        "base@617",
        "motion.direct+mean",
        None,
    ]:
        with pytest.raises(ValueError):
            live.player(name)
    with pytest.raises(ValueError):
        combined.path("../test")
    with pytest.raises(ValueError):
        combined.load("motion.league", 617.0).choose(q[0]["prompt"])


def test_refuse_uncached_language(tmp_path):
    out = tmp_path / "results"
    with pytest.raises(ValueError, match="--index"):
        live.simulate(out, left="motion.league")
    with pytest.raises(ValueError, match="one recorded"):
        live.simulate(out, index=1, path=live.EXAMPLE)
    for index in [0, -1, True, 2.5, 961]:
        with pytest.raises(ValueError, match="request number"):
            live.simulate(out, index=index)
    assert not out.exists()


def test_identity_of_both_players(panel):
    q = panel[0][9]
    raw, record = live.indexed(10, {"motion.direct", "full.league@8029", "short-direct"})
    assert raw == q["details"] and live.request(raw).mesh == q["mesh"]
    assert set(record["players"]) == {"motion.direct", "full.league@8029"}
    left, right = (record["players"][k] for k in ("motion.direct", "full.league@8029"))
    assert left["code"] == "231" and left["replay"]["id"] == right["replay"]["id"] == q["id"]
    assert left["replay"]["seed"] is None and right["replay"]["seed"] == 8029
    assert live.check_prompt(record, q["prompt"]) is None
    with pytest.raises(ValueError):
        live.check_prompt(record, panel[0][11]["prompt"])
    with pytest.raises(ValueError):
        live.check_prompt(dict(record, id=panel[0][11]["id"]), q["prompt"])
