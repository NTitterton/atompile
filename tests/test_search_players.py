"""Verify the released search and interpolated motion policies without opening grades."""

import csv
import gzip
import json
from pathlib import Path

import numpy as np
import pytest

from atompile.fetch import digest
from nanollm.gears import probe_picker, turn_exam, turn_live, turn_trials
from nanollm.gears import turn_models as models


@pytest.mark.parametrize("name", list(models.FAST_POLICIES))
def test_interp_moves(name):
    with gzip.open("reports/fast-choices.csv.gz", "rt") as fp:
        key = name.removeprefix("full-").replace("-", ".")
        frozen = {r["id"]: r[key] for r in csv.DictReader(fp) if r["role"] == "test"}
    assert models.decisions(turn_exam.questions(), name) == frozen
    source = models.path(name)
    assert models.FAST_POLICIES[name] == digest(source)
    assert models.load(name).serialize() == source.read_bytes()
    assert turn_live.player(name + "+screen") == (name, "screen")


@pytest.mark.parametrize("name", list(models.PROBES))
def test_open_and_read_once(name):
    source, sha = models.probe_spec(name)
    settings = json.loads(Path("reports/probe-fits.json").read_bytes())["weights"]
    assert settings[source.name] == sha == digest(source)
    player = models.probe(name)
    assert player.serialize() == source.read_bytes()
    joint = source.with_name(source.name.replace("geometry", "joint"))
    assert (
        probe_picker.Searcher.open(joint, mode="joint", sha256=settings[joint.name]).serialize()
        == joint.read_bytes()
    )
    prompt = turn_exam.questions()[42]
    stage = name.removeprefix("probe-")
    with gzip.open("reports/probe-choices.csv.gz", "rt") as f:
        expected = next(
            r
            for r in csv.DictReader(f)
            if r["id"] == prompt["id"]
            and r["mode"] == "geometry"
            and r["stage"] == stage
            and r["seed"] == "ensemble"
        )

    class Blank:
        def __init__(self):
            self.moves = []

        def measure(self, code):
            assert code not in self.moves
            self.moves.append(code)
            return turn_trials.Reading(np.zeros(36, bool), np.zeros(36), 0, {})

    for fixed in [False, True]:
        spec = name + "-fixed" if fixed else name
        assert turn_live.player(spec) == (spec, None)
        assert models.probe_spec(spec) == (source, sha)
        bench = Blank()
        chosen, seen = turn_trials.probe(bench, prompt["prompt"], player, fixed=fixed)
        assert len(seen) == 5 and chosen in seen and list(seen) == bench.moves
        assert bench.moves[0] == expected["adaptive_1"] == expected["fixed_1"]
        if fixed:
            assert bench.moves == [expected[f"fixed_{i}"] for i in range(1, 6)]


@pytest.mark.parametrize(
    "name", ["probe", "probe-joint", "probe-league-fixed-fixed", "probe-league+mean"]
)
def test_bad_search_spec(name):
    with pytest.raises(ValueError):
        turn_live.player(name)
    with pytest.raises(ValueError):
        models.probe_spec(name)
