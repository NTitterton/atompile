"""Check the two public model examples and their outcomes without a GPU or a download."""

import json
import math
import re
import shutil
from pathlib import Path

import pytest

from atompile import distribution
from atompile.fetch import digest
from nanollm import cli, demo, placement
from nanollm.gears.parts import cad
from nanollm.posttrain.arena import grid_for
from nanollm.replay import Recorded
from nanollm.search.env import Episode, Request, feedback, measurements

REVERSE = Path("examples/briefs/drive-reverse.json")
REPORT = Path("reports/placement-stream.json")


def read(path):
    return json.loads(path.read_bytes())


def score(brief, grid, moves):
    """Re-run the five submissions before inspecting any other placement."""
    spec = placement.check(brief)
    request = Request.from_example(spec.example(grid))
    game = spec.payoffs(grid)
    rows = measurements(game)
    episode = Episode(request, lambda code: feedback(rows[game.actions.index(code)]), 5)
    for code in moves:
        episode.step(code)
    assert episode.state.done
    record = episode.state.record()
    all_trials = placement.details(spec, grid, game, record["attempts"])
    assert set(all_trials) == set(moves) and len(moves) == len(all_trials) == 5
    signed = [810, 1820] if brief["load"] > 0 else [-810, -1820]
    for choices in all_trials.values():
        assert len(choices) == 36
        assert {case["load_pn_nm"] for case in choices} == set(signed)
    menu = placement.comparison(spec, game, record)
    counts = {code: sum(t["passed"] for t in ts) for code, ts in all_trials.items()}
    return request, {
        "selected": record["best"],
        "rank": menu["selected_rank"],
        "top": menu["best_utility"],
        "all_ok": menu["all_conditions"],
        "passed": counts,
    }


@pytest.fixture
def bundled_drive(tmp_path, monkeypatch):
    """Use the same two bundled CAD records as the standalone placement command."""
    demo.inputs(tmp_path, Path.cwd())
    for item in (*placement.PINS, REPORT, REVERSE):
        dest = tmp_path / item
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(item, dest)
    monkeypatch.chdir(tmp_path)
    # Both caches key on relative paths or mesh names. Isolate the working directory.
    cad.cache_clear()
    grid_for.cache_clear()
    try:
        yield
    finally:
        grid_for.cache_clear()
        cad.cache_clear()


@pytest.mark.usefixtures("bundled_drive")
def test_placement_for_each_direction():
    result = read(REPORT)
    stock = read(placement.STOCK)["observations"]
    assert result["snapshot"] == distribution.inventory()["nanollm"]
    for key in ("revision", "adapter_sha256", "weights_sha256", "checkpoint"):
        assert result[key] == stock[key]
    for file in (placement.GRID, placement.STOCK, placement.MODELS, REVERSE):
        assert result["inputs"][str(file)] == digest(file)
    reverse = read(REVERSE)
    assert reverse == dict(stock["request"], load=-810)
    grid = placement.table(placement.GRID)
    regular = result["forward"]
    for brief, case in [(stock["request"], regular), (reverse, result["reverse"])]:
        policy = case["live"]
        probs = policy["probabilities"]
        assert len(probs) == 5 and 0 < sum(probs) <= 1.000001
        assert all(0 <= x <= 1 for x in probs) and probs == sorted(probs, reverse=True)
        assert type(policy["unconstrained_top_is_legal"]) is bool
        assert 0 <= policy["legal_mass"] <= 1
        assert case["conditions"] == 180 and case["placement"] == result["adapter_sha256"]
        assert 0 < case["peak_bytes"] <= result["allocator_limit_bytes"] == 16 * 1024**3
        assert case["seconds"] > 0 and math.isfinite(case["seconds"])
        assert re.fullmatch(r"[0-9a-f]{64}", case["design"])
        request, scorecard = score(brief, grid, policy["moves"])
        assert {k: case[k] for k in scorecard} == scorecard
        assert case["all_ok"] == 0
        frozen = Recorded.open(placement.STOCK, "drive", stock["request"])
        if brief == stock["request"]:
            reference = frozen.predict(request.prompt, request.actions)
            assert reference == case["frozen"]
            assert case["matching_order"] and reference["moves"] == policy["moves"]
            assert policy["probabilities"] == pytest.approx(reference["probabilities"], abs=1e-5)
            assert policy["legal_mass"] == pytest.approx(reference["legal_mass"], abs=1e-5)
            assert reference["unconstrained_top_is_legal"] == policy["unconstrained_top_is_legal"]
        else:
            with pytest.raises(ValueError, match="changed"):
                frozen.predict(request.prompt, request.actions)
            _, fixed = score(reverse, grid, regular["live"]["moves"])
            assert fixed == result["reuse_on_reverse"]


@pytest.mark.parametrize("direction", ["forward", "reverse"])
def test_seat_the_selected_placement(tmp_path, direction):
    row = read(REPORT)[direction]
    dest = tmp_path / "selected"
    args = ["place", str(dest), "--opening", row["selected"]]
    if direction == "reverse":
        args.extend(["--brief", str(REVERSE)])
    cli.run(cli.parser().parse_args(args))
    drawing = read(dest / "design.json")["structure"]
    assert drawing["first_atoms"] + drawing["second_atoms"] == row["atoms"] == 15824
    assert drawing["sha256"] == digest(dest / "design.xyz")
    spark = row["structure"]
    assert spark["sha256"] == row["xyz"] and re.fullmatch(r"[0-9a-f]{64}", row["xyz"])
    for key in ("driver_rad", "follower_rad", "phase_teeth"):
        assert drawing[key] == pytest.approx(spark[key], abs=1e-10, rel=0)
    for key in ("pose", "first_atoms", "second_atoms"):
        assert drawing[key] == spark[key]
