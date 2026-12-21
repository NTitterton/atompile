"""Portable simulation uses the printed request and the original rigid rotor potential."""

import gzip
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest

from nanollm.gears import parts
from nanollm.gears import turn_live as live
from nanollm.gears.bank import GEARS


def example():
    return live.request(live.EXAMPLE.read_bytes())


def test_every_cad_is_bundled_and_checked(tmp_path):
    names = {k for group in GEARS.values() for mesh in group for k in mesh.split("-")}
    assert names == live.CAD.keys()
    for name in names:
        path = live.resources.DRIVE_PREVIEW.with_name(f"{name}.mmp.gz")
        assert live.read_cad(path, name).startswith(b"mmpformat")
    bad = tmp_path / "sample"
    bad.write_bytes(gzip.compress(b"wrong"))
    with pytest.raises(ValueError, match="CAD"):
        live.read_cad(bad, "S16")


def test_build_isolated_reference_and_export(tmp_path):
    live.setup(tmp_path, "P6-P6")
    reference = tmp_path / parts.REFERENCE
    assert pq.ParquetFile(reference).num_row_groups == 1
    mesh = parts.Mesh.parse("P6-P6", reference=reference)
    row = dict(
        status="completed", clock=1, initial_phase_teeth=0.05, span_angstrom=32, axial_angstrom=2
    )
    assert live.structure(tmp_path, mesh, dict(status="unseated")) is None
    result = live.structure(tmp_path, mesh, row)
    first, second = mesh.place(mesh.poses(0, 1.05, 32, 2))
    assert result["atoms"] == len(first) + len(second)
    with np.load(tmp_path / "pose.npz", allow_pickle=False) as content:
        n = len(first)
        assert n == int(content["driver_count"])
        assert np.array_equal(content["atomic_numbers"], np.r_[first.numbers, second.numbers])
        assert np.array_equal(content["positions_angstrom"], np.vstack([first.xyz, second.xyz]))
        assert np.array_equal(
            content["bonds"], np.vstack([mesh.driver.bonds, mesh.follower.bonds + n])
        )
    lines = (tmp_path / "pose.xyz").read_text().splitlines()
    assert int(lines[0]) == len(lines) - 2 == result["atoms"]
    assert (tmp_path / live.RECIPES).is_file()


def test_refined_conditions_and_scoring():
    request = example()
    recipe = json.loads(live.RECIPES.read_bytes())
    queue = list(live.scenarios(request, recipe, refined=True))
    assert len(queue) == 8
    a, b = queue[:4], queue[4:]
    for (t1, n1, c1), (t2, n2, c2) in zip(a, b, strict=True):
        assert t1 == 2 * t2 and n1 == n2 and c1 == c2
    assert a[-1][2]["load_pn_nm"] == -request.load
    assert a[1][2]["load_pn_nm"] == request.load * 1.35
    assert set(row[1] for row in queue) == set(live.ta.CASES)
    r = dict(
        status="completed",
        accurate=True,
        min_r_over_sigma=0.69,
        peak_reaction_nn=9,
        ratio_fraction=0.99,
        peak_phase_teeth=0.3,
    )
    assert live.failures(r, request) == []
    assert live.failures(dict(r, peak_reaction_nn=9.01, ratio_fraction=1.06), request) == [
        "support",
        "ratio",
    ]
    assert live.failures(dict(status="collision"), request) == ["collision"]
    results = {
        (c, t, key): dict(credit=score, admissible=score > 0)
        for t, key, _ in queue
        for c, score in (("220", 0), ("112", 0.61))
    }
    pair = [dict(code=k) for k in ("112", "220")]
    left = live.grade_pair(pair, results, 0.005)
    right = live.grade_pair(pair[::-1], results, 0.005)
    assert left["left_reward"] == -right["left_reward"] > 0
    assert left["placements"]["112"]["passes"] == 4
    assert left["placements"]["220"]["mean"] == 0
    assert live.grade_pair([pair[0], pair[0]], results, 0.005)["left_reward"] == 0


def test_validate_every_parameter_before_build(tmp_path):
    args = asdict(example())
    for patch in (
        {"stride": 1},
        {"mesh": "../unknown"},
        {"goal": "charge"},
        {"start": True},
        {"trial": "111"},
        {"pitch": 18.5},
        {"support": 0},
        {"load": -1820},
        {"prefix": 3},
    ):
        with pytest.raises(ValueError):
            live.request(json.dumps(args | patch))
    with pytest.raises(FileExistsError):
        live.simulate(tmp_path)
    for patch in ({"workers": 0}, {"right": "333"}, {"left": "unknown"}, {"refined": 1}):
        with pytest.raises(ValueError):
            live.simulate(tmp_path / "results", **patch)
    broken = tmp_path / "broken"
    broken.write_bytes(b"[]" * 5000)
    with pytest.raises(ValueError):
        live.simulate(tmp_path / "results", path=broken)
    assert not Path(tmp_path / "results").exists()


def test_missing_center_keeps_true_observation_in_result():
    for label in ("slipped", "unseated", "blocked", "unresolved", "unresolved work balance"):
        text = f"Trial 220 at nominal settings {label}."
        assert live.model_view(text) == "Trial 220 at nominal settings collision."
    assert (
        live.model_view("Trial 220 at nominal settings completed.")
        == "Trial 220 at nominal settings completed."
    )
    assert live.player("short-direct+mean") == ("short-direct", "mean")
    assert live.player("short-league+league") == ("short-league", "league")
    for label in ("220+league", "short-sft+", "short-league+hidden", "short-direct+mean+league"):
        with pytest.raises(ValueError):
            live.player(label)


def test_short_proposals_match_the_36_condition_order(monkeypatch):
    from types import SimpleNamespace

    trials = live.turn_trials
    brief = live.request(Path("examples/briefs/cycle-placement.json").read_bytes())
    calls = []
    monkeypatch.setattr(trials, "grid_for", lambda key: SimpleNamespace(mesh=key))
    monkeypatch.setattr(trials, "Grid", lambda mesh, clock: SimpleNamespace(clock=clock))

    def fake(grid, i, j, loads, speeds):
        calls.append((i, j))
        for torque in loads:
            for time in speeds:
                y = (i + 10 * j + torque / 100 + time / 1000) / 200
                yield dict(
                    span_id=i,
                    axial_id=j,
                    clock=grid.clock,
                    load_pn_nm=torque,
                    pitch_ps=time,
                    status="completed",
                    steps=round(2 * time / 0.02),
                    ratio_fraction=1,
                    phase_std_teeth=0.02,
                    peak_phase_teeth=0.04,
                    min_r_over_sigma=0.75,
                    peak_reaction_nn=1,
                    energy_error_fraction=0,
                    delivery_fraction=y,
                )

    monkeypatch.setattr(trials.moving, "play_location", fake)
    bench = trials.Bench(brief, workers=2)
    measured = bench.measure("121")
    assert len(calls) == 9
    assert measured.signal.shape == (75,)
    assert measured.signal.dtype == np.float32
    assert measured.passed.all()
    assert measured.features["all_delivered"] == pytest.approx(measured.delivery.mean())
    i, j, k = brief.point("121")
    for n, (dx, dy, dl, dt) in enumerate(live.kinetic.OFFSETS.T):
        expected = (i + dx + 10 * (j + dy) + (8.1, 18.2)[dl] + (0.054, 0.018)[dt]) / 200
        assert measured.delivery[n] == pytest.approx(expected)
    assert measured.league == bench.measure("121").league and len(calls) == 9
    codes = ["121", "111", "241", "120", "221"]
    assert trials.shortlist(bench, codes, "mean")[0] == "241"
    assert trials.shortlist(bench, codes, "league")[0] == "241"
    assert len(bench) == 5 and len(calls) == 45
    with pytest.raises(ValueError, match="distinct"):
        trials.shortlist(bench, codes[:-1] + ["111"], "mean")
    with pytest.raises(ValueError, match="conditions"):
        bench.stress([brief.point("121")], 360, 18)


def test_probe_designer_receives_only_its_own_five_calls():
    from nanollm.gears import cycle_exam
    from nanollm.gears import probe_picker as picker

    trials = live.turn_trials
    weights = {k: np.zeros((3, *s), np.float32) for k, s in picker.shapes("geometry").items()}
    searcher = picker.Searcher("geometry", weights)
    seen = []

    class Restricted:
        def measure(self, code):
            seen.append(code)
            assert len(seen) <= 5
            return trials.Reading(np.ones(36, bool), np.zeros(36), 0.2, {})

    for fixed in (True, False):
        seen.clear()
        text = cycle_exam.example()["episode"]["prompt"]
        choice, history = trials.probe(Restricted(), text, searcher, fixed=fixed)
        assert list(history) == seen == list(live.ta.CODES[:5])
        assert choice == seen[0]
