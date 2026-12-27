"""Check the schedule decomposition and reuse the exact feedback error definition."""

import copy
from pathlib import Path

import numpy as np
import pytest
from test_pitch_control import motion

from nanollm.bevel import drive_response as response
from nanollm.bevel import launch, launch_checks, pitch


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    import open_results

    return open_results


@pytest.mark.parametrize("sign", [1, -1])
def test_measure_prescribed_torque(sign):
    system, _, tr = motion(sign, "instant")
    reference = pitch.analyze(system, tr, "instant")
    table = [1.25] * 73
    result = response.measure(system, tr, table)
    for key in reference["full"]:
        assert reference["full"][key] == pytest.approx(result["full"][key])
    assert result["after"]["readings"] == 23
    assert result["before"]["readings"] == 49
    table[49] = 0.0
    with pytest.raises(ValueError, match="prescribed torque"):
        response.measure(system, tr, table)
    table[49] = 1.25
    table[-1] = 1.4
    with pytest.raises(ValueError, match="final torque"):
        response.measure(system, tr, table)
    table[-1] = 1.25
    tr[-2, launch.COLUMNS.index("load_ev")] += 0.002
    with pytest.raises(ValueError, match="dissipated energy"):
        response.measure(system, tr, table)


def test_earlier_state_checksum():
    arrays = {k: np.zeros((4, 3)) for k in ("x", "v", "f")}
    arrays["trace"] = rows = np.ones((4, len(launch.COLUMNS)))
    checksum = launch_checks.hash_arrays(*arrays.values())
    response.overlap(arrays, checksum)
    rows[-1, launch.COLUMNS.index("command_ev")] = 0.0
    response.overlap(arrays, checksum, 1.0)
    assert rows[-1, launch.COLUMNS.index("command_ev")] == 0
    with pytest.raises(ValueError):
        response.overlap(arrays, checksum, 0.0)
    arrays["x"][0, 2] = 1e-13
    with pytest.raises(ValueError):
        response.overlap(arrays, checksum, 1.0)


def test_reconstruct_crossover_from_records(study):
    # Exercise the entire analysis using the earlier traces as an unchanged response.
    # Replace only command labels. These are algebra checks, not a simulated treatment.
    _, _, meta, jobs, book, tables = study.exp.settings()
    original = study.exp.previous.read()
    raw = dict(plan=meta, host=original["host"], origin=original["origin"], records={})
    for job in jobs:
        item = copy.deepcopy(book[job.parent.name])
        windows = item["metrics"]["intervals"]
        for i, w in enumerate(windows):
            w["command"] = tables[job.name][i]
            w["clipped"] = w["command"] in (0.0, 2.0)
        item["metrics"] = dict(
            full=pitch.reduce(windows),
            before=pitch.reduce(windows[:49]),
            after=pitch.reduce(windows[49:]),
            intervals=windows,
        )
        raw["records"][job.name] = item
    report = study.summarize(raw)
    assert report["extra_steps"] == 1256250
    assert report["extra_steps"] + report["inherited_samples"] == 1620006
    assert report["frames"] == 870
    delta = report["comparison"]["crossover"]["output_mae"]
    assert delta["total"] == delta["history_and_step"] != 0.0
    assert delta["commands"] == 0.0
    for step, values in report["comparison"]["constant"].items():
        assert values["mean_output_mae"]["instant"] == 0.0
        assert values["mean_output_mae"]["average"] == pytest.approx(
            -study.base.read(study.exp.previous.REPORT)["comparison"][step]["output_mae"]
        )
    windows[49]["command"] += 1.0
    with pytest.raises(ValueError, match="windows"):
        study.summarize(raw)


def test_history_headers(study):
    _, parent, meta, jobs, *_ = study.exp.settings()
    code = study.fingerprint(meta)
    for j in jobs:

        def tag(k, job=j):
            return study.identity(job, k, parent, meta, code)[0]

        assert tag(0) == parent
        if j.method == "crossed":
            assert tag(36) == parent
            assert tag(37) == tag(97) == meta["histories"]
            assert tag(98) == code
        else:
            assert tag(1) == code
