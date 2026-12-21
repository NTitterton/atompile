"""Round trip a small paired mechanical study through the public reader without simulation."""

import importlib
import json
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pytest

from atompile.fetch import digest
from atompile.snapshot import Snapshot
from atompile.tasks import fingerprint as identifier
from nanollm.gears.surface import Grid
from nanollm.gears.tournament import fingerprint
from nanollm.posttrain.moving_arena import MovingBrief


@pytest.fixture
def scripts(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    return [
        importlib.import_module(k)
        for k in ("robust_turns", "robust_results", "robust_package", "check_cycles")
    ]


def fake(k, peak=3.0):
    n = k.pitches + 0.5 * k.cold
    return dict(
        mesh=k.mesh,
        span_angstrom=k.span,
        axial_angstrom=k.axial,
        clock=k.clock,
        load_pn_nm=k.load,
        pitch_ps=k.pitch,
        dt_ps=k.dt,
        cold_start=k.cold,
        sigma_multiplier=k.scale,
        steps=round(k.pitch * n / k.dt),
        initial_phase_teeth=0.01,
        requested_pitches=k.pitches,
        elapsed_ps=k.pitch * n,
        status="completed",
        ratio_fraction=1.0,
        peak_phase_teeth=0.1,
        phase_std_teeth=0.01,
        min_r_over_sigma=0.72,
        peak_reaction_nn=peak,
        peak_motor_torque_pn_nm=1234.0,
        rms_motor_torque_pn_nm=245.0,
        positive_work_ev=8.0,
        net_work_ev=4.0,
        load_work_ev=5.0,
        delta_energy_ev=-1.0,
        energy_error_ev=0.0,
        energy_error_fraction=0.0,
        delivery_fraction=5.0 / 9.0,
    )


def build(scripts):
    rt, results, package, check = scripts
    cfg = json.loads(rt.CFG.read_bytes())
    q = MovingBrief("S8-S8", 1, 2, 1, 1, 360, 18, 10, "tracking")
    part = SimpleNamespace(teeth=8)
    mesh = SimpleNamespace(key=q.mesh, driver=part, follower=part)
    grid = Grid(mesh, 0)
    prompt = "Choose an installation"
    i = identifier(prompt)
    raw = {}
    actions = dict(zip(results.ARMS, ("221", "220"), strict=True))
    trials = {}
    for arm, code in actions.items():
        for phase, case, key in rt.conditions(grid, q, code, cfg):
            assert key == check.requested(cfg, q, code, phase, case)
            if phase == "refined" and case == "reverse":
                row = dict(status="unseated", steps=0, reason="No initial collision-free mesh")
            else:
                row = fake(key, 12.0 if case == "far" and code == "220" else 3.0)
            raw[key] = row
            trials[arm, phase, case] = dict(rt.regrade(row, key, q, mesh), token=key.token)
    request = dict(
        actions=actions,
        strict=True,
        same=False,
        passes=dict(zip(results.ARMS, (36, 28), strict=True)),
        brief=q,
        trials=trials,
    )
    plan = dict(
        config=fingerprint(cfg),
        requests=1,
        cases=fingerprint(sorted(k.token for k in raw)),
        counts=dict(short=2, primary=8, refined=8),
        context="local-fixture",
    )
    refs = {i: dict(prompt=prompt, details=json.dumps(asdict(q)))}
    panel = results.Graded(cfg, plan, raw, {i: request}, {})
    return panel, refs


def test_failure_costs_and_step_changes(scripts):
    _, results, _, _ = scripts
    panel, refs = build(scripts)
    primary = results.assess(panel, "primary")
    refined = results.assess(panel, "refined")
    p = primary["all"]
    assert p["pass_every"] == dict(robust=1, nominal=0, both=0, gained=1, lost=0)
    assert p["overall"]["difference"] == pytest.approx(5 / 36)
    assert p["overall"]["common_difference"] == 0
    assert p["reasons"]["nominal_target"] == dict(support=1)
    assert refined["all"]["overall"]["neither"] == 1
    assert refined["all"]["cases"]["reverse"]["common_difference"] is None
    sensitivity = results.sensitivity(panel, panel, "primary", "refined")
    assert sensitivity["distinct"] == 8 and sensitivity["state_changes"] == 2
    assert sensitivity["grades"]["robust_target"]["overall"]["changed"] == 1
    assert results.sensitivity(panel, panel, "refined", "refined")["state_changes"] == 0


def test_verify_grades_on_readback(scripts):
    _, results, package, check = scripts
    panel, refs = build(scripts)
    i, row = next(iter(panel.rows.items()))
    info = package.request(i, row, refs[i], panel.cfg["cases"])
    assert check.check_request(info) == row["brief"]
    all_grades = list(package.grades(i, row))
    assert len(all_grades) == 18
    for config, raw in panel.trials.items():
        motion = package.motion(config, raw)
        record = next(r for r in all_grades if r["token"] == config.token)
        recovered = pa.Table.from_pylist([motion], schema=package.SCHEMA["motions"]).to_pylist()[0]
        assert check.grade(panel.cfg, row["brief"], info, record, recovered) == raw
        with pytest.raises(ValueError, match="accounting"):
            check.grade(panel.cfg, row["brief"], info, dict(record, delivery=0.99), recovered)
        with pytest.raises(ValueError):
            check.grade(panel.cfg, row["brief"], info, record, dict(recovered, span_angstrom=1.0))
    assert np.isclose(info["robust_primary"], 5 / 9)
    with pytest.raises(ValueError):
        check.check_request(dict(info, prompt="changed"))
    with pytest.raises(ValueError):
        check.check_request(dict(info, nominal_short_passes=36))
    with pytest.raises(ValueError):
        results.comparison([], [])


def test_shipped_tables_stand_alone(scripts, tmp_path):
    _, results, package, check = scripts
    panel, refs = build(scripts)
    root = tmp_path / "source"
    (root / "provenance").mkdir(parents=True)
    files = {}
    for name in ("Diamond_Machine_Parts.LICENSE", "catalog.json", "objects.csv", "labels.json"):
        path = "provenance/" + name
        file = root / path
        file.write_text("fixture")
        files[path] = dict(sha256=digest(file), bytes=file.stat().st_size)
    source = SimpleNamespace(files=files, root=root, sha256=panel.cfg["source"])
    note = dict(plan=panel.plan, physical=results.physical(panel))
    for phase in ("primary", "refined"):
        note[phase] = results.assess(panel, phase)
    out = tmp_path / "package"
    package_info = package.publish(panel, refs, source, out, note)
    assert package_info["rows"] == dict(requests=1, motions=18, grades=18)
    check.verify_files(out, expected_sha256=package_info["sha256"])
    receipt = check.check(Snapshot(out, sha256=package_info["sha256"]))
    assert receipt["grades"] == 18 and receipt["motions"] == 18
    with pytest.raises(ValueError):
        package.publish(panel, refs, source, out, note)
