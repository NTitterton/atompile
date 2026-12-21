from pathlib import Path

import pytest

from nanollm.gears import large


def test_large_follower_wraps_at_32_teeth():
    mount = large.Mount(140.7, 4.0, 31)
    assert mount.shift(-0.1, 0.5).clock == 31
    for bad in (-1, 32, 0.5, True):
        with pytest.raises(ValueError):
            large.Mount(141, 4, bad)
    with pytest.raises(ValueError):
        large.Mount(141, 4, 0, second=1.0)


def test_matched_large_cycle_conditions():
    plan = large.read(Path("configs/large.json"))
    settings = large.settings(plan)
    assert settings == large.settings(plan)
    assert len(settings) == 32
    for load in plan["loads"]:
        starts = [c["start"] for c in settings if c["load_pn_nm"] == load]
        assert len(set(starts)) == 8 and all(i % 2 and 0 < i < 32 for i in starts)
    tasks = list(large.tasks(plan))
    assert len(tasks) == 1600
    arms = large.arms(plan)
    assert len(arms) == 8
    assert arms["compact_both"] == [60, 57, 140.7, 4.0, 3]
    assert arms["wide_stock"] == [0, 0, 141.55, -5.7, 13]
    seen = set()
    for task in tasks:
        k = task["setup"]
        period = task["case"]["pitch_ps"]
        assert task["case"] == dict(settings[k], pitch_ps=period)
        tag = k, period, task["arm"], task["fine"]
        assert tag not in seen
        if task["fine"]:
            assert (*tag[:-1], False) in seen
        seen.add(tag)


def test_large_trial_identity():
    plan = large.read(Path("configs/large.json"))
    move = large.arms(plan)["compact_both"]
    task = next(large.tasks(plan))
    metrics = dict(
        status="unseated",
        reason="No initial collision-free mesh",
        steps=0,
        accurate=False,
        admissible=False,
        utility=-1.0,
    )
    row = dict(
        recipe="key",
        task=task,
        move=move,
        metrics=metrics,
        digest=large.tournament.fingerprint(metrics),
    )
    assert large.validate(row, "key", task, plan, move, "mesh") is row
    with pytest.raises(ValueError):
        large.validate(row, "other", task, plan, move, "mesh")
    metrics["admissible"] = True
    with pytest.raises(ValueError):
        large.validate(row, "key", task, plan, move, "mesh")


def test_archived_large_row_checks_seating_failures_and_null_labels(monkeypatch):
    from types import SimpleNamespace

    import pyarrow as pa

    from atompile import large as archive

    plan = large.read(Path("configs/large.json"))
    task = next(large.tasks(plan))
    lookup = large.arms(plan)
    m = dict(
        status="unseated",
        steps=0,
        reason="Initial load is outside the engagement",
        admissible=False,
        accurate=False,
        utility=-1.0,
    )
    raw = dict(
        recipe="frozen",
        task=task,
        move=lookup[task["arm"]],
        metrics=m,
        digest=large.tournament.fingerprint(m),
    )
    monkeypatch.setattr(archive.retrofit, "mesh", lambda *a: SimpleNamespace(key="test"))
    r = archive.record(raw, plan)
    row = pa.Table.from_pylist([r], schema=archive.MOTION).to_pylist()[0]
    assert row["credit"] == 0 and row["delivery_fraction"] is None
    assert archive.recover(row, task, plan, "frozen", lookup) == raw
    for k, v in {"credit": 0.2, "start": 0, "delivery_fraction": 0.0, "reason": "changed"}.items():
        with pytest.raises(ValueError):
            archive.recover({**row, k: v}, task, plan, "frozen", lookup)


def test_large_pairing_resamples_setups_and_preserves_failures():
    import numpy as np

    from atompile import large as archive

    fail = dict(accurate=False, status="collision", admissible=False)
    success = dict(
        accurate=True,
        status="completed",
        admissible=True,
        peak_reaction_nn=5.0,
        positive_work_ev=8.0,
        load_work_ev=5.0,
        delta_energy_ev=-2.0,
        delivery_fraction=0.5,
    )
    rows = dict(
        compact_both=[success, fail],
        wide_stock=[fail, fail],
        compact_stock=[success, success],
        wide_both=[fail, success],
    )
    result = archive.estimates(rows, np.array([[0, 0], [0, 1], [1, 1]]))
    a = result["paired"]["compact_both_vs_wide_stock"]
    b = result["paired"]["compact_both_vs_compact_stock"]
    assert a["credit"]["difference"] == 0.25
    assert a["both_pass"] == 0 and a["common_delivery_left"] is None
    assert b["credit"]["difference"] == -0.25 and b["common_delivery_left"] == 0.5
    assert result["summary"]["wide_stock"]["mean_peak_nn_on_passes"] is None


def test_large_comparison_uses_matching_program_and_shape():
    from atompile.fetch import digest
    from nanollm.gears import pair_view

    cfg = Path("configs/large.json")
    plan = large.read(cfg)
    report = dict(
        source=dict(
            study=plan["version"],
            variant="compact_both",
            program=large.arms(plan)["compact_both"],
            config_sha256=digest(cfg),
        ),
        placement=dict(span=140.7, axial=4.0, clock=3),
        composition=dict(atoms=73560),
        driver=dict(teeth=16),
        follower=dict(teeth=32),
    )
    assert pair_view.speed_counts(report)["counts"] == {
        "50": 0,
        "80": 1,
        "100": 11,
        "125": 25,
        "150": 32,
    }
    report["source"]["program"][1] = 0
    with pytest.raises(ValueError, match="program"):
        pair_view.speed_counts(report)
    assert pair_view.speed_counts({"source": None}) is None


def test_large_reader_rejects_program_or_hash_changes_before_loading_coordinates(tmp_path):
    import json

    from atompile.fetch import digest
    from nanollm.gears import pair_view

    cfg = Path("configs/large.json")
    plan = large.read(cfg)
    p = large.arms(plan)["wide_stock"]
    report = dict(
        version="rotor-pair-v1",
        state="unseated_registration",
        source=dict(
            study=plan["version"], variant="wide_stock", program=p, config_sha256=digest(cfg)
        ),
        operation=dict(pitch_ps=150, load_pn_nm=900, support_nn=8),
        files={},
    )
    for k in ("geometry.npz", "pair.xyz", "pair.mol"):
        (tmp_path / k).write_bytes(b"fixture")
        report["files"][k] = digest(tmp_path / k)
    path = tmp_path / "pair.json"
    path.write_text(json.dumps(report))
    (tmp_path / "pair.xyz").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Unexpected large transmission"):
        pair_view.open_design(tmp_path)
    (tmp_path / "pair.xyz").write_bytes(b"fixture")
    p[0] += 1
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="Unexpected large transmission"):
        pair_view.open_design(tmp_path)
