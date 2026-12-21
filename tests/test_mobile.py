from dataclasses import asdict

import numpy as np
import pytest

from atompile.mobile import SCHEMAS, STEPS, Plan, matrix, series, validate
from nanollm.gears.flexible import HEAT_COLUMNS


def test_physical_vector_layout_and_null_thermal_values():
    pos = np.arange(36).reshape(12, 3) / 7
    assert np.array_equal(np.array(matrix(pos).to_pylist()[0]), pos)
    with pytest.raises(ValueError):
        matrix(pos[:, :2])
    tags = dict(split="diagnostic", design="sample", pair_sha256="abc", plan="one", stage="bath")
    values = {k: np.arange(2, dtype="float64") for k in HEAT_COLUMNS}
    table = series(STEPS, tags, values)
    assert table.num_rows == 2
    assert table["input_work_ev"].null_count == 2 and table["bath_heat_ev"].null_count == 0
    assert table["step"].to_pylist() == [0, 1]
    with pytest.raises(ValueError):
        series(STEPS, tags, {**values, "kinetic_ev": [0, np.inf]})


def test_missing_bath_and_incomplete_integrations_do_not_publish():
    plan = Plan("warm", 0.1, 1, 300, 1)
    a = ["a", "b"]
    doc = dict(
        version="mobile-v1",
        complete=True,
        limit=None,
        source=dict(plans=[asdict(plan)], pairs=a),
        plans=[asdict(plan)],
        files=dict.fromkeys(SCHEMAS),
        rows={
            k: dict(mobile_steps=70002, mobile_frames=72, mobile_topology=1, rigid_control=9000)
            for k in a
        },
        designs={
            k: dict(
                trials=dict(
                    warm=dict(
                        bath=dict(complete="xyz", steps=10000, saved_frames=11),
                        driven=dict(complete="xyz", steps=60000, saved_frames=61),
                    )
                )
            )
            for k in a
        },
    )
    validate(doc)
    with pytest.raises(ValueError, match="Incomplete"):
        validate(dict(doc, complete=False))
    stage = doc["designs"]["b"]["trials"]["warm"]
    stage["bath"]["complete"] = None
    with pytest.raises(ValueError, match="checkpoint"):
        validate(doc)
    del stage["bath"]
    with pytest.raises(ValueError, match="thermal"):
        validate(doc)


def test_both_reference_index_spaces_preserve_caps():
    from atompile.mobile import reference_indices

    src = np.array([1, 2, -1, 0, 1, -1])
    caps = np.array([[1, 0], [0, 2]], dtype=np.int32)
    left, right = np.array([12, 15, 22]), np.array([11, 21, 16])
    ids, ed = reference_indices(src, 3, caps, (left, right))
    assert ids.tolist() == [15, 22, -1, 11, 21, -1]
    assert ed.tolist() == [[15, 12], [11, 16]]
    base, pairs = reference_indices(src, 3, caps, None)
    assert np.array_equal(base, src) and np.array_equal(caps, pairs)


def test_switching_distance_diagnostics():
    from types import SimpleNamespace

    from atompile.mobile import distances

    # Two carbon atoms and one terminating H outside its parent's cutoff.
    frame = SimpleNamespace(numbers=np.array([6, 6, 1]), bonds=np.array([[0, 1], [1, 2]]))
    x = np.array([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [-1.1, 0.0, 0.0]])
    data = distances(frame, x, 1)
    assert data["extended_bond_ids"] == [1] and data["nearby_ch"] == [[2, 0]]
    assert data["extended_lengths_angstrom"] == [2.6] and data["nearby_ch_angstrom"] == [1.1]
    with pytest.raises(ValueError, match="Mismatched"):
        distances(frame, x, 0)
    x[2] = [2.6, 0.0, 0.0]
    assert not any(distances(frame, x, 0).values())


def test_cutoff_recrossings_use_snapshot_times_and_distinct_site_ids():
    from types import SimpleNamespace

    from atompile.mobile import changes, distances

    frame = SimpleNamespace(
        numbers=np.array([6, 6, 1]),
        bonds=np.array([[0, 1], [1, 2]]),
        bushing=np.array([True, False, False]),
        source=np.array([68, 119, -1]),
    )

    def reading(r):
        return distances(
            frame, np.array([[0.0, 0.0, 0.0], [r, 0.0, 0.0], [r + 1.0, 0.0, 0.0]]), int(r >= 2.0)
        )

    trajectory = [
        (0.0, reading(2.4)),
        (0.1, reading(1.5)),
        (0.2, reading(2.2)),
        (0.3, reading(1.5)),
    ]
    [record] = changes(frame, trajectory)
    assert record["peak_angstrom"] == 2.4 and record["last_ps"] == 0.2
    assert not record["at_last_frame"] and record["snapshots"] == 2
    assert record["indices"] == [0, 1] and record["source_indices"] == [68, 119]
    assert record["bushing"] == [True, False]
    with pytest.raises(ValueError):
        changes(frame, trajectory[::-1])


def test_pick_first_balanced_window_and_keep_the_same_load():
    import json
    import runpy
    from pathlib import Path

    from atompile.mobile import check_window

    pick = runpy.run_path("scripts/speed_window.py")["crop"]
    assert pick(np.arange(11), [0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0]) == (0, 1.0)
    assert pick(np.arange(11), [0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0]) == (4, 9.0)
    assert pick(np.arange(11), [0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0]) == (2, 5.0)
    with pytest.raises(ValueError):
        pick([0, 6, 5, 8], [0, 1, 0, 1])
    settings = json.loads(Path("configs/speed-window.json").read_bytes())
    names = list(settings["masks"])
    results = {k: dict(pair_sha256=k) for k in names}
    rows = [
        dict(
            pitch_ps=p,
            results={
                k: dict(sha256=k, simulation=dict(accurate=(k == "tips" or p == 42))) for k in names
            },
        )
        for p in [39, 42]
    ]
    cfg = dict(
        protocol=settings,
        pairs=names,
        screen=rows,
        selected_ps=42,
        peak_ps=90.3,
        start_ps=87,
        plans=settings["plans"],
    )
    check_window(cfg, results)
    with pytest.raises(ValueError, match="speed window"):
        check_window(dict(cfg, start_ps=86), results)
    rows[0]["results"]["intact"]["simulation"]["accurate"] = True
    with pytest.raises(ValueError, match="speed window"):
        check_window(cfg, results)


def test_secondary_window_keeps_last_recorded_collision_frame():
    import json
    import runpy
    from pathlib import Path

    from atompile.mobile import check_window

    pick = runpy.run_path("scripts/collision_window.py")["first_collision"]
    settings = json.loads(Path("configs/speed-window.json").read_bytes())
    rows = []
    for ps in (39, 42, 48, 54):
        scores = {}
        for name in settings["masks"]:
            if name == "tips" or ps == 54:
                sim = dict(status="completed", accurate=True, admissible=True, elapsed_ps=ps * 16.0)
            else:
                sim = dict(
                    status="collision", accurate=False, admissible=False, elapsed_ps=ps + 0.085
                )
            scores[name] = dict(simulation=sim, sha256=str(ps) + name)
        rows.append(dict(pitch_ps=ps, results=scores))
    ps, start = pick(rows)
    assert ps == 39 and start == pytest.approx(33.085)
    cfg = dict(
        protocol=settings,
        study="collision",
        pairs=list(settings["masks"]),
        screen=rows,
        selected_ps=ps,
        start_ps=start,
        plans=settings["plans"],
    )
    designs = {p: dict(pair_sha256="39" + p) for p in cfg["pairs"]}
    check_window(cfg, designs)
    with pytest.raises(ValueError, match="window"):
        check_window(dict(cfg, start_ps=33), designs)
    with pytest.raises(ValueError):
        pick(rows[-1:])
