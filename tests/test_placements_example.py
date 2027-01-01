"""Independently recover the order and work at fixed shaft locations."""

import runpy
from copy import deepcopy
from itertools import product
from pathlib import Path

import pytest

p = runpy.run_path("examples/assembly/placements.py")
drawings = p["LABELS"]
seat = dict(angle=0.0, field=[0.0] * 7 + [0.81], error=None)
ok = dict(
    status="completed",
    elapsed_ps=672,
    steps=134400,
    load_work_ev=38.0,
    net_work_ev=39.0,
    positive_work_ev=40.0,
    delta_energy_ev=1.0,
    energy_error_fraction=0.0,
    peak_reaction_nn=8.0,
    peak_phase_teeth=0.3,
    min_r_over_sigma=0.68,
    ratio_fraction=1.0,
    throughput=0.8,
    late_throughput=1.1,
    failures=[],
    admissible=True,
)


def trial(**changes):
    return dict(startup=dict(result=dict(ok, **changes)), later=[])


def test_unseated_and_motion():
    launch = p["launch"]
    assert launch(seat, trial())["work_eV"] == 38
    assert launch(seat, trial(positive_work_ev=80.0))["work_eV"] == 38
    assert launch(seat, trial(positive_work_ev=80.01))["faults"] == ["supply"]
    assert launch(seat, trial(positive_work_ev=79.0, delta_energy_ev=-2.0, net_work_ev=36.0))[
        "faults"
    ] == ["supply"]
    assert launch(dict(seat, angle=0.31), trial())["faults"] == ["setup_phase"]
    assert launch(dict(seat, field=[0.0, 6.0] + [0.0] * 5 + [0.66]), trial())["faults"] == [
        "setup_support",
        "setup_clearance",
    ]
    unseated = dict(angle=None, field=None, error="no equilibrium")
    assert launch(unseated, None)["faults"] == ["unseated"]
    collision = dict(intervals=[], initial=[0.0] * 12 + [0.61])
    assert launch(dict(seat, field=[0.0] * 7 + [0.61]), collision)["faults"] == [
        "collision",
        "setup_clearance",
    ]
    for release, row in [
        (unseated, trial()),
        (seat, collision),
        (seat, None),
        (seat, dict(trial(), later=[{}])),
    ]:
        with pytest.raises(ValueError):
            launch(release, row)


@pytest.mark.parametrize(
    "column,value,code",
    [
        ("ratio_fraction", 0.94, "ratio"),
        ("throughput", 1.21, "throughput"),
        ("late_throughput", 0.89, "settled"),
        ("peak_reaction_nn", 8.001, "support"),
        ("peak_phase_teeth", 0.301, "phase"),
        ("min_r_over_sigma", 0.679, "clearance"),
    ],
)
def test_rederive_fault(column, value, code):
    args = {column: value}
    with pytest.raises(ValueError):
        p["launch"](seat, trial(**args))
    launch = p["launch"](seat, trial(**args, admissible=False, failures=[code]))
    assert launch["faults"] == [code] and launch["work_eV"] == 0


def test_check_the_whole_grid():
    cfg = p["read"](p["PLAN"], p["RULE"])
    locations = list(product(cfg["spans_A"], cfg["axial_A"]))
    rows = []
    for name, index, pos in product(drawings, range(39), range(0, 16, 2)):
        rows.append(
            dict(
                key=[name, index, pos, "5fs"],
                release=seat,
                rows={d: trial() for d in p["DIRECTIONS"]},
            )
        )
    same = dict.fromkeys(drawings, locations.index((81.5, -5.75)))
    rankings = [
        dict(
            index=i, placement_A=list(mount), passing=16, two_way=8, work_eV=608.0, failed_checks={}
        )
        for i, mount in enumerate(locations)
    ]
    rankings.sort(
        key=lambda r: (
            sum((x - y) ** 2 for x, y in zip(r["placement_A"], [81.5, -5.75], strict=True)),
            r["placement_A"],
        )
    )
    report = dict(
        steps=134400 * 2496,
        controller_steps=16800 * 2496,
        attempts=2496,
        stage="calibrate",
        protocol=p["RULE"],
        rankings=dict.fromkeys(drawings, rankings),
        selection=same,
    )
    places, observations = p["check"](report, reversed(rows), cfg)
    assert places == locations
    assert len(list(p["cells"](places, observations))) == 624
    for broken in (rows[:-1], rows + [rows[0]], rows[1:] + [rows[-1]]):
        with pytest.raises(ValueError):
            p["check"](report, broken, cfg)
    changed = deepcopy(report)
    changed["selection"]["shims"] = 1
    with pytest.raises(ValueError, match="reproduce"):
        p["check"](changed, rows, cfg)


def test_all_measured_placements(tmp_path):
    if not p["SCORES"].exists():
        pytest.skip("Await the registered calibration trials")
    page, places, observations = p["search"]()
    rows = list(p["cells"](places, observations))
    assert len(rows) == 624
    for n, ranking in page["rankings"].items():
        assert sum(row[n + "_passes"] for row in rows) == sum(v["passing"] for v in ranking)
        assert sum(row[n + "_credit_eV"] for row in rows) == pytest.approx(
            sum(v["work_eV"] for v in ranking)
        )
    broken = tmp_path / "changed.json"
    broken.write_bytes(Path(p["SCORES"]).read_bytes() + b" ")
    with pytest.raises(ValueError, match="Changed file"):
        p["search"](broken)
