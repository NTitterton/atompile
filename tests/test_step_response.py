"""Cross-check short and long motion using synthetic training measurements."""

import math
from pathlib import Path

import pyarrow as pa
import pytest

from nanollm.workshop import mounting_repeats as study
from nanollm.workshop import repeat_archive, shim_archive, shims, two_archive


@pytest.fixture
def steps(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    from workshop import step_response

    return step_response


def launches(mod, panel, index):
    site = shims.sites()["train"][index]
    mask = [dict(passed=[1] * 8, work=0.8)] * 6
    game = shim_archive.game_row(panel, index, site, mask)
    launches = []
    observations = []
    for j, build in enumerate(dict.fromkeys(shims.choices(site))):
        for drive in mod.game.STARTS:
            for slot, case in enumerate(site.trials()):
                mode = study.mode(panel)
                # Use the original archive writer to cross-check the independent reader.
                duration = mode["pitches"] * case["pitch_ps"]
                if drive == "speed":
                    duration += 0.5 * case["pitch_ps"] if case["cold"] else 0
                    n = math.ceil(duration / mode["dt"])
                else:
                    n = 2 * math.ceil(0.5 * duration / mode["dt"])
                sign = math.copysign(1, case["load_pn_nm"])
                result = dict(
                    status="completed",
                    admissible=True,
                    credit=0.8,
                    failures=[],
                    failed=[],
                    steps=n,
                    requested_steps=n,
                    dt_ps=duration / n,
                    initial_phase_teeth=0.12,
                    load_work_ev=19.0,
                    peak_reaction_nn=5.0,
                    min_r_over_sigma=0.73,
                    peak_phase_teeth=0.22,
                    throughput=1.0,
                    late_throughput=1.0,
                    target_driver_rad_ps=2.0 * sign / case["pitch_ps"],
                )
                row = two_archive.measurement(game["id"], j, drive, slot, build, case, mode, result)
                launches.append(row)
                if drive == "torque" and mode["pitches"] == 48:
                    scale = -0.5 * row["target_driver_rad_ps"] * row["pitch_ps"]
                    observations.append(
                        dict(
                            id=game["id"],
                            candidate=j,
                            case=row["case"],
                            status="completed",
                            requested_steps=n,
                            steps=n,
                            angles=[t * scale for t in (8, 16, 24, 48)],
                            early=1.0,
                            late=1.0,
                            first_support=None,
                            first_clearance=None,
                            first_phase=None,
                        )
                    )
    return game, launches, observations


class Example:
    sha256 = "synthetic"

    def __init__(self, mod):
        g, m, w = [], [], []
        for name in mod.GRID:
            assert study.mode(name) == dict(zip(("pitches", "dt"), mod.GRID[name], strict=True))
            for i in study.indices(name):
                row, measurements, windows = launches(mod, name, i)
                g.append(row)
                m.extend(measurements)
                w.extend(windows)
        self.tables = dict(
            games=pa.Table.from_pylist(g, schema=shim_archive.GAMES),
            measurements=pa.Table.from_pylist(m[::-1], schema=two_archive.MEASUREMENTS),
            windows=pa.Table.from_pylist(w, schema=repeat_archive.WINDOWS),
        )

    def batches(self, name, split):
        assert split == "train"
        yield from self.tables[name].to_batches(max_chunksize=511)


def test_training_archive(steps):
    data = steps.report(Example(steps))
    assert len(data["matched"]) == 6
    assert data["matched"]["train-resolution"]["torque"]["starts"] == 3048
    for mode in ("speed", "torque"):
        r = data["refinement"][mode]
        assert r["starts"] == r["completed"] == 3048
        assert r["pass_sequences"] == {"111": 3048}
        assert r["fields"]["load_work_ev"]["equal"] == 3048
        assert data["matched"]["long-deep"][mode]["both_passed"] == 1512
    for obs in data["same_interval"].values():
        assert sum(o["comparable"] for o in obs.values()) == 1512
        assert all(o["over_1e_10"] == o["changed_speed_band"] == 0 for o in obs.values())


def test_keep_failures_distinct_from_missing_endpoints(steps):
    row = dict.fromkeys(steps.FIELDS["torque"], 1.0)
    a = dict(row, status="completed", admissible=True, failures=[])
    b = dict(a, admissible=False, failures=["settled"], late_throughput=0.8)
    c = dict(a, admissible=False, failures=["completed"], status="slipped")
    report = steps.differences([(a, b), (a, a), (c, a)], "torque")
    assert report["changes"] == 2 and report["changes_incomplete"] == 1
    assert report["completed"]["late_throughput"]["mean"] == pytest.approx(-0.1)
    assert report["completed_and_changed"]["late_throughput"]["median_abs"] == pytest.approx(0.2)
    assert report["failures_on_change"] == {"completed": 1, "settled": 1}
    key = (4, 0, "torque", "warm_forward")
    rows = dict(
        zip(
            steps.labels.SHORT,
            ({key: a}, {key: b}, {key: dict(a, late_throughput=0.93)}),
            strict=True,
        )
    )
    r = steps.refinement(rows, "torque")
    assert r["pass_sequences"] == {"101": 1}
    assert r["fields"]["late_throughput"]["smaller"] == 1


def test_same_interval_and_force(steps):
    key = (4, 0, "torque", "warm_forward")
    a = dict(
        requested_steps=100,
        dt_ps=0.005,
        status="completed",
        late_throughput=0.75,
        failures=["support"],
    )
    b = dict(
        a,
        id="long.0004",
        steps=300,
        requested_steps=300,
        late_throughput=1.0,
        failures=["phase"],
        pitch_ps=10.0,
        target_driver_rad_ps=0.2,
    )
    w = dict(
        b,
        early=1.0,
        late=1.0,
        angles=[-8.0, -16.0, -24.0, -48.0],
        first_support=None,
        first_clearance=None,
        first_phase=101,
    )
    obs = {(b["id"], 0, key[-1]): w}
    out = steps.prefix({key: a}, {key: b}, obs)
    r = out["same_step"]
    assert r["speed"]["median_abs"] == 0.25 and r["changed_speed_band"] == 1
    assert r["changed_crossing"] == dict(support=1, clearance=0, phase=0)
    w["first_phase"] = 100
    b["dt_ps"] = math.nextafter(a["dt_ps"], 0)
    r = steps.prefix({key: a}, {key: b}, obs)["roundoff"]
    assert r["changed_crossing"]["phase"] == 1
    w["early"] = 0.5
    with pytest.raises(ValueError):
        steps.prefix({key: a}, {key: b}, obs)


@pytest.mark.parametrize(
    "change",
    [
        "missing",
        "duplicate",
        "id",
        "steps",
        "clock",
        "dt_ps",
        "failures",
        "min_r_over_sigma",
        "initial_phase_teeth",
        "load_work_ev",
    ],
)
def test_invalid_pairs(steps, change):
    a, x, _ = launches(steps, "half", 4)
    b, y, _ = launches(steps, "quarter", 4)
    groups = dict(half={4: a}, quarter={4: b})
    if change == "missing":
        y.pop()
    elif change == "duplicate":
        y.append(y[0])
    else:
        y[0][change] = dict(
            id="test.0004",
            steps=1,
            clock=27,
            dt_ps=0.02,
            failures=["phase"],
            min_r_over_sigma=0.61,
            initial_phase_teeth=0.16,
            load_work_ev=float("nan"),
        )[change]
    with pytest.raises(ValueError):
        steps.index(groups, x + y)
