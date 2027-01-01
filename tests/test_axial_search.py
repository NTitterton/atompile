"""Fair installation search, historical control, chronology and part integrity."""

from __future__ import annotations

import json
from itertools import product
from pathlib import Path

import numpy as np
import pytest
from test_shaft_spacing import example
from test_torque import native, pair

from atompile.fetch import digest
from scripts.workshop import axial_search as run

a = run.api
CONTROL = {"span_A": 79.5, "axial_A": -5.75}
ALT = {"span_A": 79.75, "axial_A": 1.0}


def test_ranges_and_counts():
    cfg = json.loads(a.RULE.read_bytes())
    assert digest(a.RULE) == a.PIN
    assert all(digest(Path(k)) == v for k, v in cfg["inputs"].items())
    a.validate(cfg)
    for field, value in (
        ("motor_pN_nm", 534),
        ("windows_ps", [672]),
        ("cap_eV", 81),
        ("axial_A", [0]),
        ("traversals", 1),
    ):
        with pytest.raises(ValueError):
            a.validate(dict(cfg, **{field: value}))
    order = a.schedule("calibrate")
    assert len(set(order)) == len(order) == 1224
    assert len(run.files("calibrate")) * run.CHUNK == len(order)
    assert set((n, j) for n, j, _, _ in order) == set(product([a.FIRST], a.EVEN))
    assert len({(d, z) for _, _, d, z in order}) == 153
    assert sum(z == -5.75 for _, _, _, z in order) * 2 == 144
    final = a.schedule("confirm", ALT)
    assert len(set(final)) == len(final) == 32
    assert set(final) & set(order) == {(a.FIRST, j, 79.75, 1.0) for j in a.EVEN}
    for stage, panel, limit, starts in zip(
        a.STAGES, (order, final), a.MAX_STEPS, a.ATTEMPTS, strict=True
    ):
        steps, keys = a.conditions(stage)
        assert len(panel) * len(steps) * 2 * len(keys) == starts
        assert (
            sum(134400 if step == "5fs" else 537600 for step in steps)
            * 2
            * 3
            * len(keys)
            * len(panel)
            == limit
        )


@pytest.mark.parametrize(
    "v",
    [
        None,
        {},
        dict(ALT, axial_A=True),
        dict(ALT, span_A=79),
        dict(ALT, axial_A=0.1),
        dict(ALT, foo=0),
    ],
)
def test_one_recorded_pair(v):
    with pytest.raises(ValueError):
        a.schedule("confirm", v)
    with pytest.raises(ValueError):
        a.schedule("calibrate", ALT)


def test_ties_demand_two_directions_then_work():
    raw = {key: {k: example(False) for k in product(a.EVEN, a.DIRECTIONS)} for key in a.MOUNTS}
    assert a.choose(raw)["winner"] == CONTROL
    first, second = a.DIRECTIONS
    raw[a.REFERENCE].update({(i, first): example() for i in [0, 2]})
    extra = a.mount(ALT)
    raw[extra].update({(0, d): example() for d in a.DIRECTIONS})
    assert a.choose(raw)["winner"] == ALT
    raw[a.REFERENCE][2, first] = example(False)
    raw[a.REFERENCE][0, second] = dict(example(), work_eV=100.0)
    assert a.choose(raw)["winner"] == CONTROL
    raw[extra][4, second] = dict(example(False), first=True, first_failure=2)
    choice = a.choose(raw)
    assert choice["winner"] == ALT
    assert choice["ranking"][0]["credited_eV"] == 198.0
    raw[extra][0, first]["work_eV"] = float("nan")
    with pytest.raises(ValueError):
        a.choose(raw)
    del raw[extra]
    with pytest.raises(ValueError):
        a.choose(raw)


def test_pairwise_verdict():
    d, z = a.mount(ALT)
    prior = json.loads(Path("reports/prepared-launch.json").read_bytes())["grades"]
    baseline = json.loads(Path("reports/shaft-spacing.json").read_bytes())
    data = {
        (n, "prepared", d, step, m): {k: example() for k in product(range(16), a.DIRECTIONS)}
        for n, step, m in product((a.FIRST, a.SECOND), a.STEPS, a.METHODS)
    }
    mode = (a.FIRST, "prepared", d, "1.25fs")
    data[(*mode, "nominal")][3, a.DIRECTIONS[1]] = example(False)
    data[(*mode, "nominal-minus")][7, a.DIRECTIONS[0]] = example(False)
    rec = a.confirm(data, ALT, baseline, prior)
    assert rec["primary"]["before"] == 0 and rec["primary"]["after"] == 15 and not rec["all_odd"]
    assert rec["by_gear"][a.FIRST]["odd"]["all_angles"] == 14
    assert rec["against_spacing"][a.SECOND]["all"]["after"] == 32
    with pytest.raises(ValueError):
        a.confirm(data, ALT, dict(baseline, choice=ALT), prior)
    del data[(*mode, "nominal")]
    with pytest.raises(ValueError):
        a.confirm(data, ALT, baseline, prior)


@native
def test_unseated_control():
    mesh = pair()
    steps, methods = a.conditions("confirm")
    cfg = dict(span_angstrom=79.5, axial_angstrom=-5.75, clock=5)
    old = run.solver.scan(mesh, 5, 79.5, methods)
    fresh = run.seating(mesh, cfg, methods)
    assert run.encode(fresh) == run.encode(old)
    seen = run.solver.inspect(fresh, methods)
    assert run.encode(run.subset(fresh)) == run.encode(run.solver.scan(mesh, 5, 79.5, ("nominal",)))
    assert all(theta is None for theta, _, _ in seen.values())


@native
def test_axial_sign_at_contact():
    # The three-site fixture has a radius near 2 Å. Use its actual contact range.
    mesh = pair()
    _, methods = a.conditions("confirm")
    angles = []
    for z in (-0.25, 0.25):
        cfg = dict(span_angstrom=7.6, axial_angstrom=z, clock=0)
        after = run.seating(mesh, cfg, methods[::-1])
        assert run.encode(after) == run.encode(run.seating(mesh, cfg, methods))
        assert after["equilibria"][0] is not None
        angles.append(after["equilibria"][0])
        choices = run.solver.inspect(after, methods)
        for angle, point, _ in choices.values():
            assert angle is not None
            assert np.array_equal(point, mesh.contacts(mesh.poses(0, angle, 7.6, z)))
    assert abs(angles[0] - angles[1]) > 0.0001


def test_checks_use_both_sequences(tmp_path):
    task = a.schedule("calibrate")[0]
    base = tmp_path / "calibrate"
    stamp = "c" * 64
    for i, phase in enumerate(run.PHASES):
        (base / phase).mkdir(parents=True)
        run.store.save(
            run.old.path(base / phase, task), dict(phase=phase, identity=stamp, data={"n": i}), 1000
        )
    assert run.collect(base, task, "calibrate", "measure", stamp) == {"n": 0}
    with pytest.raises(ValueError, match="header"):
        run.collect(base, task, "calibrate", "measure", "d" * 64)
    with pytest.raises(ValueError, match="Unequal"):
        run.collect(base, task, "calibrate", "repeat", stamp)


@pytest.mark.parametrize("stage", a.STAGES)
def test_published_part_checks(stage):
    path = run.OUTPUT[stage]
    if not path.is_file():
        pytest.skip("Await the registered trajectories")
    doc = json.loads(path.read_bytes())
    assert doc["protocol"] == a.PIN and doc["runner"] == digest(Path(run.__file__))
    assert doc["analysis"] == digest(Path(a.__file__))
    assert doc["files"] == {str(f): digest(f) for f in run.files(stage)}
    rows = run.parts(stage)
    assert run.old.fingerprint(rows) == doc["payload"]
    choice = doc.get("choice")
    assert [tuple(row["key"]) for row in rows] == a.schedule(stage, choice)
    if stage == "confirm":
        assert digest(run.OUTPUT["calibrate"]) == doc["choice_sha"]
        assert choice == json.loads(run.OUTPUT["calibrate"].read_bytes())["winner"]
    else:
        assert doc["choice_sha"] is None and len(doc["ranking"]) == 153


def test_energy_roundoff_on_a_stalled_reverse_launch():
    # Third interval, position 12 at 78.5 and -4 Angstrom. Tiny late
    # movement makes the 1e-8 eV floor control the normalized value.
    first = -0.3642881082353185
    end = -0.36428810832577807
    m = dict(
        delta_driver_ev=-1.6056321295414372e-18,
        delta_follower_ev=-1.3244563617247574e-18,
        net_work_ev=-9.045133167600368e-11,
        load_work_ev=0.0,
        positive_work_ev=4.182479897723861e-09,
        delta_energy_ev=-9.045958426767697e-11,
        energy_error_ev=8.25259167329095e-15,
        energy_error_fraction=8.252591673290949e-7,
        delivery_fraction=0.0,
        status="completed",
        failures=["ratio", "throughput", "settled"],
        admissible=False,
    )
    window = dict(end=[0.0] * 6 + [end], result=m)
    archived = run.encode(window)
    view = a.accounting(window, first)["result"]
    assert view["energy_error_fraction"] == pytest.approx(8.255521761777378e-7, rel=0, abs=1e-20)
    assert view == dict(m, energy_error_fraction=view["energy_error_fraction"])
    assert archived == run.encode(window)
    for key in ("delta_energy_ev", "energy_error_ev", "energy_error_fraction", "delivery_fraction"):
        with pytest.raises(ValueError, match="Changed reported"):
            a.accounting(
                dict(window, result=dict(m, **{key: float(np.nextafter(m[key], 1.0))})), first
            )
    with pytest.raises(ValueError, match="Changed reported"):
        a.accounting(dict(window, result=dict(m, failures=m["failures"] + ["energy"])), first)
    work = m["delta_energy_ev"] + 4.9999999e-11
    error = work - m["delta_energy_ev"]
    borderline = dict(
        m, net_work_ev=work, energy_error_ev=error, energy_error_fraction=error / 1e-8
    )
    assert borderline["energy_error_fraction"] < 0.005
    with pytest.raises(ValueError, match="energy verdict"):
        a.accounting(dict(window, result=borderline), first)
    for failures in ([], ["settled"]):
        intact = dict(window, result=dict(m, admissible=not failures, failures=failures))
        assert a.accounting(intact, first) is intact


def test_energy_reader_preserves_the_prior_trajectories():
    path = Path("reports/shaft-spacing.json.gz")
    payload = run.store.read(path, run.old.ARC_LIMIT)
    original = run.old.fingerprint(payload)
    n = 0
    for case in payload["records"]:
        for row in case["rows"].values():
            n += 1
            view = a.boundary_view(row)
            if row is None:
                assert view is None
                continue
            for before, after in zip(row["intervals"], view["intervals"], strict=True):
                if before is after:
                    continue
                assert "throughput" in before["result"]["failures"]
                for field in ("energy_error_fraction", "delivery_fraction"):
                    x, y = before["result"][field], after["result"][field]
                    if x is None:
                        assert y is None
                    else:
                        assert y == pytest.approx(x, abs=1e-10, rel=1e-10)
                expected = dict(
                    before["result"],
                    **{
                        k: after["result"][k]
                        for k in ("energy_error_fraction", "delivery_fraction")
                    },
                )
                assert after == dict(before, result=expected)
    assert n == 384 and run.old.fingerprint(payload) == original
