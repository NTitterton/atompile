"""A thermally displaced rotor, round trips through Parquet, and altered examples."""

import dataclasses
import hashlib
from types import SimpleNamespace

import numpy as np
import pyarrow.parquet as pq
import pytest

from atompile import rim_signals as api
from nanollm.workshop import signal_rows as g

a, w, r = api.rim_traces, g.w, api.warm_rim


@pytest.fixture(scope="module")
def measurements():
    # Five sites including two rim species, a hub and two independent interior atoms.
    x = np.array([[1.0, 0, 2], [21, 0, 1], [30, 1, 2], [42, 0, 2], [0, 41, 0]])
    z = np.array([6, 6, 6, 1, 6])
    b = w.m.Fixture(z, x, x)
    gear = SimpleNamespace(fixture=b, zero=np.c_[x, x * 0.0], meta=dict(potential_eV=0.0))
    rotor = dict(
        atomic_numbers=z, positions_angstrom=x, bond_index=[[0, 1], [1, 2], [2, 3], [2, 4]]
    )
    engine = SimpleNamespace(compute=lambda y: (float(np.sum((y - x) ** 2)), -2 * (y - x)))
    cfg = w.p.settings()
    cfg.update(heating_fs=6, hold_fs=6, read_after_fs=3, sample_fs=1)
    jobs = w.p.jobs(cfg)
    plan = dict(
        cases=jobs,
        fixtures=[dict(name=k["name"], dof=len(b.mass), potential_eV=0.0) for k in cfg["fixtures"]],
        columns=list(r.COLUMNS),
        sample_interval_fs=1,
    )
    cases = []
    points = []
    for job in jobs:
        q, v, bath = w.startup(cfg, job, b)
        arms = {}
        for name, tau in w.phases(cfg, job).items():
            row, raw = w.phase(
                gear, engine, job, cfg, q, v, name, tau, bath if name == "heat" else None
            )
            assert row["stop"] is None
            arms[name] = row
            packed = np.frombuffer(raw, dtype="<f8").reshape(-1, 9)
            point = dict(
                case=job["id"],
                branch=name,
                state_sha256=row["endpoint"],
                drawing=api.identity(rotor),
                positions_angstrom=packed[:, :3].tolist(),
                velocities_A_ps=packed[:, 3:6].tolist(),
                forces_eV_A=packed[:, 6:].tolist(),
            )
            points.append((row, point, raw))
            if name == "heat":
                q, v, _ = w.endpoint(row, b, raw)
        cases.append(dict(job=job, arms=arms))
    return cfg, plan, cases, points, gear.zero, rotor


def roundtrip(tmp_path, name, table):
    path = tmp_path / name
    pq.write_table(table, path, compression="zstd", row_group_size=11)
    return pq.read_table(path, use_threads=False).to_pylist()


def test_thermal_tables(tmp_path, measurements):
    cfg, plan, cases, points, y, rot = measurements
    arms, values = g.series(cfg, cases)
    records = a.collect(
        cfg, plan, roundtrip(tmp_path, "branches", arms), roundtrip(tmp_path, "samples", values)
    )
    assert records == cases
    assert len(arms) == len(points) == 126 and len(values) == 126 * 7
    assert r.report(cfg, plan, records) == r.report(cfg, plan, cases)
    endpoints = roundtrip(tmp_path, "endpoints", g.table((b for _, b, _ in points), g.ENDPOINTS))
    for (arm, _, raw), point in zip(points, endpoints, strict=True):
        assert a.momentary(point, arm, rot, y).tobytes() == raw


@pytest.mark.parametrize(
    "issue", ["index", "time", "role", "dose", "extra", "missing", "status", "angle", "stamp"]
)
def test_alter_measurement(issue, measurements):
    cfg, plan, cases = measurements[:3]
    entries, items = (v.to_pylist() for v in g.series(cfg, cases[:1]))
    if issue == "time":
        items[-1]["time_fs"] += 1
    if issue == "role":
        items[-2]["branch"] = "positive"
    if issue == "dose":
        entries[-1]["load_pN_nm"] = 1000
    if issue == "extra":
        entries.append(entries[0])
    if issue == "missing":
        items.pop()
    if issue == "status":
        entries[0]["failed_step"] = 5
    if issue == "index":
        items[1]["index"] = 2
    if issue == "angle":
        items[-1]["angle_rad"] += 0.1
    if issue == "stamp":
        items[3]["reading"] = True
    with pytest.raises(ValueError):
        a.collect(cfg, dict(plan, cases=plan["cases"][:1]), entries, items)


@pytest.mark.parametrize(
    "issue", ["digest", "coordinate", "v", "end", "velocity", "kinetic", "load", "force"]
)
def test_changed_endpoint(issue, measurements):
    _, _, _, points, y, rot = measurements
    old, q, _ = points[2]
    row = {k: np.copy(q[k]) for k in ("positions_angstrom", "velocities_A_ps", "forces_eV_A")}
    a0 = dict(old, samples=[old["samples"][-1].copy()])
    p = dict(q, **row)
    if issue == "digest":
        p["state_sha256"] = "0" * 64
    if issue == "end":
        a0["end"] = "0" * 64
    if issue == "kinetic":
        a0["samples"][0][3] += 1.0
    if issue == "load":
        p["branch"] = "zero"
    if issue in ("coordinate", "v", "velocity", "force"):
        # Replace the digest as well. The mechanical checks must still notice the edit.
        if issue == "coordinate":
            p["positions_angstrom"][0, 0] += 1.0
        if issue == "v":
            p["velocities_A_ps"][0, 1] += 1.0
        if issue == "velocity":
            p["velocities_A_ps"][3, 1] += 1.0
        if issue == "force":
            p["forces_eV_A"][4, 0] += 1.0
        raw = np.column_stack(list(row.values())).astype("<f8").tobytes()
        p["state_sha256"] = a0["endpoint"] = hashlib.sha256(raw).hexdigest()
    with pytest.raises(ValueError):
        a.momentary(p, a0, rot, y)


def test_interruption(measurements):
    cfg, plan, cases = measurements[:3]
    single = cases[0]
    heat = single["arms"]["heat"]
    hot = dict(
        heat,
        end=None,
        endpoint=None,
        stop=dict(step=5, reason="energy"),
        samples=heat["samples"][:2],
    )
    truncated = [dict(single, arms={"heat": hot})] + cases[1:]
    arms, points = g.series(cfg, truncated)
    data = a.collect(cfg, plan, arms.to_pylist(), points.to_pylist())
    assert data == truncated and r.report(cfg, plan, data)["interrupted"] == 1
    assert arms.to_pylist()[0]["completed"] == 4
    assert len(arms) == 123


def test_angles_only():
    cfg = w.p.settings()
    plan = dict(fixtures=cfg["fixtures"])
    cases = []
    for job in w.p.jobs(cfg):

        def signed(scale):
            return dict(
                branch="positive" if scale > 0 else "negative",
                stop=None,
                samples=[[2 + scale * j * 1e-6, 10000] for j in range(151)],
            )

        arms = {"positive": signed(1), "negative": signed(-1)}
        cases.append(dict(job=job, arms=arms))
    data = (cfg, plan, cases)

    def predict(record):
        assert [x.name for x in dataclasses.fields(record)] == ["times_fs", "angles_mdeg"]
        assert record.times_fs[0] == record.angles_mdeg[0] == 0
        assert record.times_fs[-1] == 1500 and len(record.times_fs) == 151
        return a.direction(record)

    result = a.assess(data, predict)
    for row in result.values():
        assert row == dict(directions=16, preparations=8, correct=16, both=8)
    assert {v["correct"] for v in a.assess(data, lambda rec: 1).values()} == {8}
    assert {v["correct"] for v in a.assess(data, lambda rec: 0).values()} == {0}
    with pytest.raises(ValueError):
        a.assess(data, lambda rec: True)
    cases[0]["arms"]["positive"]["stop"] = {"step": 4}
    cases[3]["arms"] = {}
    grade = a.assess(data)["stock"]
    assert grade == dict(directions=16, preparations=8, correct=13, both=6)
    with pytest.raises(ValueError):
        a.assess((cfg, plan, cases[1:]))


def test_needed_geometry(measurements):
    old = measurements[-1]
    assert api.identity(old) == api.identity(
        dict(old, positions_angstrom=old["positions_angstrom"].tolist())
    )
    with pytest.raises(ValueError):
        api.identity(dict(old, bond_index=[[0, 4], [4, 0]]))
    with pytest.raises(ValueError):
        api.identity(dict(old, bond_index=[[0, 9]]))
    with pytest.raises(ValueError):
        api.compare({"xyz": [1.0, 2.0]}, {"xyz": [1.0, 2.1]})
