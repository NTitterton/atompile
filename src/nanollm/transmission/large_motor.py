"""Matched 14.4 ns load test on the same S16-S32 installations as the speed trial."""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from atompile import coupled as accounting
from atompile.fetch import digest
from nanollm.gears import large, tournament
from nanollm.gears import long_drive as original

from . import coupled, radial

PLAN = Path("configs/large-motor.json")
LOCK = "5825078a61e4f5c1133b045df7f585c1a626909492eea34e1c7f8b14d8b6f217"
PARENT = Path("reports/long-drive.json")
ROOT = Path("runs/large-motor")
read = large.read


@dataclass(frozen=True)
class OperatingPoint:
    """The original large rotor has a much longer pitch period than the S8 library."""

    loads: tuple[float]
    dt_ps: float
    scale: float
    pitch_ps: float = 150.0
    support_nn: float = 8.0
    start: int = 0
    span_delta: float = 0.0
    axial_delta: float = 0.0

    def __post_init__(self):
        if (
            len(self.loads) != 1
            or self.loads[0] not in (-1080, -720, 720, 1080)
            or self.dt_ps not in (0.01, 0.02)
            or not 0.99 <= self.scale <= 1.01
            or self.pitch_ps != 150
            or self.support_nn != 8
            or self.start != 0
            or self.span_delta
            or self.axial_delta
        ):
            raise ValueError("Use the original slow operating conditions")


def specification():
    plan = read(PLAN)
    if (
        digest(PLAN) != LOCK
        or digest(PARENT) != plan["parent_report_sha256"]
        or digest(original.PLAN) != plan["parent_plan_sha256"]
    ):
        raise ValueError("Changed long-drive selection")
    parent = read(original.ROOT / "recipe.json")
    settings = original.recipe()
    if (
        digest(original.ROOT / "recipe.json") != read(PARENT)["recipe"]
        or any(
            settings[k] != parent[k]
            for k in ("plan", "programs", "setups", "parent", "reference", "sources")
        )
        or len(parent["setups"]) != 64
        or set(parent["programs"]) != set(plan["arms"])
        or plan["pitches"] != parent["plan"]["cycles"] * parent["plan"]["pitches_per_cycle"]
    ):
        raise ValueError("Different installations, rotors or duration")
    src = [
        Path(p)
        for p in (
            __file__,
            coupled.__file__,
            radial.__file__,
            accounting.__file__,
            Path(coupled.__file__).with_name("coupled.c"),
            coupled.LIBRARY,
        )
    ]
    return dict(
        plan=plan,
        parent=read(PARENT)["recipe"],
        machine=settings,
        sources={str(p.relative_to(Path(__file__).parents[2])): digest(p) for p in src},
    )


def request(settings, key):
    mode, i, arm = key
    case = settings["machine"]["setups"][i]
    if mode not in original.MODES or case["setup"] != i or mode != "warm" and not case["repeated"]:
        raise ValueError("Unknown drive")
    return OperatingPoint((case["load"],), 0.01 if mode == "half" else 0.02, case["scale"])


def simulate(settings, key, *, record=False):
    plan = settings["plan"]
    mesh, mount, _ = original.setup(settings["machine"], key)
    point = request(settings, key)
    data, trace = coupled.run(
        mesh,
        mount,
        point,
        stiffness=plan["stiffness_n_m"],
        zeta=plan["damping_ratio"],
        cold=key[0] == "cold",
        pitches=plan["pitches"],
        gain=plan["motor_gain"],
        record=True,
    )
    rows = []
    indices = []
    if trace is not None:
        width = round(point.pitch_ps / point.dt_ps / 10)
        # Preserve all six extrema needed to locate the clearance, support and tracking gates.
        fx, fy, fz = trace[:, 7:10].T
        x, v = trace[:, 14:16].T
        support = x * data["spring_ev_a2"] + v * data["damping_ev_ps_a2"]
        transverse = fy**2 + fz**2
        peaks = [
            np.argmax(fx**2 + transverse),
            np.argmax(support**2 + transverse),
            trace[:, 12].argmin(),
            np.abs(trace[:, 13]).argmax(),
            x.argmin(),
            x.argmax(),
            np.abs(trace[:, 3]).argmax(),
        ]
        steps = data["steps"]
        indices = sorted({0, steps, steps // 2, *map(int, peaks), *range(0, steps + 1, width)})
        rows = trace[indices].tolist()
    entry = dict(data=data, indices=indices, trace=rows)
    return (entry, trace) if record else entry


def verify(settings, key, result):
    data = result["data"]
    point = request(settings, key)
    plan = settings["plan"]
    n = round(plan["pitches"] * point.pitch_ps / point.dt_ps)
    if (
        data["pitches"] != plan["pitches"]
        or not math.isclose(data["dt_ps"], point.dt_ps)
        or data["requested_steps"] != n
        or data["torque_pn_nm"] != point.loads[0] * 0.5
        or data["cold"] != (key[0] == "cold")
        or data["ratio"] != 0.5
        or data["request"]["pitch_ps"] != point.pitch_ps
        or data["request"]["loads"] != list(point.loads)
        or data["stiffness_n_m"] != plan["stiffness_n_m"]
        or data["damping_ratio"] != plan["damping_ratio"]
        or not 0 <= data["steps"] <= n
    ):
        raise ValueError("Bad operating point")
    table = {k: data.get(k) for k in (*accounting.CONFIG, *accounting.RESULTS, "reason")}
    row = dict(
        data,
        **table,
        applied_torque_pn_nm=data["torque_pn_nm"],
        clamped=False,
        condition="rest" if data["cold"] else "warm",
        pitch_ps=point.pitch_ps,
        load_pn_nm=point.loads[0],
        support_nn=point.support_nn,
    )
    accounting.verify(row, teeth=(16, 32))
    ids = result["indices"]
    if data["status"] == "unseated":
        if ids or result["trace"]:
            raise ValueError("Unexpected motion on failed engagement")
        return
    trace = np.array(result["trace"])
    if (
        trace.shape != (len(ids), len(coupled.COLUMNS))
        or not np.isfinite(trace).all()
        or ids != sorted(set(ids))
        or ids[0] != 0
        or ids[-1] != data["steps"]
        or not np.allclose(trace[:, 0], np.array(ids) * data["dt_ps"], atol=1e-9, rtol=0.0)
        or np.any(np.diff(trace[:, 5]) < 0)
        or np.any(np.diff(trace[:, -1]) < 0)
        or trace[-1, 5] != data["load_work_ev"]
        or trace[-1, -1] != data["mount_heat_ev"]
    ):
        raise ValueError("Nonphysical record or altered trajectory")


def collect(root=ROOT, *, workers=1, verify_only=False, limit=None):
    if not 1 <= workers <= 12 or limit is not None and not 1 <= limit <= 384:
        raise ValueError("Use up to 12 concurrent trials and a positive task limit")
    settings = specification()
    filename = root / "recipe.json"
    if verify_only and not filename.exists():
        raise FileNotFoundError(filename)
    tournament.save(filename, settings)
    stamp = digest(filename)
    schedule = list(original.tasks(settings["machine"]))
    if len(set(schedule)) != 384:
        raise ValueError("Expected all 384 drives")
    for name in settings["plan"]["arms"]:
        original.setup(settings["machine"], ("warm", 0, name))

    def one(key):
        mode, i, name = key
        path = root / "trials" / f"{mode}-{i:02}-{name}.json"
        if not verify_only and not path.exists():
            record = simulate(settings, key)
            verify(settings, key, record)
            tournament.save(
                path,
                dict(
                    recipe=stamp,
                    key=list(key),
                    result=record,
                    sha256=tournament.fingerprint(record),
                ),
            )
        raw = read(path)
        if (
            raw["recipe"] != stamp
            or raw["key"] != list(key)
            or raw["sha256"] != tournament.fingerprint(raw["result"])
        ):
            raise ValueError("Inconsistent run archive")
        result = raw["result"]
        verify(settings, key, result)
        return result

    count = passed = steps = 0
    jobs = schedule[:limit]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for value in pool.map(one, jobs):
            count += 1
            data = value["data"]
            steps += data["steps"]
            passed += data["admissible"]
            if count in (1, len(jobs)) or not count % 8:
                print(
                    count, "of", len(jobs), "trials", steps, "steps", passed, "passes", flush=True
                )
    if limit is None and len(list((root / "trials").glob("*.json"))) != 384:
        raise ValueError("Unexpected file count")
