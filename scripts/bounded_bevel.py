"""Measure bounded drive schedules and audit every free-rotor launch."""

from __future__ import annotations

import argparse
import fcntl
import gzip
import hashlib
import json
import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import bevel_measure as records
import numpy as np

from atompile.fetch import atomic_json, digest
from nanollm.bevel import dynamics as d
from nanollm.bevel import motor, shafts, study
from nanollm.gears.tournament import fingerprint

PLAN = Path("configs/bevel-motor.json")
PIN = "5bf7773f8b514b37680e7c4cc307ae1a3599169d901ce069de100cd47d993075"
STAGES = ("examples", "test", "repeat", "cold", "duration")
RUNS = Path("runs/bounded-bevel")
OUT = Path("reports/bounded-bevel-runs.json.gz")


def settings():
    cfg = records.read(PLAN)
    base = study.settings()
    if (
        digest(PLAN) != PIN
        or cfg["base"] != study.PIN
        or cfg["checks"] != digest(Path("reports/bevel-motor-check.json"))
        or tuple(cfg["parameters"]) != tuple(asdict(motor.Motor()))
        or study.designs(base)[cfg["gear"]] != tuple(base["reference"])
    ):
        raise ValueError("Different bounded drive schedule")
    return cfg, base


@dataclass(frozen=True)
class Trial:
    stage: str
    case: int
    controller: str
    design: d.Design
    trial: d.Run
    setting: motor.Motor


def agenda(cfg, base):
    spec = cfg["test"]
    generated = study.conditions(dict(base, testing=spec), "testing")
    earlier = [v for k in ("training", "validation", "testing") for v in study.conditions(base, k)]
    if len(set(tuple(x) for x in generated + earlier)) != len(generated) + len(earlier):
        raise ValueError("Repeated installation across studies")
    for stage in STAGES:
        plan = cfg[stage]
        cases = (
            [base["training"]["conditions"][0]]
            if stage == "examples"
            else generated[: plan["cases"]]
        )
        options = plan.get("settings", cfg["controllers"])
        for i, values in enumerate(cases):
            gear = study.candidate(base, base["reference"], values)
            for name in plan.get("controllers", options):
                for sign in (1, -1):
                    q = d.Run(
                        values[5],
                        sign * values[6],
                        stage == "cold",
                        plan["dt_ps"],
                        plan["pitches"],
                        values[4],
                    )
                    m = motor.Motor(*options[name])
                    if not math.isclose(
                        m.stride(q) * q.end / q.steps, m.interval_ps, abs_tol=1e-12
                    ):
                        raise ValueError("Inexact control cadence")
                    yield Trial(stage, i, name, gear, q, m)


def prefix(t, steps):
    """Retain the last state and exclude the command after the common interval."""
    n = min(len(t), steps + 1)
    a = np.ascontiguousarray(t[:n], dtype="<f8").copy()
    a[-1, 25] = 0
    return dict(steps=n - 1, sha256=hashlib.sha256(a.tobytes()).hexdigest())


def measure(cfg, base, item, table):
    sim = motor.solve(item.design, item.trial, table, item.setting)
    row = motor.grade(motor.summarize(sim), base["gates"], tolerance=cfg["tolerance"])
    t = sim.trace
    n = round(8 * item.trial.pitch_ps / row["dt_ps"])
    moment = prefix(t, n)
    return dict(
        stage=item.stage, case=item.case, controller=item.controller, first_turn=moment, **row
    )


def check(cfg, base, item, row):
    r = row
    q, m = item.trial, item.setting
    span = q.end / q.steps
    n = r["steps"]
    token = r["first_turn"]
    energy = r["final_pe_ev"] - r["initial_pe_ev"] + r["final_ke_ev"] - r["initial_ke_ev"]
    balance = r["net_ev"] - r["load_ev"] - r["change_ev"]
    denom = r["motor_positive_ev"] + max(0, -r["change_ev"])
    total = max(r["motor_positive_ev"], r["load_ev"], abs(r["change_ev"]), 1e-8)
    fields = (r["trial"], r["design"], r["motor"])
    s = d.assembly()
    initial = (
        0.5 * (m.inertia * s.drive.inertia + s.output.inertia) * q.omega**2 if not q.cold else 0.0
    )
    if (
        (r["stage"], r["case"], r["controller"]) != (item.stage, item.case, item.controller)
        or fields != (asdict(q), asdict(item.design), asdict(m))
        or r["stride"] != m.stride(q)
        or not 0 <= n <= q.steps
        or abs(n * span - r["elapsed_ps"]) > 1e-8
        or r["dt_ps"] != span
        or token["steps"] != min(n, round(8 * q.pitch_ps / span))
        or len(token["sha256"]) != 64
        or len(bytes.fromhex(token["sha256"])) != 32
        or r["status"] not in ("completed", "collision", "slipped")
        or (r["status"] == "collision") != (r["r_over_sigma"] < 0.62)
        or (r["status"] == "slipped" and r["phase_teeth"] <= 0.45)
        or (r["status"] == "completed" and r["phase_teeth"] > 0.45)
        or (
            abs(r["input_fraction"] * q.pitches * d.PITCH) > 1e-12
            and not math.isclose(
                r["output_fraction"] / r["input_fraction"], r["ratio"], rel_tol=1e-10, abs_tol=1e-12
            )
        )
        or (r["status"] == "completed" and n != q.steps)
        or (n == q.steps) != (r["late_input"] is not None and r["late_output"] is not None)
        or not 0 <= r["fraction_zero"] <= 1
        or not 0 <= r["fraction_at_limit"] <= 1
        or min(
            r["motor_positive_ev"],
            r["load_ev"],
            r["final_ke_ev"],
            r["peak_input_pn_nm"],
            *r["peak_nn"].values(),
        )
        < 0
        or abs(r["initial_ke_ev"] - initial) > 1e-10
        or r["peak_input_pn_nm"] > abs(q.load) * m.limit + 1e-8
        or (
            n > 0
            and m.gain == 0
            and not math.isclose(
                r["peak_input_pn_nm"], min(m.bias, m.limit) * abs(q.load), abs_tol=1e-9
            )
        )
        or (
            m.gain == 0
            and not math.isclose(
                r["net_ev"],
                r["input_fraction"]
                * q.pitches
                * d.PITCH
                * abs(q.load)
                / d.TORQUE
                * min(m.bias, m.limit),
                abs_tol=1e-9,
            )
        )
        or r["net_ev"] > r["motor_positive_ev"] + 1e-8
        or abs(energy - r["change_ev"]) > 1e-8
        or abs(balance - r["residual_ev"]) > 1e-8
        or abs(abs(balance) / total - r["relative_error"]) > 1e-9
        or abs((r["load_ev"] / denom if denom else 0.0) - r["delivery"]) > 1e-10
        or r != motor.grade(r, base["gates"], tolerance=cfg["tolerance"])
    ):
        raise ValueError("Different launch, command, work or grade")
    return fingerprint(row)


def continuation(rows):
    short = {
        (r["controller"], r["case"], r["trial"]["load"]): r for r in rows if r["stage"] == "test"
    }
    n = steps = 0
    for r in rows:
        if r["stage"] != "duration":
            continue
        earlier = short[r["controller"], r["case"], r["trial"]["load"]]
        if (
            earlier["first_turn"] != r["first_turn"]
            or earlier["motor"] != r["motor"]
            or earlier["design"] != r["design"]
            or dict(earlier["trial"], pitches=24) != r["trial"]
        ):
            raise ValueError("Inconsistent continuation through the first turn")
        n += 1
        steps += r["first_turn"]["steps"]
    return dict(rows=n, steps=steps)


def plan(items):
    files = [motor.SOURCE, Path(motor.__file__), Path(__file__)]
    return dict(
        protocol=PIN,
        count=len(items),
        agenda=fingerprint([asdict(r) for r in items]),
        sources={**records.sources(), **{p.name: digest(p) for p in files}},
    )


def run(root, stage, workers, verify):
    cfg, base = settings()
    items = list(agenda(cfg, base))
    meta = dict(**plan(items), build=records.build())
    key = fingerprint(meta)
    path = root / key
    print(path, len(items), flush=True)
    if not verify:
        path.mkdir(parents=True, exist_ok=True)
        with (path / ".init").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not (path / "meta.json").exists():
                atomic_json(path / "meta.json", meta)
    if records.read(path / "meta.json") != meta:
        raise ValueError("Changed motor solver or plan")
    support = shafts.load()

    def one(job):
        i, item = job
        dest = path / f"{i:04d}.json"
        if not verify and not dest.exists():
            with dest.with_suffix(".lock").open("a") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    return None
                if not dest.exists():
                    r = measure(cfg, base, item, support)
                    atomic_json(dest, dict(row=r, context=key, sha256=check(cfg, base, item, r)))
        data = records.read(dest)
        r = data["row"]
        if data["context"] != key or data["sha256"] != check(cfg, base, item, r):
            raise ValueError("Changed launch")
        return r

    use = [pair for pair in enumerate(items) if stage is None or pair[1].stage == stage]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = []
        for r in pool.map(one, use):
            if r is None:
                continue
            rows.append(r)
            if len(rows) % 8 == 0:
                print(len(rows), "of", len(use), "checked here", flush=True)
    print(len(rows), "checked in this process")
    if verify:
        result = dict(
            plan=meta, results=fingerprint(rows), rows=rows, continuation=continuation(rows)
        )
        if not OUT.exists():
            records.put(OUT, result)
        if read() != result:
            raise ValueError("Different launch record")


def read():
    cfg, base = settings()
    batch = json.loads(gzip.decompress(OUT.read_bytes()))
    items = list(agenda(cfg, base))
    if (
        batch["plan"] != dict(plan(items), build=batch["plan"]["build"])
        or fingerprint(batch["rows"]) != batch["results"]
    ):
        raise ValueError("Unexpected schedule or measurements")
    for item, r in zip(items, batch["rows"], strict=True):
        check(cfg, base, item, r)
    if continuation(batch["rows"]) != batch["continuation"]:
        raise ValueError("Different verification record")
    return batch


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=RUNS)
    p.add_argument("--stage", choices=STAGES)
    p.add_argument("--workers", type=int, default=1, choices=range(1, 9))
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--measure", action="store_true")
    mode.add_argument("--verify", action="store_true")
    mode.add_argument("--read", action="store_true")
    a = p.parse_args()
    if a.stage and not a.measure:
        p.error("Verify and read all stages together")
    if a.read:
        print(OUT, read()["results"], digest(OUT))
    else:
        run(a.root, a.stage, a.workers, a.verify)
