"""Reverse start sensitivity to brake setting and output moment of inertia."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from atompile import five_loads as scoring
from atompile.fetch import digest
from nanollm.gears import duty, dynamics, kinetic, parts, tandem, turn_live
from nanollm.rival import game, steady

from . import body_archive
from . import five_loads as f

CONFIG = Path("configs/brake-margin.json")
OUTPUT = Path("reports/brake-margin.json")
PIN = "35b9614c26876bb729e6ce02a429b691885c57aba314e620152f37bea1b29100"


@lru_cache(maxsize=1)
def rules():
    if digest(CONFIG) != PIN:
        raise ValueError("Changed brake schedule")
    cfg = json.loads(CONFIG.read_bytes())
    prior = f.settings()
    if (
        list(prior["panels"]) != cfg["ordinary"]
        or prior["loads_pN_nm"][cfg["index"]] != cfg["brake_pN_nm"]
        or set(cfg["center_only"]) & set(prior["panels"])
    ):
        raise ValueError("Changed central load or time grid")
    return cfg


def schedule():
    c = rules()
    for name, moment, offset in product(c["drawings"], c["drawings"], c["offsets_per_thousand"]):
        if name != moment and offset:
            continue
        for label in c["ordinary"]:
            yield name, moment, offset, label
        if name == moment and not offset:
            for label in c["center_only"]:
                yield name, moment, offset, label


def sources(launch):
    cfg = rules()
    if digest(body_archive.RESULTS) != cfg["source_result"]:
        raise ValueError("Changed source scores")
    plan, summary, _, rows = body_archive.observations()
    if (
        summary["plan"] != cfg["source_plan"]
        or launch
        and (f.seal(cfg["source_plan"])["kernels"] != summary["kernels"])
    ):
        raise ValueError("Changed original trial or build")
    center = {}
    for line in rows:
        panel, name, i, tooth, drive, start = line["key"]
        if name in cfg["drawings"] and (i, tooth, drive, start) == (
            cfg["index"],
            cfg["tooth"],
            cfg["drive"],
            cfg["start"],
        ):
            center[name, name, 0, panel] = line["result"]
    if len(center) != 6:
        raise ValueError("Incomplete central controls")
    return plan["drawings"], summary["kernels"], center


@dataclass(frozen=True)
class Probe(parts.Rotor):
    """Change only the dynamical inertia. Never report a physical mass for this probe."""

    moment: float

    @property
    def inertia(self):
        return self.moment


def apparatus(key, drawings):
    name, donor, offset, panel = key
    if key not in set(schedule()):
        raise ValueError("Unplanned setting")
    c = rules()
    source = f.fleet()[name]
    mesh, mount = source.assembly()
    old = mesh.follower
    moment = drawings[donor]["moment_Da_A2"]
    if (
        old.inertia != drawings[name]["moment_Da_A2"]
        or f.fleet()[donor].machine.follower.inertia != moment
    ):
        raise ValueError("Different inertia")
    if donor != name:
        mesh = replace(
            mesh, follower=Probe(old.key, old.teeth, old.atoms, old.bonds, old.origin, moment)
        )
    if mesh.follower.inertia != moment or mesh.follower.atoms is not old.atoms:
        raise ValueError("Invalid substitution")
    case = next(
        row
        for drive, start, row in f.cases(c["index"], c["tooth"])
        if (drive, start) == (c["drive"], c["start"])
    )
    if case["start"] or case["span_delta"] or case["axial_delta"] or case.get("as_placed"):
        raise ValueError("Expected unchanged mount")
    case = dict(case, load_pn_nm=-c["brake_pN_nm"] * (1000 + offset) / 1000)
    mode = dict(
        pitches=f.settings()["pitches"], dt={**f.settings()["panels"], **c["center_only"]}[panel]
    )
    return mesh, mount, case, mode


def simulate(mesh, mount, case, mode):
    """Use the speed integrator directly so the minimum frame can be retained."""
    try:
        simulation = tandem.run(
            mesh,
            mount,
            load_pn_nm=case["load_pn_nm"],
            pitch_ps=case["pitch_ps"],
            cold=case["cold"],
            scale=case["scale"],
            **mode,
        )
    except ValueError as exc:
        if str(exc) not in duty.UNSEATED:
            raise
        return dict(
            status="unseated",
            reason=str(exc),
            admissible=False,
            accurate=False,
            utility=-1.0,
            steps=0,
            failed=["unseated"],
            credit=0.0,
        ), None
    m = simulation.metrics
    obs = {
        k: np.asarray(np.nan if v is None else v)
        for k, v in m.items()
        if k not in ("mesh", "status")
    }
    obs.update(
        state=np.asarray(kinetic.STATES.index(m["status"])),
        completion=np.asarray(m["steps"] / f.rows.speed_grid(case, mode)[0]),
    )
    brief = SimpleNamespace(**game.settings()["duty"])
    score, valid, accurate = kinetic.assess(obs, brief.support, brief.goal)
    m.update(admissible=bool(valid), accurate=bool(accurate), utility=float(score))
    failed = turn_live.failures(m, brief)
    trace = simulation.trace
    step = int(np.argmin(trace[:, dynamics.COLUMNS.index("min_r_over_sigma")]))
    reading = dict(step=step, frame=trace[step].tolist())
    return dict(**m, failed=failed, credit=0.0 if failed else m["delivery_fraction"]), reading


def inspect(mesh, mount, result, reading):
    """Reconstruct the two rotors and find the minimum scaled distance by species."""
    if result["status"] == "unseated":
        if reading is not None:
            raise ValueError("No trace before seating")
        return None
    n, frame = reading["step"], reading["frame"]
    if (
        type(n) is not int
        or not 0 <= n <= result["steps"]
        or len(frame) != len(dynamics.COLUMNS)
        or not all(type(x) is float and math.isfinite(x) for x in frame)
        or abs(frame[0] - n * result["dt_ps"]) > 1e-10
        or frame[8] != result["min_r_over_sigma"]
    ):
        raise ValueError("Inconsistent minimum")
    left, right = mesh.place([frame[1], frame[2], mount.span, mount.axial])
    nearest = steady.nearest(left, right, result["sigma_multiplier"])
    if abs(nearest["r_over_sigma"] - frame[8]) > 1e-10:
        raise ValueError("Reconstructed distance differs")
    nearest["delta_from_floor_A"] = (
        nearest["distance_angstrom"] - rules()["clearance_floor"] * nearest["sigma_angstrom"]
    )
    return nearest


def examine(key, drawings, center, saved=None):
    mesh, mount, case, mode = apparatus(key, drawings)
    if saved is None:
        result, reading = simulate(mesh, mount, case, mode)
    else:
        result, reading = saved["result"], saved["minimum"]
    if key in center and f.c.encode(center[key]) != f.c.encode(result):
        raise ValueError("Original start did not reproduce")
    brief = game.settings()["duty"]
    f.rows.verify_speed(result, f.fleet()[key[0]].vector, case, mode, brief)
    failed = turn_live.failures(result, SimpleNamespace(**brief))
    if (
        result["failed"] != failed
        or result["admissible"] == bool(failed)
        or result["credit"] != (0.0 if failed else result["delivery_fraction"])
        or result["status"] != "unseated"
        and result["mesh"] != mesh.key
        or result["status"] == "unseated"
        and result["reason"] not in duty.UNSEATED
    ):
        raise ValueError("Changed speed score")
    nearest = inspect(mesh, mount, result, reading)
    moment = mesh.follower.inertia
    spec = dict(f.settings(), loads_pN_nm=[-case["load_pn_nm"]], panels={key[-1]: mode["dt"]})
    grade = scoring.measure(
        dict(key=[key[-1], key[0], 0, 0, "speed", "cold_reverse"], result=result), spec, moment
    )
    return dict(
        key=list(key),
        physical=key[0] == key[1],
        moment_Da_A2=moment,
        setting_pN_nm=-case["load_pn_nm"],
        minimum=reading,
        closest=nearest,
        result=result,
        margin=result["min_r_over_sigma"] - rules()["clearance_floor"] if nearest else None,
        grade=grade,
    )


def summary(records):
    rows = {tuple(x["key"]): x for x in records}
    if len(rows) != len(records) or set(rows) != set(schedule()):
        raise ValueError("Missing, extra or duplicate measurements")
    c = rules()

    def ok(key):
        return rows[key]["grade"]["ok"]

    def gap(x, y):
        a, b = rows[x]["margin"], rows[y]["margin"]
        return abs(a - b) if a is not None and b is not None else None

    physical = []
    for name, off in product(c["drawings"], c["offsets_per_thousand"]):
        a, b = [(name, name, off, p) for p in c["ordinary"]]
        physical.append(
            dict(
                name=name,
                offset=off,
                setting_pN_nm=rows[a]["setting_pN_nm"],
                both=ok(a) and ok(b),
                agree=ok(a) == ok(b),
                margin_change=gap(a, b),
            )
        )
    swaps = []
    for key in schedule():
        name, donor, off, panel = key
        if name == donor:
            continue
        a, b = (name, name, off, panel), (donor, donor, off, panel)
        swaps.append(
            dict(
                receiver=name,
                donor=donor,
                panel=panel,
                different_controls=ok(a) != ok(b),
                follows_donor=ok(key) == ok(b),
                follows_receiver=ok(key) == ok(a),
                donor_gap=gap(key, b),
                receiver_gap=gap(key, a),
            )
        )
    return dict(
        physical=physical,
        substitutions=swaps,
        count_by_drawing={
            name: sum(row["both"] for row in physical if row["name"] == name)
            for name in c["drawings"]
        },
    )


def report(*, verify=False, check=False):
    raw = json.loads(OUTPUT.read_bytes()) if check else None
    drawings, kernels, center = sources(not check)
    keys = list(schedule())
    records = []
    if check and len(raw["records"]) != len(keys):
        raise ValueError("Different number of launches")
    for i in reversed(range(len(keys))) if verify else range(len(keys)):
        record = examine(keys[i], drawings, center, raw["records"][i] if check else None)
        records.append(record)
        if not check and (len(records) % 5 == 0 or len(records) == len(keys)):
            print("verified" if verify else "measured", len(records), "of", len(keys), flush=True)
    if verify:
        records.reverse()
    return dict(
        version=rules()["version"],
        protocol=PIN,
        source=rules()["source_result"],
        kernels=kernels,
        runner=digest(Path(__file__)),
        columns=list(dynamics.COLUMNS),
        launches=len(records),
        steps=sum(row["result"]["steps"] for row in records),
        summary=summary(records),
        records=records,
    )
