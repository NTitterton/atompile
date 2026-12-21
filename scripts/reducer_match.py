"""Collect complete cycles for a game of fixed layouts and load-conditioned torque gains."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from itertools import product
from pathlib import Path

import drive_support as drive
import support_report as audit

from atompile.fetch import atomic_json, digest
from nanollm.gears.tournament import fingerprint

PLAN = Path(__file__).resolve().parents[1] / "configs/reducer-game.json"
RUNS = Path("runs/reducer-game")
PHASES = ("development", "validation", "test", "duration")
ARMS = ("fixed", "scheduled")


def read(path):
    return json.loads(path.read_bytes())


def policies(cfg, arm):
    """Coordinates, track stagger, support and three gain slots ordered by command."""
    grid = cfg["grid"]
    if arm not in ARMS:
        raise ValueError("Unknown policy class")
    rows = product(
        grid["span_angstrom"], grid["axial_angstrom"], grid["stagger_teeth"], grid["supports"]
    )
    for d, h, s, (k, z) in rows:
        for gains in product(grid["gains"], repeat=1 if arm == "fixed" else 3):
            yield (d, h, s, k, z, *(gains * 3 if arm == "fixed" else gains))


def setup():
    cfg = read(PLAN)
    opt = drive.configuration()
    base = drive.fw.CASES["B"]
    if (
        cfg["base"] != "B"
        or cfg["program"] != base.program
        or cfg["support_limit_nn"] != 8
        or cfg["wheel"] != "S32"
        or cfg["snapshot"] != opt["snapshot"]
        or tuple(cfg["training"]["arms"]) != ARMS
        or cfg["commands"] != [base.load, round(base.load * 1.2), -base.load]
        or cfg["benchmark"]
        != [base.span, base.axial, base.stagger, *opt["original"][:2], *([base.gain] * 3)]
        or [len(set(policies(cfg, k))) for k in ARMS] != [96, 1536]
    ):
        raise ValueError("Changed program or design space")
    return cfg


def frames(cfg, phase):
    if phase == "development":
        return dict(enumerate(drive.familiar(drive.configuration())))
    key = "test" if phase == "duration" else phase
    plan = cfg[key]
    fresh = dict(seed=plan["seed"], evaluation=plan)
    selected = {
        0: drive.Trial(cfg["base"], drive.fw.CASES["B"], cfg["wheel"]),
        **dict(enumerate(drive.fresh(fresh), start=1)),
    }
    if phase == "duration":
        return {i: selected[i] for i in cfg["duration"]["indices"]}
    return selected


def action(cfg, policy, t):
    """Gain selection sees only the intended operating load, never the measurement."""
    (load,) = replace(t, dt=0.005).request().loads
    return (*policy[:5], policy[5 + cfg["commands"].index(load)])


def job(active, i, t, steps, pitches):
    d, h, s, k, z, g = active
    design = replace(t.design, span=d, axial=float(h), stagger=s, gain=g)
    return (k, z, g), i, replace(t, design=design, dt=steps, pitches=pitches)


def schedule(cfg, phase, selected):
    domain = frames(cfg, phase)
    for dt in cfg[phase]["dt_ps"]:
        for i, t in domain.items():
            active = {action(cfg, policy, t) for policy in selected}
            for choice in sorted(active):
                yield job(choice, i, t, dt, cfg[phase]["pitches"])


def choices(cfg, phase, root):
    if phase == "development":
        return list(policies(cfg, "fixed")), None
    ranked = phase == "validation"
    name = "shortlist" if ranked else "selection"
    path = root / (name + ".json")
    saved = read(path)
    prev = "development" if ranked else "validation"
    n = 3 if ranked else 1
    if (
        saved["input"] != digest(root / (prev + ".json"))
        or saved["protocol"] != digest(PLAN)
        or saved["phase"] != name
        or tuple(saved["choices"]) != ARMS
    ):
        raise ValueError("Wrong input or history for the held-out run")
    selected = set()
    for arm in ARMS:
        group = {tuple(p) for p in saved["choices"][arm]}
        if len(group) != n or not group.issubset(policies(cfg, arm)):
            raise ValueError("Unrecognized layouts or gains")
        selected.update(group)
    if not ranked:
        if saved["shortlist"] != digest(root / "shortlist.json"):
            raise ValueError("Selection is not linked to the locked shortlist")
        selected.add(tuple(cfg["benchmark"]))
    return sorted(selected), digest(path)


def signed(task):
    return fingerprint(drive.schedule_record(task))


def verified(cfg, phase, folder):
    path = folder / (phase + ".json")
    data = read(path)
    meta = data["plan"]
    lock = meta["selection"]
    selected, expected = choices(cfg, phase, folder)
    jobs = list(schedule(cfg, phase, selected))
    if (
        lock != expected
        or meta["protocol"] != digest(PLAN)
        or meta["phase"] != phase
        or meta["script"] != digest(Path(__file__))
        or meta["order"] != fingerprint([signed(t) for t in jobs])
        or data["id"] != fingerprint(meta)
        or meta["policies"] != [list(s) for s in selected]
        or data["sha256"] != fingerprint(data["rows"])
    ):
        raise ValueError("Changed test plan or outcome")
    audit.source_checks(cfg, meta, phase)
    for task, row in zip(jobs, data["rows"], strict=True):
        audit.row_check(task, row)
    return data


def bank(cfg, folder, phase, ctx, prior):
    """An identical nominal control may already have been measured on this build."""
    if phase == "development":
        source = prior / "calibration.json"
        if digest(source) != cfg["calibration"]:
            raise ValueError("Use the pinned calibration")
        data = read(source)
        if data["sources"] != ctx["sources"] or data["simulator"] != ctx["simulator"]:
            raise ValueError("Control and new measurements must use the same simulator")
        jobs = drive.schedules(drive.configuration(), "calibration")
        for t, r in zip(jobs, data["rows"], strict=True):
            audit.row_check(t, r)
        return data
    if phase == "test":
        data = verified(cfg, "validation", folder)
        if (
            data["plan"]["sources"] != ctx["sources"]
            or data["plan"]["simulator"] != ctx["simulator"]
        ):
            raise ValueError("Unexpected change of validation build")
        return data
    return dict(rows=[])


def index(data):
    keys = {fingerprint({k: r[k] for k in ("trial", "setting", "index")}): r for r in data["rows"]}
    if len(keys) != len(data["rows"]):
        raise ValueError("Repeated physical setup")
    return keys


def simulate(a):
    cfg = setup()
    phase, folder = a.phase, a.out
    selected, lock = choices(cfg, phase, folder)
    jobs = list(schedule(cfg, phase, selected))
    ctx = drive.context(cfg)
    cache = index(bank(cfg, folder, phase, ctx, a.prior))
    ordered = [signed(t) for t in jobs]
    matching = [k for k in ordered if k in cache]
    if len(ordered) != len(set(ordered)) or (
        phase == "development" and (len(jobs) != 864 or len(matching) != 54)
    ):
        raise ValueError("Changed measurement schedule or reuse")
    plan = dict(
        phase=phase,
        **ctx,
        script=digest(Path(__file__)),
        protocol=digest(PLAN),
        selection=lock,
        policies=[list(p) for p in selected],
        order=fingerprint(ordered),
        reused=matching,
    )
    stamp = fingerprint(plan)
    print(phase, stamp, len(jobs), "settings", len(matching), "reused", flush=True)
    if a.plan:
        return
    root = folder / "records" / stamp
    drive.store(root / "plan.json", plan)
    simulator = drive.fw.Bench(a.snapshot, cfg["snapshot"])

    def measure(t):
        key = signed(t)
        if key in cache:
            r = cache[key]
        else:
            path = root / (key + ".json")
            if not path.exists():
                if a.verify:
                    raise FileNotFoundError(path)
                r = drive.measure(simulator, t)
                atomic_json(path, dict(id=stamp, record=r, sha256=fingerprint(r)))
            stored = read(path)
            r = stored["record"]
            if stored["id"] != stamp or stored["sha256"] != fingerprint(r):
                raise ValueError("Wrong or incomplete cached simulation")
        audit.row_check(t, r)
        return r

    rows = []
    status = Counter()
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        for i, r in enumerate(pool.map(measure, jobs), 1):
            rows.append(r)
            m = r["run"]
            status.update([m["status"]])
            status["passed"] += int(m["admissible"])
            if i % 20 == 0 or i == len(jobs):
                print(phase, i, "of", len(jobs), dict(status), flush=True)
    path = folder / (phase + ".json")
    drive.store(path, dict(id=stamp, plan=plan, sha256=fingerprint(rows), rows=rows))
    if phase != "duration":
        verified(cfg, phase, folder)
    print(phase, digest(path), sum(r["run"]["steps"] for r in rows), "steps")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=PHASES)
    p.add_argument("--snapshot", type=Path, default=Path("artifacts/snapshots/v1/atompile"))
    p.add_argument("--prior", type=Path, default=drive.RUNS)
    p.add_argument("--out", type=Path, default=RUNS)
    p.add_argument("--workers", type=int, choices=range(1, 7), default=2)
    p.add_argument("--plan", action="store_true")
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    if any(a.out.resolve().is_relative_to(t.resolve()) for t in (a.snapshot, a.prior)):
        p.error("Use a separate game directory")
    simulate(a)
