"""Compare all six placements of two long chains under five interaction settings."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import itertools
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

if __package__:
    from . import force_choices as m
else:
    import force_choices as m

c, d, fields, rig = m.c, m.d, m.fields, m.rig
digest, read, grading = m.digest, m.read, fields.grading
SPEC = Path("configs/paired-chains.json")
PIN = "830feb0689f854d1b314ebba610fc8b6e6fa8806c16d7413f34027395440e952"
PLAN = Path("reports/paired-chains-plan.json")
RAW = Path("reports/paired-chains.json.gz")
AUDIT = Path("reports/paired-chains-audit.json")
RESULT = Path("reports/paired-chains.json")
LABELS = tuple("".join(k) for k in itertools.combinations("ABCD", 2))
CASES = tuple(itertools.product(fields.SCHEDULE, LABELS))


def mask(name):
    if name not in LABELS:
        raise ValueError("Need two long chains")
    return "".join(ch if ch in name else "-" for ch in "ABCDE")


def prepare(pin=None):
    if SPEC.is_symlink() or digest(SPEC) != PIN:
        raise ValueError("Different two-chain comparison")
    spec = d.read(SPEC)
    if tuple(spec["choices"]) != LABELS or any(
        Path(k).is_symlink() or digest(Path(k)) != v for k, v in spec["source"].items()
    ):
        raise ValueError("Changed controls")
    params = fields.settings()
    cfg, _ = rig.inputs()
    driver, body = c.stock()
    search = d.read(Path("reports/five-chains.json"))
    cycles = d.read(Path("reports/five-chains-loads.json"))
    results = d.read(Path("reports/five-chains-results.json"))
    if results["lightest"] != [mask("CD")] or results["minimum_mDa"] != spec["mass_mDa"]:
        raise ValueError("Different selection")
    known = {}
    drawings = {}
    for name in LABELS:
        label = mask(name)
        uid = search["masks"][label]
        chosen = search["finalists"][uid]["body"]
        part = body.build(np.asarray(chosen["body_carbons"])).part
        trial = cycles["trials"][uid]
        recorded = grading.describe(cfg, trial)
        if (
            c.stamp(chosen["body_carbons"]) != uid
            or results["drawings"][label]["carbon_sha256"] != uid
            or c.mass(driver.atoms) + c.mass(part.atoms) != spec["mass_mDa"]
            or recorded["grade"] != cycles["judgments"][uid]
            or recorded["grade"]["status"] != ("passed" if name == "CD" else "failed")
            or recorded["states"] != 9
        ):
            raise ValueError("Unmatched two-chain control")
        known[name] = part, trial
        drawings[name] = dict(
            mask=label,
            carbon_sha256=uid,
            follower=d.f.signature(part),
            sites=len(part.atoms),
            mass_mDa=spec["mass_mDa"],
            control=hashlib.sha256(c.encode(trial)).hexdigest(),
            previous=recorded,
        )
    if (
        len({q["follower"] for q in drawings.values()}) != 6
        or len({q["sites"] for q in drawings.values()}) != 1
    ):
        raise ValueError("Not six distinct matched drawings")
    plan = dict(
        version="paired-chains-plan-1",
        rules=PIN,
        runner=digest(Path(__file__)),
        fields=fields.PIN,
        library=m.reference.LIBRARY,
        driver=d.f.signature(driver),
        parameters=params["parameters"],
        force_fields=params["force_fields"],
        drawings=drawings,
        order=[list(k) for k in CASES],
    )
    if pin is not None and (PLAN.is_symlink() or digest(PLAN) != pin or d.read(PLAN) != plan):
        raise ValueError("Changed comparison plan")
    return cfg, plan, known


def order(stats):
    """Rank only resolved peaks. Admissibility is assessed separately."""

    def resolved(field):
        rows = stats[field]
        return {k: r["peak_mdeg"] for k, r in rows.items() if r["grade"]["status"] != "unresolved"}

    by_mode = {
        k: sorted(resolved(k).items(), key=lambda row: (row[1], row[0])) for k in grading.MODES
    }
    a, b = resolved("original"), resolved("morse")
    both = sorted(a.keys() & b.keys())
    flips = []
    ties = []
    for i, j in itertools.combinations(both, 2):
        direction = (a[i] - a[j]) * (b[i] - b[j])
        if direction < 0:
            flips.append([i, j])
        elif direction == 0:
            ties.append([i, j])
    return dict(
        ranked={k: [j for j, _ in rows] for k, rows in by_mode.items()},
        comparable=both,
        pairs=len(both) * (len(both) - 1) // 2,
        reversals=flips,
        ties=ties,
    )


def collect(args, known):
    trials = {field: {} for field in fields.SCHEDULE}
    records = {}
    files = set()
    for field, name in CASES:
        label = field + "." + name
        folder = args.root / label
        part, control = known[name]
        saved = read(folder, "cycle.json")["trial"]
        m.validate(folder, args.plan, saved, field, name, part, control)
        marker = label + ".verified"
        if read(args.root, marker) != dict(plan=args.plan, sha256=digest(folder / "cycle.json")):
            raise ValueError("Missing verified run")
        files.update([label, marker])
        trials[field][name] = saved
        records[label] = m.proof(args, part, field, folder, saved)
        print("audited", len(records), "of", len(CASES), flush=True)
    if files != {p.name for p in args.root.iterdir()}:
        raise ValueError("Unexpected two-chain states")
    return trials, dict(plan=args.plan, summary=fields.summarize(records), records=records)


def verify_trial(part, trial, audit):
    if trial["failure"] is not None and trial["failure"] not in m.reference.solver.FAILURES:
        raise ValueError("Unknown cycle interruption")
    graph = fields.distance_map(part.bonds)
    previous = None
    for point, frame in zip(trial["readings"], audit, strict=True):
        if (
            frame["sites"] != len(part.atoms)
            or point["load_pN_nm"] != frame["applied_pN_nm"]
            or len(frame["close"]) != point["contacts"]["extra_cc"]
        ):
            raise ValueError("Different supports or contacts")
        for key in ("angle_mdeg", "hub_pN_nm", "holding_pN_nm"):
            m.state.close(frame[key], point[key], 1e-7)
        if previous is None:
            if frame["drop_eV"] is not None:
                raise ValueError("No preceding reading")
        else:
            m.state.close(m.check.budget(previous, point), frame["drop_eV"])
        for contact in frame["close"]:
            i, j = contact["pair"]
            if not (
                part.atoms.numbers[i] == part.atoms.numbers[j] == 6
                and contact["hops"] == fields.steps(graph, i, j)
            ):
                raise ValueError("Changed carbon path")
            m.state.close(
                contact["initial_A"], np.linalg.norm(part.atoms.xyz[i] - part.atoms.xyz[j])
            )
        previous = point


def summary(pin, cfg, plan, known, trials, audit):
    if (
        audit["plan"] != pin
        or fields.summarize(audit["records"]) != audit["summary"]
        or set(audit["records"]) != {a + "." + b for a, b in CASES}
    ):
        raise ValueError("Mismatched audit")
    for field, name in CASES:
        trial = trials[field][name]
        part, control = known[name]
        if field == "original" and c.encode(trial) != c.encode(control):
            raise ValueError("Changed AIREBO control")
        verify_trial(part, trial, audit["records"][field + "." + name])
    result = grading.score(cfg, plan, trials)
    if result["states"] != audit["summary"]["points"]:
        raise ValueError("Different point count")
    return dict(
        version="paired-chains-1",
        plan=pin,
        trials=digest(RAW),
        audit=digest(AUDIT),
        primary="CD" in result["leaders"]["both"]["qualifiers"],
        order=order(result["drawings"]),
        **result,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("plan", "measure", "repeat", "pack", "check"))
    p.add_argument("--root", type=Path, default=Path("runs/paired-chains"))
    p.add_argument("--plan")
    p.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    p.add_argument("--library", type=Path, default=rig.stationary.SHARED)
    p.add_argument(
        "--parameters", type=Path, default=Path("lammps-stable_22Jul2025_update3/potentials")
    )
    p.add_argument("--reserve-gb", type=float, default=10)
    p.add_argument("--output-reserve-gb", type=float, default=10)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--record", action="store_true")
    group.add_argument("--verify", action="store_true")
    args = p.parse_args()
    if (args.phase != "plan") != bool(args.plan) or (args.phase in ("plan", "pack")) != (
        args.record or args.verify
    ):
        p.error("Need frozen inputs after planning. Record or verify plan and pack only.")
    cfg, plan, known = prepare(args.plan)
    if args.phase == "plan":
        rig.f.budget(PLAN.parent, args.output_reserve_gb, m.LIMIT)
        m.save(PLAN, plan, args.record)
        return
    if args.phase != "check":
        if args.root.is_symlink() or digest(args.library) != plan["library"]:
            raise ValueError("Unexpected library or state destination")
        for field in fields.SCHEDULE:
            fields.parameters(args.parameters, field)
    if args.phase in ("measure", "repeat"):
        if args.phase == "measure":
            args.root.mkdir(parents=True, exist_ok=True)
        rig.f.budget(args.root, args.reserve_gb, len(CASES) * 6_000_000)
        keys = CASES if args.phase == "measure" else CASES[::-1]
        jobs = [(args, cfg, key, *known[key[1]]) for key in keys]
        with ProcessPoolExecutor(
            max_workers=args.workers, mp_context=get_context("spawn")
        ) as workers:
            for i, done in enumerate(workers.map(m.run_one, jobs), 1):
                print(args.phase, i, len(keys), *done, flush=True)
        return
    if args.phase == "pack":
        rig.f.budget(RAW.parent, args.output_reserve_gb, 3 * m.LIMIT)
        trials, audit = collect(args, known)
        raw = c.encode(trials)
        if RAW.is_symlink() or len(raw) > m.LIMIT or RAW.exists() == args.record:
            raise ValueError("Unexpected cycle archive")
        if args.record:
            rig.save(RAW, gzip.compress(raw, mtime=0))
        if c.encode(m.reference.read(RAW)) != raw:
            raise ValueError("Stored cycles differ")
        m.save(AUDIT, audit, args.record)
    else:
        trials = m.reference.read(RAW)
        audit = read(AUDIT.parent, AUDIT.name)
    result = summary(args.plan, cfg, plan, known, trials, audit)
    m.save(RESULT, result, args.record)


if __name__ == "__main__":
    main()
