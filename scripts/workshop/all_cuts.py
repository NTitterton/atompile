"""Replay the nominees and measure the remaining balanced Move 42 interiors."""

from __future__ import annotations

import argparse
from pathlib import Path

from atompile import all_cuts as policy
from atompile.fetch import digest

if __package__:
    from . import cut_load_test as experiment
else:
    import cut_load_test as experiment

study, rule = experiment.study, experiment.c
op, rig, encode = experiment.op, experiment.rig, experiment.encode
CFG = Path("configs/all-cuts.json")
RANKS = Path("reports/all-cuts-ranks.json")
OUT = Path("reports/all-cuts.json")
RAW = Path("reports/all-cuts.json.gz")


def settings():
    if CFG.is_symlink() or digest(CFG) != policy.PIN:
        raise ValueError("Use the registered sweep")
    spec = study.read(CFG)
    if (
        any(Path(k).is_symlink() or digest(Path(k)) != v for k, v in spec["sources"].items())
        or spec["groups"] != [[g, n, rule.GROUPS[g][-1]] for g, n in policy.COUNTS.items()]
        or spec["total"] != sum(policy.COUNTS.values())
        or spec["nominated"] != 11
        or spec["new_wheels"] != 196
        or spec["budgets"] != list(policy.BUDGETS)
        or spec["parent"] != rule.START
        or spec["service_pN_nm"] != rule.TORQUE
        or [g for g, s in rule.GROUPS.items() if s[-1] < spec["limit_mDa"]] != ["four"]
    ):
        raise ValueError("Changed input or design budgets")
    return spec


def orderings():
    spec = settings()
    vote = spec["sources"][str(study.VOTES)]
    panel, picks = experiment.vote.locked(vote)
    rankings = policy.prepare(panel, picks)
    return (
        panel,
        picks,
        dict(
            version="all-cuts-ranks-1",
            protocol=policy.PIN,
            plan=picks["plan"],
            picks=vote,
            policy=digest(Path(policy.__file__)),
            **rankings,
        ),
    )


def known(spec, jobs, data):
    """Recover the original test from signed states, with original wheel IDs and grades."""
    if experiment.OUT.is_symlink() or digest(experiment.OUT) != spec:
        raise ValueError("Different Four Cuts measurement")
    previous = study.read(experiment.OUT)
    if experiment.RAW.is_symlink() or digest(experiment.RAW) != previous["raw"]:
        raise ValueError("Different history")
    archive = op.archive(experiment.RAW, None, False)
    if (
        previous["jobs"] != jobs
        or previous["drawings"] != data["drawings"]
        or previous["states"] != previous["repeated"]
        or set(archive) != set(jobs)
        or previous["nominal_pN_nm"] != rule.TORQUE
        or previous["library"] != experiment.p.original.LIBRARY
        or previous["runner"] != digest(Path(experiment.__file__))
    ):
        raise ValueError("Different earlier wheels or force test")
    results, states = evaluate(archive, data, previous["picks"])
    if (
        encode(previous["results"]) != encode(results)
        or states != previous["states"]
        or previous["decision"] != experiment.score.grade(jobs, previous["drawings"], results)
    ):
        raise ValueError("The old outcomes could not be reproduced")
    return archive


def evaluate(rows, info, stamp):
    if set(info["profiles"]) != set(rows):
        raise ValueError("Missing or extra force records")
    results = {}
    states = 0
    for k, row in rows.items():
        if row["name"] != k or row["plan"] != stamp or row["level"] != experiment.old.LEVEL:
            raise ValueError("Reassigned force history")
        profile = info["profiles"][k]
        if profile["fallback"]:
            raise ValueError("Unresolved spring solve")
        measured = experiment.a.evaluate(row, rule.TORQUE, profile, info["fields"], info["limits"])
        results[k] = dict(**measured, mass_mDa=profile["mass_mDa"], fallback=False)
        states += sum(x["record"] is not None for x in experiment.static.states(row).values())
    return results, states


def fresh_jobs(ranks):
    jobs = {
        k: dict(group=t["group"], paths=t["paths"], players=[])
        for k, t in ranks["jobs"].items()
        if not t["nominated"]
    }
    if len(jobs) != 196:
        raise ValueError("Incomplete new panel")
    return dict(sorted(jobs.items()))


def control(args, gears, known_rows, old, stamp):
    name = next(
        k for k, v in old["jobs"].items() if v["group"] == "four" and "league" in v["players"]
    )
    args.plan = stamp
    sample = experiment.integrate(
        args, name, gears[name], old["profiles"][name], old["fields"], old["limits"]
    )
    if encode(sample) != encode(known_rows[name]):
        raise ValueError("Mismatch on the original self-play nominee")
    print("Matched", name, len(experiment.static.states(sample)), "states", flush=True)


def source(args, ranks):
    return dict(
        version="all-cuts-1",
        protocol=policy.PIN,
        ranks=args.plan,
        original=args.original,
        nominations=ranks["picks"],
        catalog=ranks["plan"],
        library=experiment.p.original.LIBRARY,
        runner=digest(Path(__file__)),
        analysis={
            m.__name__: digest(Path(m.__file__))
            for m in (
                experiment,
                experiment.static,
                experiment.a,
                experiment.score,
                experiment.p,
                op,
                rig,
                study,
                policy,
                policy.methods,
                experiment.vote,
            )
        },
    )


def record(args, ranks, info, old, legacy):
    create = args.mode == "record"
    if any(k.is_symlink() or (create and k.exists()) for k in (OUT, RAW)):
        raise ValueError("Use fresh report paths")
    if create:
        rig.f.budget(OUT.parent, args.output_reserve_gb, 2 * op.LIMIT)
    raw = None if args.mode == "check" else experiment.collect(args, info["jobs"])
    rows = op.archive(RAW, raw, create)
    extra, states = evaluate(rows, info, args.plan)
    historical, count = evaluate(legacy, old, ranks["picks"])
    if set(historical) & set(extra):
        raise ValueError("Repeated measurement")
    grades = {**historical, **extra}
    decision = policy.grade(ranks, grades)
    result = dict(
        **args.source,
        raw=digest(RAW),
        states=states,
        repeated=states,
        prior_states=count,
        reused=sorted(historical),
        new=sorted(extra),
        results=grades,
        decision=decision,
    )
    op.write_once(OUT, encode(result), not create)
    print(digest(OUT), states, count, decision["primary"], decision["minimum_mDa"], flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "mode",
        choices=(
            "rank",
            "validate",
            "inputs",
            "control",
            *experiment.PHASES,
            "record",
            "verify",
            "check",
        ),
    )
    p.add_argument("--ranks")
    p.add_argument("--original")
    p.add_argument("--root", type=Path, default=Path("runs/all-cuts"))
    p.add_argument("--workers", type=int, choices=range(1, 9), default=1)
    p.add_argument("--library", type=Path, default=rig.stationary.SHARED)
    p.add_argument("--reserve-gb", type=float, default=12)
    p.add_argument("--output-reserve-gb", type=float, default=10)
    args = p.parse_args()
    panel, picks, ranks = orderings()
    if RANKS.is_symlink():
        raise ValueError("Unexpected ranking path")
    if args.mode in ("rank", "validate"):
        op.write_once(RANKS, encode(ranks), args.mode == "validate")
        print(digest(RANKS), len(ranks["jobs"]), len(fresh_jobs(ranks)), flush=True)
        return
    if not args.ranks or digest(RANKS) != args.ranks or RANKS.read_bytes() != encode(ranks):
        raise ValueError("Use the sealed rankings")
    todo = fresh_jobs(ranks)
    if args.mode == "inputs":
        data, gears = experiment.geometry(panel, dict(jobs=todo))
        print(
            len(gears), len(data["profiles"]), set(len(v.atoms) for v in gears.values()), flush=True
        )
        return
    if not args.original:
        p.error("Specify --original")
    args.level = experiment.old.LEVEL
    args.plan = args.ranks
    args.source = source(args, ranks)
    if args.mode in (*experiment.PHASES, "control"):
        if digest(args.library) != experiment.p.original.LIBRARY:
            raise ValueError("Changed LAMMPS library")
        rig.accessible(args.root, False, args.reserve_gb)
    old, originals = experiment.geometry(panel, picks)
    legacy = known(args.original, picks["jobs"], old)
    if study.read(experiment.OUT)["picks"] != ranks["picks"]:
        raise ValueError("Changed earlier nominations")
    if args.mode == "control":
        control(args, originals, legacy, old, ranks["picks"])
        return
    print("Recovered", len(legacy), "historical wheels", flush=True)
    info, gears = experiment.geometry(panel, dict(jobs=todo))
    if len({v["follower"] for v in (*old["drawings"].values(), *info["drawings"].values())}) != 207:
        raise ValueError("Duplicate atomic geometry")
    print("Rebuilt", len(gears), "other drawings", flush=True)
    if args.mode in experiment.PHASES:
        experiment.sweep(args, info, gears)
    else:
        record(args, ranks, info, old, legacy)


if __name__ == "__main__":
    main()
