"""Use the earlier travel-limit diagnostic on the unresolved Reinforce drawings."""

from __future__ import annotations

import argparse
import hashlib
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

from atompile.fetch import digest

if __package__:
    from . import angle_guard as ag
    from . import reinforce_response as first
else:
    import angle_guard as ag
    import reinforce_response as first

SPEC = Path("configs/reinforce-guard.json")
PIN = "79bf89a80c66246ee40d004b5a4b713a565f8310fbfff76952ce6c8f775a81d9"
ORIGINAL = Path("reports/reinforce-results.json")
OUT = Path("reports/reinforce-guard.json")
ROOT = Path("runs/reinforce-guard")
# Both integrations used this earlier script. Its final offline check
# compared mass order with alphabetically sorted JSON object keys.
ARCHIVED = "6ffc9d8b12dbe3c64fb732f98a0c1bae957c7197a6941b71ad8a55d17f7f2227"
MEASURED_WITH = "f2701baac2bc44a99b0f53821e482b91099ee2e3eac21971fedf9393aca8c90d"
rig, old, n = first.rig, first.old, first.n


def selected(results):
    winner = results["lightest"]
    table = results["drawings"]
    if table[winner]["status"] != "passed":
        raise ValueError("Need one passing control")
    return sorted(
        [k for k, x in table.items() if k == winner or x["status"] == "unresolved"],
        key=lambda k: (table[k]["pair_mDa"], k),
    )


def inputs():
    spec = first.read(SPEC, PIN)
    rules, plan, head = first.inputs(spec["choices"])
    data = first.read(n.LOADS, spec["loads"])
    proof = first.read(n.AUDIT, spec["audit"])
    prior = first.read(ORIGINAL, spec["original"])
    args = SimpleNamespace(**spec)
    if (
        rig.model is not ag.c.model
        or spec["limit_mdeg"] != ag.LIMIT_MDEG
        or data != first.combine(rules, head, data["trials"])
        or proof != first.metadata(args, data, proof["comparison"]["drawings"])
        or prior != first.run(SimpleNamespace(phase="grade", **spec))
        or prior["lightest"] != spec["mass_control"]
        or len(selected(prior)) != 11
    ):
        raise ValueError("Changed starting result or solver")
    return rules, plan, data, prior


def comparison(cfg, trial, previous, prior):
    before = previous["readings"]
    rows = trial["readings"]
    if trial["failure"] is not None and trial["failure"] not in old.FAILURES:
        raise ValueError("Unrecognized numerical stop")
    under_old = old.results.assess(cfg, trial)
    new = ag.review(cfg, rows) if trial["failure"] is None else under_old
    return dict(
        original=prior["status"],
        judgment=new,
        old_limit_on_new_rows=under_old["status"],
        base_shift_mdeg=rows[0]["angle_mdeg"] - before[0]["angle_mdeg"]
        if rows and before
        else None,
        same_states=[
            x["state_sha256"] == y["state_sha256"] for x, y in zip(before, rows, strict=False)
        ],
    )


def ordered(frames, selection):
    if set(frames) != set(selection) or len(selection) != len(frames):
        raise ValueError("Changed guard inventory")
    return {key: frames[key] for key in selection}


def run(args):
    cfg, plan, original, previous = inputs()
    selected_ids = selected(previous)
    if args.check:
        stored = first.r.read(OUT)
    else:
        if digest(args.library) != original["solver"]["library"]:
            raise ValueError("Changed LAMMPS")
        rig.accessible(args.root, args.verify, args.state_reserve_gb)
        rig.f.budget(args.root, args.state_reserve_gb, len(selected_ids) * 5_000_000)
    draws = {i: original["drawings"][i] for i in selected_ids}
    trials, diagnostics = {}, {}
    for uid, meta in draws.items():
        if args.check:
            trial = stored["trials"][uid]
        else:
            with ag.guard():
                trial = old.worker((args, cfg, meta["key"], plan["finalists"][uid]["body"]))
        trials[uid] = trial
        diagnostics[uid] = comparison(
            cfg, trial, original["trials"][uid], previous["drawings"][uid]
        )
    data = dict(drawings=draws, trials=trials, solver=original["solver"], search=original["search"])
    # Audit the new frames in the original atom order after restoring the numerical guard.
    task = SimpleNamespace(
        choices=original["choices"], loads=hashlib.sha256(first.r.c.encode(data)).hexdigest()
    )
    if args.check:
        # JSON preserves endpoint order in arrays. Object keys are sorted
        # by carbon digest on disk. Restore the precommitted mass order.
        frames = ordered(stored["audit"]["comparison"]["drawings"], selected_ids)
        audit = first.metadata(task, data, frames)
    else:
        task.root = args.root
        task.library = args.library
        audit = first.audit(task, plan, data)
    return dict(
        version="reinforce-guard-1",
        spec=PIN,
        runner=MEASURED_WITH
        if OUT.is_file() and digest(OUT) == ARCHIVED
        else digest(Path(__file__)),
        solver=digest(Path(ag.__file__)),
        guard_mdeg=ag.LIMIT_MDEG,
        trials=trials,
        audit=audit,
        comparisons=diagnostics,
        statuses=dict(Counter(x["judgment"]["status"] for x in diagnostics.values())),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--library", type=Path, default=rig.stationary.SHARED)
    p.add_argument("--reserve-gb", type=float, default=1)
    p.add_argument("--state-reserve-gb", type=float, default=1)
    p.add_argument("--root", type=Path, default=ROOT)
    group = p.add_mutually_exclusive_group(required=True)
    for mode in ("record", "verify", "check"):
        group.add_argument("--" + mode, action="store_true")
    args = p.parse_args()
    if OUT.exists() == args.record or OUT.is_symlink():
        p.error("Use a fresh report to record or an existing one to check")
    rig.f.budget(OUT.parent, args.reserve_gb, 5_000_000)
    report = run(args)
    if args.record:
        rig.save(OUT, first.r.c.encode(report))
    if OUT.read_bytes() != first.r.c.encode(report):
        raise ValueError("Changed guard results")
    print("verified", digest(OUT))


if __name__ == "__main__":
    main()
