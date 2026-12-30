"""Combine paired motion with same-drawing static grades and compare to the original controls."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from atompile import crossed_scores as api
from atompile.fetch import digest
from nanollm.workshop import motion_trials as trials

if __package__:
    from . import crossed_loads as bend
    from . import crossed_motion as move
else:
    import crossed_loads as bend
    import crossed_motion as move

s = api.grid
plan, service, encode = move.plan, move.service, move.encode
OUT = Path("reports/crossed-gears.json")
SELECTION = Path("reports/motion-proposals.json")
PATTERNS = Path("reports/tooth-patterns.json")
CONTROL = "8743ee007f2768696f2f1f7386367be680f76a664072063df3f435377c75540f"


def fixed(path, pin):
    if not isinstance(pin, str) or len(pin) != 64 or path.is_symlink() or digest(path) != pin:
        raise ValueError(f"Wrong receipt for {path}")
    return json.loads(path.read_bytes())


def starts(path, receipt):
    if path.is_symlink() or digest(path) != receipt["archive"]:
        raise ValueError("Different archived launches")
    return service.store.read(path, service.store.LIMIT)


def controls(rule, base, drawings, direct=None):
    reference = fixed(trials.m.REPORT, CONTROL)
    patterns = fixed(PATTERNS, rule["sources"][str(PATTERNS)])
    selection = fixed(SELECTION, rule["sources"][str(SELECTION)])
    words = s.PROGRAMS
    for kind, source in (
        ("uniform", patterns["drawings"][words["uniform"]]["drawing"]),
        ("indexed", selection["drawings"][words["indexed"]]),
    ):
        if drawings[s.CONTROL + "-" + kind] != dict(
            source, name=s.CONTROL + "-" + kind, word=words[kind]
        ):
            raise ValueError("Different search gear at the old brake")
    first = s.motion.unpack(patterns, base, starts(trials.m.LAUNCHES, reference))[words["uniform"]]
    if direct is None:
        return first
    data = s.launches.matrix(selection["drawings"], base, starts(trials.RECORDS, direct))
    primary = words["indexed"]
    if (
        direct["selection"] != rule["sources"][str(SELECTION)]
        or direct["roles"]["primary"] != primary
        or direct["reference"] != CONTROL
        or direct["reference_pattern"] != words["uniform"]
        or direct["results"][primary]["performance"]
        != {d: s.motion.describe(s.motion.service(data[primary], d)) for d in s.SERVICES}
    ):
        raise ValueError("Different old motion comparison")
    return dict(uniform=first, indexed=data[primary])


def assemble(pins):
    if move.PIN != bend.PLAN:
        raise ValueError("Conflicting crossed plans")
    spec = fixed(plan.RULE, plan.PIN)
    panel = fixed(plan.PLAN, move.PIN)
    old = fixed(service.RULE, service.PIN)
    base = plan.f.settings()
    settings = s.settings(spec, base, old)
    checks = s.parents.static(
        old, fixed(service.static.OUT, spec["sources"][str(service.static.OUT)])
    )
    paths = (trials.SUMMARY, service.OUT, move.OUT, bend.OUT)
    if set(pins) != {str(p) for p in paths}:
        raise ValueError("Need four independent receipts")
    direct, parent, drives, loads = [fixed(path, pins[str(path)]) for path in paths]
    low = controls(spec, base, panel["drawings"], direct)
    if (
        parent["rules"] != service.PIN
        or parent["static"] != checks
        or drives["plan"] != move.PIN
        or loads["plan"] != move.PIN
        or drives["rules"] != plan.PIN
        or loads["rules"] != plan.PIN
        or drives["drawings"] != panel["drawings"]
        or loads["raw"] != digest(bend.RAW)
        or any(r["nominal_pN_nm"] != s.MIDDLE for r in (parent, drives, loads))
    ):
        raise ValueError("Conflicting measurements")
    previous = s.launches.matrix(parent["drawings"], settings, starts(service.RAW, parent))
    grid = s.launches.matrix(panel["drawings"], settings, starts(move.RAW, drives))
    for summary, report in (
        (s.parents.summary(previous, checks), parent),
        (s.summary(grid), drives),
    ):
        if any(encode(v) != encode(report[k]) for k, v in summary.items()):
            raise ValueError("Failed to reproduce launch scores")
    rows = bend.op.archive(bend.RAW, None, False)
    if encode(bend.evaluate(panel, rows)) != encode(loads):
        raise ValueError("Failed to reproduce signed loads")
    return (
        grid,
        loads["results"],
        {k: previous[k] for k in s.NEW},
        {k: checks[k] for k in s.NEW},
        low,
    )


def report(pins):
    data = assemble(pins)
    return dict(
        version="crossed-gears-1",
        plan=move.PIN,
        rules=plan.PIN,
        original=CONTROL,
        sources=pins,
        writer=digest(Path(__file__)),
        scoring=digest(Path(api.__file__)),
        **api.grade(*data),
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("record", "verify", "check"))
    cli.add_argument("--direct")
    cli.add_argument("--parents")
    cli.add_argument("--launches")
    cli.add_argument("--static")
    cli.add_argument("--reserve-gb", type=float, default=12)
    args = cli.parse_args()
    pins = {
        str(p): v
        for p, v in (
            (trials.SUMMARY, args.direct),
            (service.OUT, args.parents),
            (move.OUT, args.launches),
            (bend.OUT, args.static),
        )
    }
    record = args.phase == "record"
    if OUT.is_symlink() or record and OUT.exists():
        cli.error("Use a fresh output")
    if args.phase == "check":
        if any(x is not None for x in pins.values()):
            cli.error("Check takes its sources from the published summary")
        pins = plan.read(OUT)["sources"]
    if record:
        plan.f.budget(OUT.parent, args.reserve_gb, 4_000_000)
    result = report(pins)
    bend.op.write_once(OUT, encode(result), not record)
    print(digest(OUT), result["primary"], result["transfers"])


if __name__ == "__main__":
    main()
