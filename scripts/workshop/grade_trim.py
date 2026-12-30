"""Pair higher torque and motion on the same exact trimmed drawings."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from atompile import trim_scores as api
from atompile.fetch import digest

if __package__:
    from . import trim_drive as move
else:
    import trim_drive as move

s = api.grid
plan, service, bend, encode = move.plan, move.service, move.bend, move.encode
OUT = Path("reports/trim-service.json")


def fixed(path, pin):
    if not isinstance(pin, str) or len(pin) != 64 or path.is_symlink() or digest(path) != pin:
        raise ValueError(f"Wrong receipt for {path}")
    return json.loads(path.read_bytes())


def starts(path, receipt):
    if path.is_symlink() or digest(path) != receipt["archive"]:
        raise ValueError("Different archived launches")
    return service.store.read(path, service.store.LIMIT)


def assemble(pins):
    rules = fixed(plan.RULE, plan.PIN)
    panel = fixed(plan.PLAN, move.PIN)
    old = fixed(service.RULE, service.PIN)
    settings = s.settings(rules, plan.f.settings(), old)
    paths = (service.OUT, move.OUT, bend.OUT)
    if set(pins) != {str(p) for p in paths}:
        raise ValueError("Need complete static and paired motion reports")
    parent, drives, loads = [fixed(path, pins[str(path)]) for path in paths]
    peers = s.parents.static(
        old, fixed(service.static.OUT, rules["sources"][str(service.static.OUT)])
    )
    rows = bend.op.archive(bend.RAW, None, False)
    if (
        bend.RAW.is_symlink()
        or panel["controls"]["parents"] != peers
        or encode(bend.evaluate(panel, rows)) != encode(loads)
    ):
        raise ValueError("Changed static grades")
    names = loads["decision"]["drive"]
    if (
        parent["rules"] != service.PIN
        or parent["static"] != peers
        or drives["plan"] != move.PIN
        or drives["rules"] != plan.PIN
        or drives["static"] != pins[str(bend.OUT)]
        or drives["drawings"] != {k: panel["drawings"][k] for k in names}
        or any(q["nominal_pN_nm"] != s.MIDDLE for q in (parent, drives, loads))
        or parent["positions"] != drives["positions"]
        or parent["positions"] != panel["positions"]
        or parent["common_teeth"] != panel["common_teeth"]
        or parent["kernels"] != drives["kernels"]
        or parent["kernels"] != panel["driver_kernels"]
    ):
        raise ValueError("Different brake, exterior or drawings")
    for name, row in parent["drawings"].items():
        ref = panel["drawings"][s.PRIMARY]
        if (
            peers[name]["mass_mDa"] != row["mass_mDa"]
            or peers[name]["key"] != row["name"]
            or any(row[k] != ref[k] for k in ("driver", "envelope_A", "diameters_A"))
        ):
            raise ValueError("Changed parent machine")
    original = s.launches.matrix(parent["drawings"], settings, starts(service.RAW, parent))
    fresh = s.launches.matrix(drives["drawings"], settings, starts(move.RAW, drives))
    summary = s.parents.summary(original, peers)
    if any(encode(parent[k]) != encode(v) for k, v in summary.items()) or encode(
        {k: api.services(v) for k, v in fresh.items()}
    ) != encode(drives["results"]):
        raise ValueError("Failed to reproduce motion grades")
    return panel, loads, original, fresh


def report(pins):
    return dict(
        version="trim-service-1",
        plan=move.PIN,
        rules=plan.PIN,
        sources=pins,
        writer=digest(Path(__file__)),
        scoring=digest(Path(api.__file__)),
        shared=digest(Path(api.comparisons.__file__)),
        **api.grade(*assemble(pins)),
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("record", "verify", "check"))
    cli.add_argument("--parents")
    cli.add_argument("--launches")
    cli.add_argument("--static")
    cli.add_argument("--reserve-gb", type=float, default=12)
    args = cli.parse_args()
    pins = {
        str(p): v
        for p, v in (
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
    print(digest(OUT), result["selected"], result["qualifies"])


if __name__ == "__main__":
    main()
