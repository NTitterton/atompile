"""Join the independent prepared contact forces to a verified set of displacement vectors."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

from atompile.fetch import digest

if __package__:
    from . import contact_preparation as study
    from . import gallery_deflection as poses
else:
    import contact_preparation as study
    import gallery_deflection as poses

PREFIX = b"window.nanoPrepared = "
OUTPUT = Path("site/prepared.js")


def join(trials, records):
    """Map each force to exactly one drawing, peak and position in display order."""
    rows = []
    for i, (q, r) in enumerate(zip(trials, records, strict=True)):
        identity = study.grade.label(q)
        if q["id"] != i or identity != study.grade.label(r):
            raise ValueError("Different contact")
        if (
            (r["B_nN"] is None) != bool(r["flags"])
            or r["B_nN"] is not None
            and not (math.isfinite(r["B_nN"]) and r["B_nN"] >= 0)
            or r["flags"] not in ([], ["gap"], ["reactive", "gap"])
        ):
            raise ValueError("Unexpected prepared result")
        rows.append(dict(**identity, reasons=r["flags"], support=r["B_nN"]))
    if len(rows) != 256 or sum(v["support"] is not None for v in rows) != 238:
        raise ValueError("Incomplete preparation")
    return rows


def build(args):
    if digest(poses.OUTPUT) != args.shifts or digest(study.FROZEN) != args.frozen:
        raise ValueError("Unrecognized displacement or preparation data")
    db, env, header = study.base(args)
    if db.sha256 != header["manifest"]:
        raise ValueError("Changed measurement source")
    records = study.read_first(env, header)
    trials = poses.movies.existing(poses.OUTPUT, poses.PREFIX)["trials"]
    for row, q in zip(env["rows"], trials, strict=True):
        if any(row[k] != q[k] for k in ("time_ps", "rigid_nN", "driver_rad", "follower_rad")):
            raise ValueError("Different launch")
    body = study.encode(dict(shifts=args.shifts, frozen=args.frozen, rows=join(trials, records)))
    if b"<" in body or len(body) > 64000:
        raise ValueError("Unexpected data")
    study.op.write_once(OUTPUT, PREFIX + body.rstrip(b"\n") + b";\n", args.mode == "verify")
    print(digest(OUTPUT), len(records), "prepared poses")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=["record", "verify"])
    cli.add_argument("--folder", type=Path, required=True)
    cli.add_argument("--shifts", required=True)
    cli.add_argument("--frozen", required=True)
    cli.set_defaults(phase="frozen")
    args = cli.parse_args()
    if args.mode == "record" and (OUTPUT.exists() or OUTPUT.is_symlink()):
        cli.error("Choose an unused destination")
    build(args)


if __name__ == "__main__":
    main()
