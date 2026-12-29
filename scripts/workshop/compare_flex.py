"""Compare two independently recorded free-rim runs including early solver stops.

A failed calculation has no binary file for the failing step. Repeat it into
a separate, initially empty directory so the first run cannot prevent it.
"""

import argparse
import hashlib
import json
from pathlib import Path

from atompile.fetch import digest

if __package__:
    from . import check_flex as audit
else:
    import check_flex as audit

lab = audit.lab
REPORT = Path("reports/sector-flex-repeat.json")


def identical(a, b):
    left = audit.regular(a)
    if left != audit.regular(b) or a.samefile(b):
        raise ValueError("Expected separate, byte-identical measurements")
    return left


def compare(first, second, header, planned):
    if (
        first.is_symlink()
        or second.is_symlink()
        or not first.is_dir()
        or not second.is_dir()
        or first.samefile(second)
    ):
        raise ValueError("Expected independent directories")
    expected = {"INPUTS.json", "PASS.json", *planned, *(k + ".json" for k in planned)}
    marker = first / "REPEATED.json"
    if (
        {p.name for p in first.iterdir()} - {"REPEATED.json"} != expected
        or {p.name for p in second.iterdir()} != expected
        or marker.is_symlink()
    ):
        raise ValueError("Unexpected file inventory")
    raw = identical(first / "INPUTS.json", second / "INPUTS.json")
    if raw != audit.encode(header):
        raise ValueError("Different experiment")
    data = identical(first / "PASS.json", second / "PASS.json")
    checks = json.loads(data)
    if set(checks) != set(planned) or audit.encode(checks) != data:
        raise ValueError("Incomplete run")
    prefixes = {}
    kept = []
    for uid, arcs in planned.items():
        item = identical(first / (uid + ".json"), second / (uid + ".json"))
        rec = json.loads(item)
        if audit.encode(rec) != item or hashlib.sha256(item).hexdigest() != checks[uid]:
            raise ValueError("Changed drawing report")
        serial = ["zero.bin", *(f"{j}.{load}.bin" for j in arcs for load in lab.score.LOADS[1:])]
        if rec["failure"] is not None:
            for root in (first, second):
                if (root / uid).is_symlink() or not (root / uid).is_dir():
                    raise ValueError("Unexpected partial folder")
                prefixes[uid] = audit.partial(rec, root / uid, arcs)
            serial = serial[: prefixes[uid]["partial"]]
        for root in (first, second):
            folder = root / uid
            if (
                folder.is_symlink()
                or not folder.is_dir()
                or {p.name for p in folder.iterdir()} != set(serial)
            ):
                raise ValueError("Unexpected state files")
        for name in serial:
            state = identical(first / uid / name, second / uid / name)
            kept.append((uid, name, len(state), hashlib.sha256(state).hexdigest()))
    label = lab.label(checks)
    if marker.exists() and audit.regular(marker) != audit.encode(label):
        raise ValueError("Changed previous repeat")
    return dict(
        version="sector-flex-repeat-1",
        inputs=header,
        measurements=label,
        comparison=digest(Path(__file__)),
        partial=prefixes,
        states=len(kept),
        state_bytes=sum(row[2] for row in kept),
        states_sha256=hashlib.sha256(audit.encode(kept)).hexdigest(),
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--first", type=Path, required=True)
    cli.add_argument("--second", type=Path, required=True)
    cli.add_argument("--output", type=Path, default=REPORT)
    cli.add_argument("--specification", required=True)
    cli.add_argument("--choices", required=True)
    cli.add_argument("--springs", required=True)
    op = cli.add_mutually_exclusive_group(required=True)
    op.add_argument("--record", action="store_true")
    op.add_argument("--verify", action="store_true")
    a = cli.parse_args()
    _, fixed, header = lab.conditions(a.specification, a.choices, a.springs)
    planned = {uid: q["arcs"] for uid, _, q, _ in lab.jobs(fixed)}
    if len(planned) != 42:
        raise ValueError("Unexpected job count")
    report = compare(a.first, a.second, header, planned)
    audit.output(a.output, a.record, report)
    if a.record:
        lab.probe.rig.save(a.first / "REPEATED.json", audit.encode(report["measurements"]))
    audit.repeated(a.first, header, list(planned))


if __name__ == "__main__":
    main()
