"""Check a complete repeated set of local load probes in finished site order.

The check is independent of the model proposals. Per-drawing measurements stay
available even when the response fails to converge or a contact breaks.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from atompile.fetch import digest

if __package__:
    from . import sector_flex as lab
else:
    import sector_flex as lab

probe = lab.probe
encode = lab.panel.data.c.encode


def regular(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError("Expected an ordinary results file")
    return path.read_bytes()


def repeated(root, header, expected):
    if root.is_symlink() or not root.is_dir() or len(set(expected)) != len(expected):
        raise ValueError("Wrong load run")
    if regular(root / "INPUTS.json") != encode(header):
        raise ValueError("Different measurement run")
    values = regular(root / "PASS.json")
    checks = json.loads(values)
    if set(checks) != set(expected) or values != encode(checks):
        raise ValueError("Incomplete first pass")
    if regular(root / "REPEATED.json") != encode(lab.label(checks)):
        raise ValueError("Need matching repeated measurements")
    if {p.name for p in root.iterdir()} != {
        "INPUTS.json",
        "PASS.json",
        "REPEATED.json",
        *expected,
        *(u + ".json" for u in expected),
    }:
        raise ValueError("Unexpected drawing inventory")
    return checks


def partial(item, folder, arcs):
    if item["failure"] not in lab.FAILURES or item["measurement"] is not None:
        raise ValueError("Unknown stop")
    paths = ["zero.bin", *(f"{j}.{t}.bin" for j in arcs for t in lab.score.LOADS[1:])]
    saved = item["partial"]
    actual = {p.name for p in folder.iterdir()}
    if len(saved) >= len(paths) or actual != set(paths[: len(saved)]) or set(saved) != actual:
        raise ValueError("Unexpected partial trajectory")
    for key, sha in saved.items():
        regular(folder / key)
        if digest(folder / key) != sha:
            raise ValueError("Changed partial probe")
    return dict(failure=item["failure"], partial=len(saved))


def inspect(args, fixed, header):
    if digest(args.library) != probe.original.LIBRARY:
        raise ValueError("Wrong force library")
    jobs = list(lab.jobs(fixed))
    keys = [t[0] for t in jobs]
    checks = repeated(args.root, header, keys)
    findings = {}
    for uid, menu, q, arm in jobs:
        folder = args.root / uid
        if not folder.is_dir() or folder.is_symlink():
            raise ValueError("Unexpected state path")
        raw = args.root / (uid + ".json")
        reading = regular(raw)
        entry = json.loads(reading)
        if checks[uid] != digest(raw) or encode(entry) != reading:
            raise ValueError("Different measurements")
        if (
            entry["arm"] != arm
            or entry["id"] != q["id"]
            or entry["carbon_sha256"] != q["shapes"][arm]
            or entry["pair_mDa"] != menu["pair_mDa"]
        ):
            raise ValueError("Different drawing")
        if entry["failure"]:
            audit = partial(entry, folder, q["arcs"])
        else:
            part = lab.panel.rotor(menu, arm)
            audit = probe.audit(args.library, part, q["arcs"], folder, entry["measurement"])
        findings[uid] = dict(record=entry, checks=audit)
        print("audited", len(findings), "of", len(jobs), flush=True)
    return dict(
        version="sector-flex-audit-1",
        inputs=header,
        measurements=lab.label(checks),
        audit=digest(Path(__file__)),
        states=findings,
    )


def options(parser):
    parser.add_argument("--specification", required=True)
    parser.add_argument("--choices", required=True)
    parser.add_argument("--springs", required=True)
    parser.add_argument("--audit", type=Path, default=lab.AUDIT)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--record", action="store_true")
    group.add_argument("--verify", action="store_true")


def output(path, record, result):
    code = (json.dumps(result, indent=2, allow_nan=False) + "\n").encode()
    if record:
        if path.is_symlink() or path.exists():
            raise ValueError("Choose a new file")
        probe.rig.save(path, code)
    elif regular(path) != code:
        raise ValueError("Different report")
    print(path, digest(path))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    options(p)
    p.add_argument("--root", type=Path, default=lab.FOLDER)
    p.add_argument("--library", type=Path, required=True)
    args = p.parse_args()
    _, fixed, header = lab.conditions(args.specification, args.choices, args.springs)
    output(args.audit, args.record, inspect(args, fixed, header))


if __name__ == "__main__":
    main()
