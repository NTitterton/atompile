"""Recompute every available restarted sector probe in original atom order.

Reconstruct the change in origin between the unfinished and final zero.
An unfinished graph state is useful evidence even when it fails the force
limit. Only the subsequent projected states enter stiffness comparisons.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from atompile.fetch import digest

if __package__:
    from . import check_flex as audit
    from . import sector_restarts as lab
else:
    import check_flex as audit
    import sector_restarts as lab

p = lab.p
direct = lab.lab
close = p.free_states.gear_states.close


def layout(record, uid, q, arm):
    if (
        uid != q["id"] + "." + arm
        or arm not in lab.ARMS
        or record["arm"] != arm
        or record["id"] != q["id"]
        or record["pair_mDa"] != q["pair_mDa"]
        or record["carbon_sha256"] != q["shapes"][arm]
        or record["count"] != sum(q["counts"][:2])
    ):
        raise ValueError("Different restart drawing")
    paths = lab.keys(q["arcs"])
    k = len(record["rows"])
    if (
        k > len(paths)
        or set(record["rows"]) != {key for key, _, _ in paths[:k]}
        or (k < len(paths) and record["failure"] not in direct.FAILURES)
        or (k == len(paths) and record["failure"] is not None)
        or (k >= 2) != (record["finish"] is not None)
    ):
        raise ValueError("Unexpected restart path")
    for key, _, load in paths[:k]:
        row = record["rows"][key]
        if row["nominal_pN_nm"] != load or (
            not load and (row["shift"] != 0 or row["max_departure_A"] != 0)
        ):
            raise ValueError("Incorrect load or origin")
    return paths[:k]


def origin(record):
    """Restore the projected zero's original reference just for a cross-check."""
    report = record["finish"]
    row = record["rows"]["zero"]
    close(report["drop_eV"], record["rows"]["graph"]["energy_eV"] - row["energy_eV"], 1e-11)
    return dict(row, shift=report["shift"], max_departure_A=report["maximum_A"])


def inspect(sim, library, folder, rotor, record, steps):
    if (
        folder.is_symlink()
        or not folder.is_dir()
        or {f.name for f in folder.iterdir()} != {key + ".bin" for key, _, _ in steps}
    ):
        raise ValueError("Different set of saved positions")
    z, x = rotor.atoms.numbers, rotor.atoms.xyz
    if len(z) != record["count"]:
        raise ValueError("Inconsistent atom count")
    data = {}
    graph = base = None
    for key, sector, load in steps:
        item = record["rows"][key]
        raw = p.positions(folder, key + ".bin", item, len(z))
        if key == "graph":
            graph = raw[:, :3]
        if key == "zero":
            p.free_states.compare(z, x, sector, origin(record), raw, graph)
            base = raw[:, :3]
        start = graph if key == "graph" else base
        stats = p.free_states.compare(z, x, sector, item, raw, start)
        stats.update(p.inspect(sim, library, rotor, item, raw))
        if load:
            stats["potential_drop_eV"] = stats["work_eV"] - (
                item["energy_eV"] - record["rows"]["zero"]["energy_eV"]
            )
        data[key] = stats
    return data


def audit_inputs():
    return {
        u.__name__.rsplit(".", 1)[-1]: digest(Path(u.__file__)) for u in (p, audit, p.free_states)
    } | {"checker": digest(Path(__file__))}


def run(args):
    if digest(args.library) != p.original.LIBRARY:
        raise ValueError("Different force build")
    _, fixed, header = lab.conditions()
    jobs = lab.tasks(fixed)
    verified = audit.repeated(args.root, header, [j[0] for j in jobs])
    sim = p.rig.Simulator.local()
    findings = {}
    for uid, menu, q, arm in jobs:
        raw = audit.regular(args.root / (uid + ".json"))
        item = json.loads(raw)
        steps = layout(item, uid, q, arm)
        if hashlib.sha256(raw).hexdigest() != verified[uid] or raw != audit.encode(item):
            raise ValueError("Different repeated result")
        rotor = direct.panel.rotor(menu, arm)
        checks = inspect(sim, args.library, args.root / uid, rotor, item, steps)
        findings[uid] = dict(record=item, checks=checks)
        print("recomputed", len(findings), "of", len(jobs), flush=True)
    return dict(
        version="sector-restart-audit-1",
        inputs=header,
        measurements=direct.label(verified),
        source=audit_inputs(),
        states=findings,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=lab.FOLDER)
    parser.add_argument("--audit", type=Path, default=lab.AUDIT)
    op = parser.add_mutually_exclusive_group(required=True)
    op.add_argument("--record", action="store_true")
    op.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    audit.output(args.audit, args.record, run(args))


if __name__ == "__main__":
    main()
