"""Evaluate twelve paired arc tests after both repeated state audits."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from atompile import sector_restarts as compare
from atompile.fetch import digest

if __package__:
    from . import check_restarts as second
    from . import flex_minima, flex_report
else:
    import check_restarts as second
    import flex_minima
    import flex_report

lab = second.lab
original = second.direct
audit = second.audit


def read(path, sha):
    raw = audit.regular(path)
    if hashlib.sha256(raw).hexdigest() != sha:
        raise ValueError("Unexpected report")
    return json.loads(raw)


def responses(entry, uid, q, arm, fixed, cfg):
    """Make only the finished zero and its probes available to the original grader."""
    rec, checks = entry["record"], entry["checks"]
    paths = second.layout(rec, uid, q, arm)
    if set(checks) != {k for k, _, _ in paths}:
        raise ValueError("Incomplete state audit")
    for key in checks:
        if any(not 0 <= checks[key][z] <= 2e-6 for z in ("delta_eV", "delta_eV_A")):
            raise ValueError("Invalid fresh forces")
    if rec["finish"] is not None:
        second.origin(rec)
    if rec["failure"] is not None:
        return {str(j): dict(status="incomplete") for j in q["arcs"]}
    rows = rec["rows"]
    m = dict(count=rec["count"], zero=rows["zero"], arcs={})
    proof = dict(zero=checks["zero"])
    for j in q["arcs"]:
        names = [f"{j}.{t}" for t in original.score.LOADS[1:]]
        m["arcs"][str(j)] = dict(load=fixed["fixture"][str(j)], rows=[rows[k] for k in names])
        proof[str(j)] = [checks[k] for k in names]
    return flex_report.draw(
        dict(failure=None, measurement=m), proof, q["arcs"], fixed["fixture"], cfg["limits"]
    )


def zero_shift(a, b, uid, rotor, old, new):
    x, y = a["measurement"], b["rows"].get("zero")
    if x is None or y is None:
        return None
    before = x["zero"]
    z = rotor.atoms.numbers
    if x["count"] != len(z) or b["count"] != len(z) or a["carbon_sha256"] != b["carbon_sha256"]:
        raise ValueError("Mismatched shapes")
    xyz = []
    for directory, state in ((old, before), (new, y)):
        d = directory / uid
        if d.is_symlink() or directory.is_symlink():
            raise ValueError("Unexpected directory link")
        xyz.append(lab.p.positions(d, "zero.bin", state, len(z))[:, :3])
    return dict(
        energy_change_eV=y["energy_eV"] - before["energy_eV"], sites=flex_minima.distances(z, *xyz)
    )


def grade(args):
    cfg, plan, header = lab.conditions()
    a = read(original.AUDIT, args.direct_audit)
    base = read(original.RESULTS, args.direct)
    b = read(lab.AUDIT, args.restarted)
    if (
        base["inputs"] != header["original"]
        or base["audit"] != args.direct_audit
        or base["grader"] != digest(Path(flex_report.__file__))
        or b["version"] != "sector-restart-audit-1"
        or b["inputs"] != header
        or b["source"] != second.audit_inputs()
    ):
        raise ValueError("Wrong audit or grading procedure")
    direct = flex_report.reconstruction(a, header["original"], plan, cfg)
    if audit.encode(direct) != audit.encode(base["responses"]):
        raise ValueError("Unmatched direct responses")
    restarted = {}
    zeros = {}
    expected = {}
    for uid, menu, q, arm in lab.tasks(plan):
        obj = b["states"][uid]
        new = obj["record"]
        expected[uid] = hashlib.sha256(audit.encode(new)).hexdigest()
        restarted[uid] = responses(obj, uid, q, arm, plan, cfg)
        part = original.panel.rotor(menu, arm)
        zeros[uid] = zero_shift(
            a["states"][uid]["record"], new, uid, part, args.original_root, args.root
        )
    if set(b["states"]) != set(expected) or original.label(expected) != b["measurements"]:
        raise ValueError("Inconsistent restart evidence")
    cases = {}
    for q in plan["items"]:
        key = q["id"]
        ids = [key + "." + arm for arm in lab.ARMS]
        for j in map(str, q["arcs"]):
            registered = base["comparisons"][key]["A"][j]
            row = compare.pair(
                [direct[k][j] for k in ids],
                [restarted[k][j] for k in ids],
                registered["spring_ppm"],
            )
            if audit.encode(row["direct"]) != audit.encode(registered):
                raise ValueError("Changed primary results")
            cases[f"{key}.{j}"] = row
    return dict(
        version="sector-restart-results-1",
        inputs=header,
        direct=args.direct,
        first=args.direct_audit,
        restarted=args.restarted,
        script=digest(Path(__file__)),
        scoring=digest(Path(compare.__file__)),
        distances=digest(Path(flex_minima.__file__)),
        summary=compare.summarize(list(cases.values())),
        comparisons=cases,
        zero=zeros,
        responses=restarted,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=lab.FOLDER)
    p.add_argument("--original-root", type=Path, default=original.FOLDER)
    p.add_argument("--direct-audit", required=True)
    p.add_argument("--direct", required=True)
    p.add_argument("--restarted", required=True)
    p.add_argument("--report", type=Path, default=lab.RESULTS)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--record", action="store_true")
    mode.add_argument("--verify", action="store_true")
    args = p.parse_args()
    audit.output(args.report, args.record, grade(args))


if __name__ == "__main__":
    main()
