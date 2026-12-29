"""Assemble an offline eight-sector load experiment from checked response tables."""

from __future__ import annotations

import argparse
import base64
import html
import json
from pathlib import Path

import numpy as np

from atompile import resources
from atompile.fetch import digest

if __package__:
    from . import rim_thresholds as rt
else:
    import rim_thresholds as rt

ss, op = rt.cycles, rt.op
FILE = Path("examples/assembly/sharing.html")
ORDER = ("reinforced", "parent", "previous")
LABELS = ("Five chains restored", "Parent before repair", "Earlier lightweight")
SCALE = 500


def pack(rotor):
    """The sign of each site's tag identifies carbon or hydrogen in the drawing."""
    z, x = rotor.atoms.numbers, rotor.atoms.xyz
    unit = rt.api.design.unit(z, x)
    tag = np.where(z == 1, -1, 0)
    support = rt.api.design.free_states.field(z, x, 0)[0]
    tag[support] = 9
    if (unit.any(axis=2).sum(axis=0) > 1).any():
        raise ValueError("Overlapping force sites")
    for j, f in enumerate(unit):
        mask = f.any(axis=1)
        if not mask.any() or tag[mask].any():
            raise ValueError("Moved rim")
        tag[mask] = j + 1
    if np.sum(tag == 9) != 1587 or not np.array_equal(tag < 0, z == 1):
        raise ValueError("Changed fixture")
    xyz = np.rint(x * SCALE)
    record = np.column_stack((xyz, tag))
    raw = record.astype("<i2")
    if not np.array_equal(record, raw) or np.max(np.abs(raw[:, :3] / SCALE - x)) > 0.00100001:
        raise ValueError("Coordinate error")
    return base64.b64encode(raw.tobytes()).decode("ascii")


def assemble(points, load, w, context):
    by_load = {row["load"]: row for row in points if abs(row["load"]) == load}
    if len(by_load) != 2:
        raise ValueError("Missing signed measurement")
    rows = [by_load[s * load] for s in rt.api.SIGNS]
    return dict(
        torque=load,
        w=w.tolist(),
        trial=context,
        angle=[p["along_mdeg"] if p["status"] == "resolved" else None for p in rows],
        returned=[p["returns"] for p in rows],
        passed=[p["passed"] for p in rows],
    )


def sources(include):
    plan, fit, limits = rt.fixed()
    q, rotors = op.early.plan()
    if op.encode(q) != op.early.PLAN.read_bytes() or rt.bounds.compute() != fit:
        raise ValueError("Changed drawings or bounds")
    single = ss.s.points.p.report("rim-arcs")
    group = extra = None
    evidence = [ss.s.PLAN, rt.bounds.REPORT, op.early.OUT, op.early.PLAN]
    if include:
        entries = ss.archive(None, False)
        group = ss.summary(plan, rt.bounds.PLAN, entries, limits)
        if op.encode(group) != ss.s.OUT.read_bytes():
            raise ValueError("Changed shared scores")
        extra = rt.report(plan, fit, limits, op.archive(rt.RAW, None, False))
        if op.encode(extra) != rt.OUT.read_bytes():
            raise ValueError("Changed boundary checks")
        evidence.extend((ss.s.OUT, rt.OUT))
    bodies = []
    for name, label in zip(ORDER, LABELS, strict=True):
        d = plan["drawings"][name]
        matrix = d["small"]["matrix_mdeg"]
        checked = fit["gears"][name]["small"]
        layouts = {
            k: rt.api.design.weights(d["layouts"][k]["shares"]).tolist()
            for k in ("opposite", "cross", "uniform", "eight")
        }
        layouts["free"] = rt.api.design.weights(d["unconstrained"]["8"]["shares"]).tolist()
        actual = []
        for j in range(8):
            item = single["grades"][name]["arcs"][str(j)]
            for n in (500, 1000):
                actual.append(assemble(item["steps"], n, np.eye(8)[j], "One sector"))
        if include:
            results = group["outcomes"][name]
            if results["four"] != results["eight"]:
                raise ValueError("Different optimal measurements")
            for k in ("opposite", "cross", "uniform", "eight"):
                actual.append(
                    assemble(results[k]["directions"], 1000, np.array(layouts[k]), "Shared load")
                )
            for key, v in extra["bodies"][name]["settings"].items():
                actual.append(
                    assemble(v["directions"], int(key), np.array(layouts["eight"]), "Rim threshold")
                )
        meta = q["roster"][name]
        bodies.append(
            dict(
                id=name,
                label=label,
                atomCount=meta["atoms"],
                mass=meta["pair_mDa"] / 1000,
                xyzt=pack(rotors[name]),
                matrix=matrix,
                forces=d["net_pN"],
                layouts=layouts,
                tests=actual,
                balanced=checked["balanced"]["highest_integer_pN_nm"],
                best=checked["unconstrained"]["minimum_mdeg"],
            )
        )
    return dict(
        scale=SCALE, bodies=bodies, complete=include, sources={f.name: digest(f) for f in evidence}
    )


def build(payload):
    template = Path(__file__).with_suffix(".html").read_text()
    data = json.dumps(payload, separators=(",", ":"), allow_nan=False)
    if "<" in data or template.count("{{DATA}}") != 1 or template.count("{{NOTICE}}") != 1:
        raise ValueError("Unexpected page contents")
    return template.replace("{{DATA}}", data).replace(
        "{{NOTICE}}", html.escape(resources.MOORE_NOTICE.read_text())
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=FILE)
    cli.add_argument("--single-only", action="store_true")
    cli.add_argument("--verify", action="store_true")
    arg = cli.parse_args()
    if arg.out.is_symlink() or (arg.single_only and arg.out.resolve() == FILE.resolve()):
        cli.error("Choose a separate file for a preview")
    page = build(sources(not arg.single_only))
    if arg.verify:
        if arg.out.read_text() != page:
            raise ValueError("Changed display")
    else:
        with arg.out.open("x") as f:
            f.write(page)
    print(arg.out, digest(arg.out))


if __name__ == "__main__":
    main()
