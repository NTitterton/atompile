"""Compare the actual cuts and spring responses along each selected H16 lineage."""

from __future__ import annotations

import argparse
import base64
import html
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from atompile import resources
from nanollm.workshop import body_cuts as c
from nanollm.workshop import body_topology as t
from nanollm.workshop.body_routes import Routes

if __package__:
    from . import body_view
    from . import check_topology as check
else:
    import body_view
    import check_topology as check

FILE = Path("examples/assembly/evolution.html")
OLD = Path("reports/body-endpoints.json")
LATEST = Path("reports/body-paths-twist.json")
HISTORY = Path("reports/body-paths.json.gz")


def pack(x, dtype):
    a = np.asarray(x, dtype=dtype)
    if not np.array_equal(a, x):
        raise ValueError("Packing overflow")
    return base64.b64encode(a.tobytes()).decode("ascii")


def energies(values):
    """Logarithmic scale from .002 to .2 squared angstrom, zero for a missing site."""
    a = np.log10(np.maximum(0.002, values) / 0.002)
    return np.where(values < 0, 0, 1 + np.rint(127 * np.clip(a, 0, 2)))


@lru_cache(maxsize=1)
def routes():
    return Routes()


def frame(driver, body, ids, source, reference, measured=None):
    cut = body.build(ids) if len(ids) else None
    part = body.base if cut is None else cut.part
    proxy, scores = t.shares(body, cut)
    mass = c.mass(driver.atoms) + c.mass(part.atoms)
    removed = np.array([], dtype=int)
    caps = np.empty((0, 4), int)
    if cut is not None:
        removed = cut.removed
        n = len(cut.caps)
        xyz = part.atoms.xyz[-n:]
        caps = np.column_stack((cut.caps[:, 0], np.rint(xyz * 500)))
        if n == 0 or not np.allclose(caps[:, 1:] / 500, xyz, rtol=0, atol=0.001000001):
            raise ValueError("Cap reconstruction")
    result = dict(
        mass=mass,
        atoms=len(part.atoms),
        carbon=len(ids),
        proposal=source["id"],
        spokes=routes().direct(ids),
        removed=pack(removed, "<u2"),
        caps=pack(caps, "<i2"),
        field=pack(energies(scores[scores >= 0]), "u1"),
        predicted=proxy["score_A2"] / reference,
        measured=measured,
    )
    if (
        source["pair_mDa"] != mass
        or source["carbon_sha256"] != c.stamp(ids)
        or ("proxy" in source and source["proxy"] != proxy)
    ):
        raise ValueError("Different body or response")
    return result


def history(driver, body, rows, selected, ref, measured):
    path, ids = t.lineage(rows, selected["path"][-1])
    if path != selected["path"] or ids.tolist() != selected["removed_carbon_ids"]:
        raise ValueError("Changed path")
    result = []
    prior = []
    for key in path:
        row = rows[key]
        prior = sorted(prior + row["new"])
        result.append(
            frame(driver, body, np.array(prior), row, ref, measured if key == path[-1] else None)
        )
    return result


def ratio(control, prior):
    if not control or not all(x["valid"] for x in control):
        return None
    return control[0]["torque_eV_per_rad2"] / prior


def payload(geometry_only=False):
    d, b = c.stock()
    test = check.test
    topo = check.selection()
    trace = check.search.load_history(HISTORY)
    check.search.validate(topo, trace)
    directional, graph, known, _ = test.frozen()
    ref = topo["proxy"]["score_A2"]
    measure = known["reference"]["stiffness"][0]["torque_eV_per_rad2"]
    stats = test.run(None, json.loads(OLD.read_bytes()))["results"]
    current = None if geometry_only else check.run(None, json.loads(LATEST.read_bytes()))
    base = dict(graph["reference"], id=None, carbon_sha256=c.stamp([]))
    original = frame(d, b, [], base, ref, 1.0)
    options = []
    for seed in t.SEEDS:
        items = []
        for name, label in zip(t.ARMS, ("Fixed map", "Updated map"), strict=True):
            key = str(seed)
            selected = topo["searches"][name][key]["choice"]
            if selected is None:
                items.append(dict(title=label, steps=[]))
                continue
            frac = None
            if current:
                record = current["decisions"][name][key]
                if "measured" in record:
                    frac = record["measured"][0]
            steps = history(d, b, trace[name][key], selected, ref, frac)
            items.append(dict(title=label, steps=steps))
        options.append(dict(label=f"Site cuts · seed {seed}", items=items))
    for name, doc in (
        ("Spring-guided openings", directional),
        ("Connectivity-guided openings", graph),
    ):
        items = []
        for key, label in zip(test.NAMES, ("Regular openings", "Varied openings"), strict=True):
            q = doc[key]
            ids = b.project([c.Slot(*slot) for slot in q["slots"]])
            rows = known[key]["stiffness"] if doc is graph else stats[key]["stiffness"]["final"]
            value = frame(d, b, ids, q, ref, ratio(rows, measure))
            items.append(dict(title=label, steps=[value]))
        options.append(dict(label=name, items=items))
    return dict(
        options=options,
        original=original,
        atoms=body_view.encode(b.base, 0),
        editable=pack(b.sites, "<u2"),
        reference=measure,
        reports={
            p.name: test.initial.digest(p)
            for p in [
                test.initial.DESIGNS,
                test.screen.PREVIOUS,
                test.CANDIDATES,
                OLD,
                check.PICK,
                HISTORY,
            ]
            + ([] if geometry_only else [LATEST])
        },
    )


def build(geometry_only=False):
    src = Path(__file__).with_suffix(".html").read_text()
    raw = json.dumps(
        payload(geometry_only), separators=(",", ":"), allow_nan=False, ensure_ascii=False
    )
    if "<" in raw or src.count("{{BODIES}}") != 1 or src.count("{{CREDIT}}") != 1:
        raise ValueError("Unsafe drawing data")
    return src.replace("{{BODIES}}", raw).replace(
        "{{CREDIT}}", html.escape(resources.MOORE_NOTICE.read_text())
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=FILE)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--geometry-only", action="store_true")
    args = p.parse_args()
    if args.geometry_only and args.out.resolve() == FILE.resolve():
        p.error("Use a different name for an unmeasured draft")
    page = build(args.geometry_only).encode()
    if args.verify:
        if args.out.read_bytes() != page:
            raise ValueError("Different comparison")
    else:
        with args.out.open("xb") as f:
            f.write(page)
    print(len(page), check.test.initial.digest(args.out))


if __name__ == "__main__":
    main()
