"""Distinguish the frozen stock reference from the independent repeat of every grid point."""

from __future__ import annotations

import argparse
from pathlib import Path

import fast_tables as ft
import joint_records as rec
import joint_scans as scans
import numpy as np

from atompile.fetch import digest
from atompile.snapshot import Snapshot
from nanollm.gears import fast_command, joint, motion_language, parts, turn_live
from nanollm.gears import joint_motion as jm

OUT = Path("reports/joint-stock.json")
CLOCKS = joint.surface.CLOCKS


def differences(x, y):
    """Archive both readings at every changed address. Leave both input arrays untouched."""
    if (
        x.dtype != np.float32
        or y.dtype != x.dtype
        or x.shape != y.shape
        or not np.isfinite(y).all()
        or not np.isfinite(x).all()
    ):
        raise ValueError("Expected two finite contact grids")
    positions = np.argwhere(x.view("u4") != y.view("u4"))
    if len(positions) > 10000:
        raise ValueError("Substantial disagreement in intact field. Inspect the solver settings.")
    delta = []
    for address in positions:
        idx = tuple(address)
        a, b = x[idx], y[idx]
        ua, ub = int(a.view("u4")), int(b.view("u4"))

        def ordered(bits):
            return 0x80000000 - bits if bits & 0x80000000 else bits

        delta.append(
            dict(
                index=address.tolist(),
                published=float(a),
                repeat=float(b),
                ulp=abs(ordered(ua) - ordered(ub)),
            )
        )
    return dict(
        reference=jm.ta.array_key(x), replica=jm.ta.array_key(y), shape=list(x.shape), changes=delta
    )


def original(z, clock, proof):
    """Recover the v1 calculation input from the exact sparse pair and verify its digest."""
    item = proof["grids"][CLOCKS.index(clock)]
    d = item["readings"]
    if item["clock"] != clock or list(z.shape) != d["shape"] or jm.ta.array_key(z) != d["replica"]:
        raise ValueError("Not the registered repeat")
    v = z.copy()
    for row in d["changes"]:
        pos = tuple(row["index"])
        if v[pos] != row["repeat"]:
            raise ValueError("Different measurement at recorded location")
        v[pos] = row["published"]
    if jm.ta.array_key(v) != d["reference"]:
        raise ValueError("Cannot recover the original stock readings")
    return v


def profile(values):
    records, h = jm.questions()
    prompts = [r["prompt"] for r in records]
    items = [jm.coordinate_inputs.parse(t) for t in prompts]
    policy = motion_language.load("motion.direct")
    data = policy.fields.data.copy()
    data[jm.PAIR_INDEX] = values
    field = jm.fe.Estimates(data)
    model = jm.FastPicker("fast_gpt", policy._weights, field)
    top = model.predict(prompts, hidden=h).round(10).argmax(1)
    passed, credit = field.predict(items)
    best = credit.mean(-1).round(10).argmax(1)
    return passed, credit, top, best


def compare(stored, replica):
    a, v, x, u = profile(stored)
    b, w, y, t = profile(replica)
    return dict(
        estimates=int(np.any(stored != replica, axis=-1).sum()),
        changes=int((stored != replica).sum()),
        flags=int((a != b).sum()),
        cases=int(a.size),
        value_changes=int((v != w).sum()),
        largest_credit_gap=float(abs(v - w).max()),
        decisions={
            name: [
                dict(index=int(i) + 1, published=jm.ta.CODES[s[i]], repeat=jm.ta.CODES[r[i]])
                for i in np.flatnonzero(s != r)
            ]
            for name, s, r in (("motion.direct", x, y), ("interpolated", u, t))
        },
    )


def verify_report():
    record = rec.load(OUT)
    if (
        record["source"] != digest(Path(__file__))
        or record["parent"] != ft.settings()["parent"]
        or record["reference_table"] != fast_command.PIN
        or record["menu"] != joint.MENU_PIN
    ):
        raise ValueError("Different stock audit")
    return record


def reproduce(snapshot, root):
    cfg = ft.settings()
    data = Snapshot(snapshot, sha256=cfg["parent"])
    source = rec.load(ft.source.REPORT)
    stored = fast_command.grid().data[jm.PAIR_INDEX]
    parameters = ft.ft.Pair.read(joint.pair((0, 0)))
    cases = rec.load(turn_live.RECIPES)["cases"]
    meta = rec.load(root / "run.json")
    if {k: meta[k] for k in scans.spec()} != scans.spec():
        raise ValueError("Different new contact code")
    proof = dict(
        parent=data.sha256,
        source=digest(Path(__file__)),
        menu=joint.MENU_PIN,
        reference_table=fast_command.PIN,
        run=meta,
        grids=[],
    )
    replica = np.empty_like(stored)
    for pair, clock, x in ft.scans(data, "test", source["cad"]):
        if pair != joint.PAIR:
            continue
        col = CLOCKS.index(clock)
        addresses = [(0, clock, i) for i in range(25)]
        files = {
            scans.basename(loc): scans.slab(root, loc, None, scans.fingerprint(meta), False)
            for loc in addresses
        }
        y = scans.field(root, dict(files=files), 0, clock)
        d = differences(x, y)
        expected, count, clipped = ft.estimate(x, pair, parameters, cases)
        if clipped or not np.array_equal(stored[:, :, col], expected):
            raise ValueError("The original v1 inputs no longer reproduce the reference")
        fresh, ticks, clipped = ft.estimate(y, pair, parameters, cases)
        if clipped:
            raise ValueError("Stock sample outside scan")
        replica[:, :, col] = fresh
        row = dict(
            clock=clock,
            readings=d,
            reference_steps=count,
            repeat_steps=ticks,
            reference=jm.ta.array_key(expected),
            repeat=jm.ta.array_key(fresh),
            changed_motions=int(np.any(expected != fresh, axis=-1).sum()),
        )
        proof["grids"].append(row)
        print(clock, len(d["changes"]), row["changed_motions"], flush=True)
        if not np.array_equal(original(y, clock, proof), x):
            raise ValueError("Wrong input reconstruction")
        if len(proof["grids"]) == len(CLOCKS):
            break
    if len(proof["grids"]) != len(CLOCKS):
        raise ValueError("Missing intact clock settings")
    diff = [r for m in proof["grids"] for r in m["readings"]["changes"]]
    proof.update(
        comparisons=compare(stored, replica),
        numbers=int(len(CLOCKS) * 25 * np.prod(scans.SLAB)),
        changes=len(diff),
        max_ulp=max((r["ulp"] for r in diff), default=0),
        channels={
            key: sum(r["index"][-1] == i for r in diff) for i, key in enumerate(parts.OBSERVABLES)
        },
    )
    return proof


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--snapshot", type=Path, default=ft.source.ROOT)
    p.add_argument("--root", type=Path, default=scans.ROOT)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    report = reproduce(args.snapshot, args.root)
    rec.ensure(OUT, report, not args.verify)
    verify_report()
    print(report["changes"], report["max_ulp"], report["comparisons"], digest(OUT))
