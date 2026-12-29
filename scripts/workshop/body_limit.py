"""Issue and check mass-constrained upper bounds for the H16 carbon spring score."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from fractions import Fraction
from pathlib import Path

import numpy as np

from atompile.fetch import digest
from nanollm.workshop import body_limit as m

BUDGETS = (90, 87, 86, 85, 80)
REFERENCE = Fraction("489.1174024")  # The earlier H16 spring result in square angstrom.
GOAL = Fraction(4, 5) * REFERENCE
REPEATS = 64
GRID = 2**22
LIMIT = 8_000_000
REPORT = Path("reports/body-limit.json")
FLOWS = Path("reports/body-flows.json.gz")


def integers(rows, shape):
    array = np.asarray(rows)
    if (
        array.shape != shape
        or array.dtype.kind not in "iu"
        or any(type(v) is not int for v in np.asarray(rows, dtype=object).flat)
        or np.any(array > 2**40)
        or np.any(array < -(2**40))
    ):
        raise ValueError("Expected bounded integer witness")
    return array.astype(np.int64, copy=False)


def signature(st):
    source = hashlib.sha256()
    for data, representation in [
        (st.x, "<f8"),
        (st.first, "<i8"),
        (st.second, "<i8"),
        (st.mid, "<i8"),
        (st.free, "<i8"),
        (st.ids, "<i8"),
        (st.hub, "u1"),
        (st.rim, "u1"),
    ]:
        source.update(np.asarray(data, dtype=representation).tobytes())
    return dict(
        version="body-limit-v1",
        geometry=source.hexdigest(),
        sources={
            p.name: digest(p)
            for p in map(Path, (__file__, m.__file__, m.springs.__file__, m.cuts.__file__))
        },
        mass_mDa=st.mass,
        scale=m.SCALE,
        grid=GRID,
        unit=m.UNIT,
        hydrogen=m.H,
        editable=len(st.free),
        first=len(st.first),
        second=len(st.second),
        multiple=int(np.sum(st.mid < 0)),
        iterations=REPEATS,
        reference_A2=float(REFERENCE),
        target_A2=float(GOAL),
    )


def witness(st, v, price, allocation):
    movable = ~(st.hub | st.rim)
    if not np.array_equal(v, m.rounded(st, v)):
        raise ValueError("Unrounded displacement")
    return dict(
        field=(GRID * v[movable]).astype(np.int64).tolist(),
        price=price,
        allocation=allocation.tolist(),
    )


def necessary_mass(total, rule, proof, threshold):
    """Invert one affine upper bound. The same charges work at every saving."""
    price = proof["price"]
    if price <= 0 or not isinstance(threshold, Fraction):
        raise ValueError("Require a positive price and an exact target")
    excess = rule.ceiling + price * rule.n - proof["flow"] - threshold * m.SCALE
    return max(0, total - (excess * m.UNIT // price))


def certificate(st, percent, w):
    movable = ~(st.hub | st.rim)
    v = np.zeros_like(st.x)
    v[st.rim] = m.springs.modes(st.x[st.rim])
    v[movable] = integers(w["field"], (int(movable.sum()), 3)) / GRID
    rule = m.problem(st, v, percent)
    proof = rule.cert(w["price"], integers(w["allocation"], rule.u.shape))
    return dict(
        percent=percent,
        required_mDa=rule.required,
        full_charge=rule.ceiling,
        edges=len(rule.u),
        **proof,
        upper_A2=proof["numerator"] / proof["denominator"],
        minimum_mDa_at_target=necessary_mass(st.mass, rule, proof, GOAL),
    )


def hunt(st, percent):
    field = m.Field(st)
    best = None
    for count, v, result, _, _ in field.steps(REPEATS, percent):
        if best is None or result["numerator"] < best[0]:
            best = result["numerator"], count, m.rounded(st, v)
        if count % 8 == 7:
            print("percent", percent, "trials", count + 1, flush=True)
    if best is None:
        raise ValueError("No useful price")
    _, step, shape = best
    final, charge, _, _ = m.select(m.problem(st, shape, percent))
    return witness(st, shape, final["price"], charge), step


def pack(st, weights, steps):
    if set(weights) != set(map(str, BUDGETS)) or set(steps) != set(weights):
        raise ValueError("Wrong budgets")
    if not all(type(v) is int and 0 <= v < REPEATS for v in steps.values()):
        raise ValueError("Invalid iteration")
    raw = m.cuts.encode(weights)
    if len(raw) > LIMIT:
        raise ValueError("Witness size")
    bounds = [certificate(st, p, weights[str(p)]) for p in BUDGETS]
    return dict(
        **signature(st),
        proof=hashlib.sha256(raw).hexdigest(),
        chosen_iterations=steps,
        bounds=bounds,
        minimum_mDa_at_target=max(q["minimum_mDa_at_target"] for q in bounds),
    ), raw


def solve(st):
    weights = {}
    steps = {}
    for p in BUDGETS:
        weights[str(p)], steps[str(p)] = hunt(st, p)
    return pack(st, weights, steps)


def check(st, report, raw):
    weights = json.loads(raw)
    doc, expected = pack(st, weights, report["chosen_iterations"])
    if m.cuts.encode(doc) != m.cuts.encode(report) or expected != raw:
        raise ValueError("Changed proof")
    return doc


def main():
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--record", action="store_true")
    group.add_argument("--check", action="store_true")
    group.add_argument("--verify", action="store_true")
    p.add_argument("--report", type=Path, default=REPORT)
    p.add_argument("--proof", type=Path, default=FLOWS)
    args = p.parse_args()
    st = m.stock()
    if args.record:
        if (
            args.report.exists()
            or args.proof.exists()
            or args.report.resolve() == args.proof.resolve()
        ):
            p.error("Choose fresh files")
        doc, raw = solve(st)
        with args.proof.open("xb") as f:
            f.write(gzip.compress(raw, mtime=0))
        with args.report.open("x") as f:
            json.dump(doc, f, indent=2, allow_nan=False)
            f.write("\n")
    else:
        with gzip.open(args.proof, "rb") as f:
            raw = f.read(LIMIT + 1)
        if len(raw) > LIMIT:
            raise ValueError("Large file")
        doc = check(st, json.loads(args.report.read_bytes()), raw)
        if args.verify:
            full, payload = solve(st)
            if m.cuts.encode(doc) != m.cuts.encode(full) or raw != payload:
                raise ValueError("Recomputation changed")
    print("checked", len(doc["bounds"]), "budgets")


if __name__ == "__main__":
    main()
