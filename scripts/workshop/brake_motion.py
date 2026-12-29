"""Read every Mounting Repeats training start and decompose viscous brake work."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

from atompile import brake, tables
from atompile.fetch import digest
from atompile.snapshot import Snapshot

if __package__:
    from . import step_response as study
else:
    import step_response as study

NAME = "mounting-repeats"
PIN = "56798bb3d20317897c8b071003dec20313e74e6c87ba6fb7d194e1b42e7aa367"


def moment(rotors):
    (gear,) = [x for x in rotors if x["rotor"] == "H16"]
    if gear["teeth"] != 16 or gear["mask"] != 963:
        raise ValueError("Wrong H16")
    x = np.array(gear["positions_angstrom"])
    z = np.array(gear["atomic_numbers"])
    if (
        not np.isin(z, (1, 6)).all()
        or x.shape != (11274, 3)
        or z.shape != (11274,)
        or not np.isfinite(x).all()
    ):
        raise ValueError("Wrong follower drawing")
    return float((np.where(z == 1, 1.008, 12.011) * (x[:, :2] ** 2).sum(1)).sum())


def row(r, inertia):
    completed = r["status"] == "completed"
    if not completed:
        if r["admissible"]:
            raise ValueError("Incomplete pass")
        return dict(state=r["status"], passed=False)
    x = brake.measurement(r, moment_da_a2=inertia)
    supplied = r["positive_work_ev"] + max(0.0, -r["delta_energy_ev"])
    if x["variable_share"] is None or supplied <= 0 or not math.isfinite(supplied):
        raise ValueError("No work recorded on a completed drive")
    return dict(
        state="completed",
        passed=r["admissible"],
        delivered_eV=r["load_work_ev"],
        supplied_eV=supplied,
        torque_fraction=x["mean_torque_pN_nm"] / abs(r["load_pn_nm"]),
        **x,
    )


def spread(seq):
    values = list(seq)
    return np.percentile(values, [5, 50, 95]).tolist() if values else None


def motion(rows):
    if not rows:
        return None
    if any(r["state"] != "completed" for r in rows):
        raise ValueError("Incomplete sample")
    totals = {
        k: math.fsum(r[k] for r in rows)
        for k in ("delivered_eV", "supplied_eV", "uniform_eV", "variable_eV")
    }
    if not math.isclose(totals["delivered_eV"], totals["variable_eV"] + totals["uniform_eV"]):
        raise ValueError("Lost brake energy")
    return dict(
        count=len(rows),
        **totals,
        work_fraction=totals["delivered_eV"] / totals["supplied_eV"],
        uniform_fraction=totals["uniform_eV"] / totals["supplied_eV"],
        variable_share=totals["variable_eV"] / totals["delivered_eV"],
        percentiles={
            k: spread(r[k] for r in rows)
            for k in ("torque_fraction", "mean_torque_pN_nm", "power_nW", "variable_share")
        },
    )


def aggregate(rows):
    statuses = Counter(r["state"] for r in rows)
    complete = [r for r in rows if r["state"] == "completed"]
    return dict(
        attempts=len(rows),
        status=dict(sorted(statuses.items())),
        complete=motion(complete),
        passed=motion([r for r in complete if r["passed"]]),
        failed=motion([r for r in complete if not r["passed"]]),
    )


def matched(left, right):
    if not left.keys() == right.keys():
        raise ValueError("Different physical requests")
    complete = [
        (a, right[k]) for k, a in left.items() if a["state"] == right[k]["state"] == "completed"
    ]
    ok = [(a, b) for a, b in complete if a["passed"] and b["passed"]]

    def describe(items):
        return dict(
            n=len(items),
            absolute={
                k: spread(abs(a[k] - b[k]) for a, b in items)
                for k in ("mean_torque_pN_nm", "power_nW", "variable_share")
            },
        )

    return dict(attempts=len(left), both_completed=describe(complete), both_passed=describe(ok))


def report(db):
    if db.sha256 != PIN:
        raise ValueError("Wrong Mounting Repeats edition")
    groups = study.labels.organize(study.pairs.rows(db, "games", "train"))
    data = study.index(groups, study.pairs.rows(db, "measurements", "train"))
    inertia = moment(study.pairs.rows(db, "rotors", "geometry"))
    results = {}
    processed = {}
    n = sum(map(len, data.values()))
    if n != 30432:
        raise ValueError("Missing launches")
    for name, entries in data.items():
        values = {k: row(entries[k], inertia) for k in sorted(entries)}
        processed[name] = values
        results[name] = {}
        for drive in study.game.STARTS:
            selected = {k: v for k, v in values.items() if k[2] == drive}
            results[name][drive] = {
                start: aggregate([v for k, v in selected.items() if k[3].startswith(start)])
                for start in ("cold", "warm")
            }
    pairs = {}
    for a, b in (("resolution", "quarter"), ("long", "deep")):
        pairs[a + "-" + b] = {}
        for drive in study.game.STARTS:
            x, y = ({k: v for k, v in processed[q].items() if k[2] == drive} for q in (a, b))
            pairs[a + "-" + b][drive] = matched(x, y)
    return dict(
        version="brake-motion-v1",
        dataset=PIN,
        script=digest(Path(__file__)),
        reader=digest(Path(brake.__file__)),
        checks=digest(Path(study.__file__)),
        launches=n,
        follower_da_a2=inertia,
        percentiles=[5, 50, 95],
        panels=results,
        matched=pairs,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=tables.DEFAULT)
    p.add_argument("--download", action="store_true")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--record", type=Path)
    mode.add_argument("--verify", type=Path)
    a = p.parse_args()
    if a.record and a.record.exists():
        p.error("Choose a new report")
    if a.download:
        tables.obtain(
            NAME,
            tables=[("rotors", "geometry"), ("games", "train"), ("measurements", "train")],
            out=a.root,
            limit_mb=50,
        )
    doc = report(Snapshot(a.root / NAME, sha256=PIN))
    if a.verify and doc != json.loads(a.verify.read_bytes()):
        raise ValueError("Different brake report")
    if a.record:
        with a.record.open("x", encoding="utf-8") as f:
            json.dump(doc, f, indent=2, allow_nan=False)
            f.write("\n")
    print(doc["launches"], "physical launches")


if __name__ == "__main__":
    main()
