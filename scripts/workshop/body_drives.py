"""Run the frozen H16 bodies on the unchanged two-drive simulator."""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from atompile.fetch import digest
from nanollm.gears import dynamics, parts, tandem
from nanollm.rival import game
from nanollm.transmission import torque
from nanollm.workshop import body_cuts, tooth_rows

PIN = "050e72ed3d8c20e2fa64ad77db7eec32d9c5752c01a9659b5300807b2693f1bc"
DESIGNS = Path("reports/body-search.json")
CASES = ("reference", "ring", "selected")
PANELS = {"5fs": 0.005, "1.25fs": 0.00125}
MOUNT = (81.5, -5.75, 5)


@dataclass
class Pair:
    name: str
    machine: parts.Mesh

    @property
    def vector(self):
        return ["S8", self.name, *MOUNT]

    def assembly(self):
        return self.machine, tandem.Mount(*MOUNT)


def recover():
    if digest(DESIGNS) != PIN:
        raise ValueError("Wrong geometry report")
    document = json.loads(DESIGNS.read_bytes())
    designs = {}
    for key in CASES:
        a, b = body_cuts.recover(document, key)
        if MOUNT[0] - a.radius - 32 <= 3 * 3.4:
            raise ValueError("Body edit not isolated from mesh")
        designs[key] = Pair(key, parts.Mesh(a, b))
    return designs


def trials():
    for i in range(8):
        site = game.Installation(i, 0.0, 0.0, 0.0, 0.0, 0.0)
        for drive in tooth_rows.DRIVES:
            for label, case in zip(tooth_rows.STARTS, site.trials(), strict=True):
                if abs(case["load_pn_nm"]) != 925 or case["pitch_ps"] != 42 or case["scale"] != 1:
                    raise ValueError("Changed nominal load")
                yield i, drive, label, case


def panel(designs, key, saved=None):
    mode = dict(dt=PANELS[key], pitches=16)
    rows = []
    for name, pair in designs.items():
        for i, drive, label, case in trials():
            description = dict(body=name, tooth=i, drive=drive, start=label)
            if saved is None:
                measurement = tooth_rows.launch(pair, case, mode, drive)
            else:
                if len(rows) >= len(saved):
                    raise ValueError("Missing measurement")
                measurement = saved[len(rows)]["result"]
            tooth_rows.check(pair, case, mode, drive, measurement)
            rows.append(dict(**description, result=measurement))
            if saved is None and len(rows) % 16 == 0:
                print(key, len(rows), "of 192", flush=True)
    if saved is not None and rows != saved:
        raise ValueError("Unpaired measurement")
    return rows


def supply(r):
    return r["positive_work_ev"] + max(0.0, -r["delta_energy_ev"])


def compare(left, right):
    """Index all paired successes and reversals. Energy totals use the same starts."""
    if len(left) != len(right) or not len(left):
        raise ValueError("Unpaired outcomes")
    yes, no, both, neither = [], [], [], []
    for i, (x, y) in enumerate(zip(left, right, strict=True)):
        (
            (both if y["admissible"] else no)
            if x["admissible"]
            else (yes if y["admissible"] else neither)
        ).append(i)

    def work(values):
        return dict(
            brake_eV=math.fsum(values[i]["load_work_ev"] for i in both),
            supplied_eV=math.fsum(supply(values[i]) for i in both),
        )

    return dict(gained=yes, lost=no, both=both, neither=neither, left=work(left), right=work(right))


def stats(by_key):
    index = {}
    total = 0
    counts = {}
    reported = {}
    for label, rows in by_key.items():
        for name in CASES:
            results = [row["result"] for row in rows if row["body"] == name]
            if len(results) != 64:
                raise ValueError("Need eight complete groups")
            total += sum(x["steps"] for x in results)
            index[label, name] = results
            sub = np.array([r["admissible"] for r in results], dtype=bool).reshape(8, 2, 4)
            counts[label + "." + name] = dict(
                all=int(sub.all((1, 2)).sum()),
                speed=int(sub[:, 0].sum()),
                torque=int(sub[:, 1].sum()),
                passed=int(sub.sum()),
                per_start=sub.sum(0).tolist(),
            )
        for a, b in (("reference", "ring"), ("reference", "selected"), ("ring", "selected")):
            reported[label + "." + a + "-to-" + b] = compare(index[label, a], index[label, b])
    for name in CASES:
        reported["5-to-1.25fs." + name] = compare(index["5fs", name], index["1.25fs", name])
    return dict(steps=total, counts=counts, paired=reported)


def report(saved=None):
    designs = recover()
    kernels = {
        "speed": Path(dynamics.__file__).with_name("_trajectory.so"),
        "torque": torque.LIBRARY,
        "contacts": parts.LIBRARY,
    }
    builds = {k: digest(v) for k, v in kernels.items()} if saved is None else saved["kernels"]
    doc = {
        k: panel(designs, k, None if saved is None else saved["measurements"][k]) for k in PANELS
    }
    result = dict(
        version="body-drives-v1",
        geometry=PIN,
        script=digest(Path(__file__)),
        kernels=builds,
        mount=list(MOUNT),
        step_ps=PANELS,
        pitches=16,
        load_pN_nm=925,
        pitch_ps=42,
        measurements=doc,
        **stats(doc),
    )
    if saved is not None and result != saved:
        raise ValueError("Changed records or summary")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--record", type=Path)
    mode.add_argument("--verify", type=Path)
    mode.add_argument(
        "--check",
        type=Path,
        help="Check saved pairings and measurements without repeating trajectories",
    )
    args = parser.parse_args()
    if args.record and args.record.exists():
        parser.error("Choose an unused path")
    doc = report(None if not args.check else json.loads(args.check.read_bytes()))
    if args.verify and doc != json.loads(args.verify.read_bytes()):
        raise ValueError("Measurements differ")
    if args.record:
        with args.record.open("x", encoding="utf-8") as f:
            json.dump(doc, f, indent=2, allow_nan=False)
            f.write("\n")
    print(doc["steps"], "steps verified")


if __name__ == "__main__":
    main()
