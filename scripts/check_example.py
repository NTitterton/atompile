"""Rescan the example and catalog winner more densely with additional offset directions."""

import json
from dataclasses import asdict
from math import cos, pi, sin
from pathlib import Path

import numpy as np

from nanollm.game import Brief, score
from nanollm.geometry import Bearing
from nanollm.lammps import PROBES, Simulator, scan
from nanollm.mechanics import metrics


def main():
    folder = Path("examples/armchair-8")
    fresh = json.loads((folder / "design.json").read_text())
    tests = json.loads(Path("reports/test.json").read_text())["tasks"]
    goal = next(t for t in tests if all(t[k] == fresh[k] for k in ("shaft", "load_nn", "goal")))
    reference = goal["oracle"]["id"]
    probes = list(PROBES)
    for h in (0.0, -0.6, 0.6):
        for j in range(6):
            theta = (j + 0.5) * pi / 3
            probe = (0.2 * cos(theta), 0.2 * sin(theta), h)
            if not any(np.allclose(probe, p) for p in probes):
                probes.append(probe)
    simulator = Simulator.local()
    report = {"samples": 293, "probes_angstrom": probes}
    for method, key in [("catalog", reference), ("fresh", fresh["selected"])]:
        b = Bearing.parse(key)
        brief = Brief(b.shaft, goal["load_nn"], goal["goal"])
        data = scan(simulator, b, samples=293, probes=probes)
        case = {"id": key}
        for label, x in (("denser_grid", data[: len(PROBES)]), ("extra_offsets", data)):
            result = metrics(x, probes[: len(x)])
            case[label] = {**asdict(result), **asdict(score(brief, b, result))}
        report[method] = case
        print(method, case, flush=True)
    (folder / "sensitivity.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
