"""Read support peaks over three requested revolutions of nominal design B."""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import flywheel as fw
import numpy as np
from flywheel_geometry import reactions

from atompile.fetch import atomic_json, digest

FINE = (0.01, 0.005, 0.0025)


@dataclass(frozen=True)
class Duration(fw.TurnPoint):
    def __post_init__(self):
        if self.dt_ps not in FINE:
            raise ValueError("Unsupported convergence step")
        fw.TurnPoint(**dict(asdict(self), dt_ps=0.005))


def trials():
    for step in FINE:
        for mass in ("S32", "none"):
            yield fw.Trial("B", fw.CASES["B"], mass, dt=step, pitches=96)


def peaks(mesh, trace, m):
    n = m["requested_steps"]
    if n % 3 or len(trace) != m["steps"] + 1:
        raise ValueError("Incorrect duration")
    result = []
    for j in range(3):
        start = j * (n // 3)
        # Assign a boundary to the following interval and include the very last sample.
        end = (j + 1) * (n // 3) + int(j == 2)
        block = trace[start:end]
        if not len(block):
            break
        a, b = reactions(block, m)
        support = np.maximum(a, b)
        peak = int(support.argmax())
        r = block[peak]
        pose = (r[1], r[2], m["span_angstrom"] + r[14], m["axial_angstrom"])
        direct = mesh.contacts(pose, scale=m["request"]["scale"])[[0, 1, 2, 3, 4, 5, 7]]
        if not np.allclose(direct, r[6:13], rtol=1e-8, atol=1e-9):
            raise ValueError("The full contact check differs at a reaction maximum")
        result.append(
            dict(
                interval=j + 1,
                samples=len(block),
                over_limit=int(np.sum(support > m["request"]["support_nn"])),
                peak_reaction_nn=float(support[peak]),
                support="input" if a[peak] >= b[peak] else "output",
                step_at_peak=start + peak,
                time_ps=float(r[0]),
                output_turns_at_peak=float((r[2] - trace[0, 2]) / (2 * math.pi)),
                pose=list(map(float, pose)),
                max_abs_contact_delta=float(np.max(abs(direct - r[6:13]))),
            )
        )
    if not math.isclose(
        max(r["peak_reaction_nn"] for r in result), m["peak_reaction_nn"], rel_tol=1e-12
    ):
        raise ValueError("Missing maximum")
    return result


def measure(bench, t):
    # Seat the same assembly for every test. The time step is supplied to the solver below.
    base = fw.Trial(t.name, t.design, t.wheel, dt=0.005, pitches=96)
    active, whole, gap, mount, q = bench.machine(base)
    request = Duration(**dict(asdict(q), dt_ps=t.dt))
    m, trace = fw.coupled.run(
        active, mount, request, gain=t.design.gain, pitches=t.pitches, record=True
    )
    data = peaks(whole, trace, m) if trace is not None else []
    return dict(
        trial=asdict(t),
        condition=t.condition,
        axial_gap=gap,
        atoms=len(whole.driver.atoms) + len(whole.follower.atoms),
        passive_sites=len(whole.driver.atoms) - len(active.driver.atoms),
        run=m,
        peaks=data,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("snapshot", type=Path)
    p.add_argument("--sha256", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--runs", type=Path, default=Path("runs/flywheel-convergence"))
    a = p.parse_args()
    if any(p.resolve().is_relative_to(a.snapshot.resolve()) for p in (a.out, a.runs)):
        p.error("Keep new measurements outside the dataset")
    bench = fw.Bench(a.snapshot, a.sha256)
    source = dict(
        snapshot=bench.pin,
        script=digest(Path(fw.__file__)),
        kernel=digest(fw.coupled.LIBRARY),
        convergence=digest(Path(__file__)),
        sensor=digest(Path(reactions.__code__.co_filename)),
        solver=digest(Path(fw.coupled.__file__)),
    )
    rows = []
    for t in trials():
        key = dict(**source, trial=asdict(t))
        path = a.runs / (fw.probe.reducer.fingerprint(key) + ".json")
        if not path.exists():
            r = measure(bench, t)
            atomic_json(path, dict(key=key, result=r))
        stored = json.loads(path.read_bytes())
        r = stored["result"]
        if stored["key"] != key or r["trial"] != asdict(t):
            raise ValueError("Different settings")
        rows.append(r)
        print(
            t.wheel,
            t.dt,
            [round(x["peak_reaction_nn"], 3) for x in r["peaks"]],
            r["run"]["failures"] or "pass",
            flush=True,
        )
    atomic_json(a.out, dict(**source, rows=rows))


if __name__ == "__main__":
    main()
