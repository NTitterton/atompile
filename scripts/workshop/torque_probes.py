"""Test the energy derivative on saved states at five different angular steps."""

import argparse
import json
import math
from pathlib import Path

import numpy as np

if __package__:
    from . import check_compliance as audit
else:
    import check_compliance as audit

c = audit.c
GRID = (80, 40, 20, 10, 5)


def estimates(compute, y, rim, holding):
    """Symmetric differences and 4th-order extrapolations in pN nm.

    The response is evaluated at fixed interior coordinates. These angles
    are probes of the energy gradient, not new equilibrium configurations.
    """
    if not math.isfinite(holding):
        raise ValueError("Invalid measured torque")

    def energy(h):
        q = y.copy()
        a, b = y[rim, 0], y[rim, 1]
        co, sn = math.cos(h), math.sin(h)
        q[rim, 0] = co * a - sn * b
        q[rim, 1] = sn * a + co * b
        val = compute(q)[0]
        if not math.isfinite(val):
            raise ValueError("Invalid energy")
        return val

    energies = []
    slopes = []
    for microrad in GRID:
        h = microrad / 1e6
        a, b = energy(h), energy(-h)
        energies.append([a, b])
        slopes.append((a - b) / (2 * h) * audit.EV_TO_PN_NM)
    rich = [(4 * b - a) / 3 for a, b in zip(slopes[:-1], slopes[1:], strict=True)]
    return dict(
        energy_eV=energies,
        raw_pN_nm=slopes,
        corrected_pN_nm=rich,
        error_pN_nm=[abs(z - holding) for z in rich],
    )


def calculate(sim, path, rotor, folder, key, r):
    z = rotor.atoms.numbers
    n = len(z) // 2
    source = c.state_file(folder, key, r["index"])
    if source.is_symlink() or source.stat().st_size != 48 * len(z):
        raise ValueError("Invalid state file")
    y = audit.state.array(len(z), source.read_bytes(), r["state_sha256"])[:, :3]
    rim = c.f.c.radii(rotor.atoms.xyz) >= 40
    pair = audit.Atoms(z[:n], y[:n]), audit.Atoms(z[n:], y[n:])
    with c.stationary.forces(sim, pair, path=path) as engine:
        if engine.version != c.VERSION:
            raise ValueError("Changed numerical build")
        # Reproduce the old call order for the small steps separately in the main audit.
        energy, _ = engine.compute(y)
        if abs(energy - r["energy_eV"]) > 2e-6:
            raise ValueError("Inconsistent energy")
        return estimates(engine.compute, y, rim, r["holding_pN_nm"])


def summary(points):
    error = np.asarray([r["error_pN_nm"] for r in points], float)
    loss = np.array([r["old_error_pN_nm"] for r in points])
    if (
        error.shape != (len(points), len(GRID) - 1)
        or not np.isfinite(error).all()
        or np.min(error) < 0
    ):
        raise ValueError("Bad comparisons")
    return dict(
        count=len(points),
        max_error_pN_nm=error.max(0).tolist(),
        median_error_pN_nm=np.median(error, axis=0).tolist(),
        old_max_error_pN_nm=float(loss.max()),
        above_tenth=(error > 0.1).sum(0).tolist(),
        old_above_tenth=int((loss > 0.1).sum()),
        max_old_change_pN_nm=max(abs(r["corrected_pN_nm"][-1] - r["old_pN_nm"]) for r in points),
    )


def study(folder, path, lighter):
    report = Path(
        "reports/lighter-response-audit.json" if lighter else "reports/compliance-audit.json"
    )
    data_path = audit.LIGHTER if lighter else audit.MEASUREMENT
    prior = json.loads(report.read_bytes())
    data = json.loads(data_path.read_bytes())
    library, jobs = audit.inventory(data, folder, lighter)
    if (
        prior["script"] != c.digest(Path(audit.__file__))
        or prior["observations"] != c.digest(data_path)
        or prior["library"] != library
        or c.digest(path) != library
    ):
        raise ValueError("Changed measurements")
    sim = c.Simulator.local()
    samples = []
    for name, rows in data["readings"].items():
        for r in rows:
            old = prior["points"][len(samples)]
            if (old["body"], old["index"]) != (name, r["index"]):
                raise ValueError("Inconsistent order")
            q = calculate(sim, path, *jobs[name], r)
            samples.append(
                dict(
                    body=name,
                    index=r["index"],
                    holding_pN_nm=r["holding_pN_nm"],
                    old_pN_nm=old["extrapolated_pN_nm"],
                    old_error_pN_nm=old["absolute_error_pN_nm"],
                    **q,
                )
            )
        print("checked", len(samples), flush=True)
    if len(samples) != len(prior["points"]):
        raise ValueError("Missing point")
    return dict(
        version="torque-probes-1",
        audit=c.digest(report),
        script=c.digest(Path(__file__)),
        angles_microrad=list(GRID),
        summary=summary(samples),
        points=samples,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--states", type=Path, required=True)
    p.add_argument("--library", type=Path, default=c.stationary.SHARED)
    p.add_argument("--lighter", action="store_true")
    m = p.add_mutually_exclusive_group(required=True)
    m.add_argument("--record", type=Path)
    m.add_argument("--verify", type=Path)
    a = p.parse_args()
    if a.record and a.record.exists():
        p.error("Choose a new path")
    data = study(a.states, a.library, a.lighter)
    if a.record:
        c.save(a.record, (json.dumps(data, indent=2, allow_nan=False) + "\n").encode())
    elif c.f.c.encode(data) != c.f.c.encode(json.loads(a.verify.read_bytes())):
        raise ValueError("Different gradient study")
    print(data["summary"])


if __name__ == "__main__":
    main()
