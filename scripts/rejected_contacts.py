"""Keep rejected stationary points without including any of their forces in AtomPile."""

from __future__ import annotations

import argparse
import math
import re
from pathlib import Path

from atompile import contact
from atompile.fetch import atomic_json, digest


def rejection(log, root, index, control):
    lines = log.read_text().splitlines()
    keys = [m[1] for s in lines if (m := re.fullmatch(r"Starting (\S+) atoms 115", s))]
    match = re.fullmatch(
        r"ValueError: Unshifted SCF check failed orbit=(\S+) gap=(\S+) difference=(\S+)",
        lines[-1],
    )
    if len(keys) != 1 or keys[0] not in contact.keyset() - contact.profile_keys() or not match:
        raise ValueError("Expected one failed 115-atom unshifted check")
    key = keys[0]
    geom, sha, _, _ = contact.reference(root, index, key)
    g, gap, de = map(float, match.groups())
    iterations = {}
    for line in lines:
        if not line.startswith("Newton "):
            continue
        _, cycle, energy, norm, elapsed = line.split()
        state = dict(energy_hartree=float(energy), gradient=float(norm), seconds=float(elapsed))
        prev = iterations.setdefault(int(cycle), state)
        if prev != state or not all(map(math.isfinite, state.values())):
            raise ValueError("Invalid solver history")
    if (
        len(geom["coordinates_angstrom"]) != 115
        or not -math.inf < gap <= 0
        or not 0 <= g <= 1e-4
        or not 0 <= de <= 1e-8
        or not iterations
        or list(iterations) != list(range(1, len(iterations) + 1))
    ):
        raise ValueError("Expected a converged stationary point with nonpositive gap")
    solver = contact.load(control)["recipe"]
    proof = contact.control_check(
        root,
        {
            "recipe": dict(solver, key=key, source=sha, offset_angstrom=0.0),
            "control_sha256": digest(control),
        },
    )
    return key, dict(
        input_sha256=sha,
        log_sha256=digest(log),
        script_sha256=solver["script"],
        method=contact.PBE,
        control=proof,
        gap_hartree=gap,
        orbital_residual=g,
        energy_check_hartree=de,
        newton=list(iterations.values()),
        excluded="Nonpositive gap with integer occupations",
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("logs", type=Path, nargs="+")
    p.add_argument("--root", type=Path, default=Path("runs/electrons"))
    p.add_argument("--report", type=Path, default=Path("reports/rejected-contacts.json"))
    a = p.parse_args()
    index = contact.load(a.root / "inputs/index.json")
    control = a.root / "newton-control.json"
    cases = {}
    for path in a.logs:
        key, outcome = rejection(path, a.root, index, control)
        if key in cases:
            raise ValueError("Repeated geometry")
        cases[key] = outcome
        print(key, outcome["gap_hartree"], "Hartree")
    atomic_json(a.report, cases)


if __name__ == "__main__":
    main()
