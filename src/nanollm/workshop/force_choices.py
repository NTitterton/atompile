"""Bounded force-law variants for the original carbon-and-hydrogen twist fixture."""

from __future__ import annotations

import math
import shutil
import tempfile
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from atompile import force_choices as grading
from atompile.fetch import digest
from nanollm import lammps
from nanollm.gears import stationary
from nanollm.geometry import Atoms

from . import small_rim as d

SPEC = Path("configs/force-choices.json")
PIN = "6a8c4a8e186f51a5f450d074046a7ac7926f58284e0f265e5e09e5df27fcf4c9"
PLAN = Path("reports/force-choices-plan.json")
RESULT = Path("reports/force-choices.json")
RAW = Path("reports/force-choices.json.gz")
AUDIT = Path("reports/force-choices-audit.json")
ORDER = ("reference", "ring", "lighter", "thinner", "traded", "reinforced", "small")
SCHEDULE = {
    "original": ("airebo 3.0 1 1", "CH.airebo"),
    "morse": ("airebo/morse 3.0 1 1", "CH.airebo-m"),
    "without_lj": ("airebo 3.0 0 1", "CH.airebo"),
    "without_torsion": ("airebo 3.0 1 0", "CH.airebo"),
    "rebo": ("rebo", "CH.rebo"),
}


@lru_cache(maxsize=1)
def settings():
    if SPEC.is_symlink() or digest(SPEC) != PIN:
        raise ValueError("Changed force protocol")
    cfg = d.read(SPEC)
    if (
        any(Path(k).is_symlink() or digest(Path(k)) != h for k, h in cfg["files"].items())
        or tuple(cfg["gears"]) != ORDER
        or tuple(SCHEDULE) != grading.MODES
        or cfg["force_fields"] != {k: list(v) for k, v in SCHEDULE.items()}
        or cfg["parameters"]["CH.airebo"] != lammps.POTENTIAL_SHA256
        or cfg["parameters"]["CH.rebo"] != lammps.CHECKSUMS["CH.rebo"]
    ):
        raise ValueError("Changed inputs")
    return cfg


def parameters(root, mode):
    if mode not in SCHEDULE or root.is_symlink() or not root.is_dir():
        raise ValueError("Unknown field or missing parameters")
    path = root / SCHEDULE[mode][1]
    if (
        path.is_symlink()
        or not path.is_file()
        or digest(path) != settings()["parameters"][path.name]
    ):
        raise ValueError("Different potential")
    return path


class Interaction(stationary.Library):
    """Replace only the two force-field lines of the existing setup."""

    def __init__(self, path, mode):
        if mode not in SCHEDULE:
            raise ValueError("Unknown interaction")
        super().__init__(path)
        self.mode = mode
        self.configured = False

    def _run(self, commands):
        if not self.configured:
            commands = rewrite(commands, self.mode)
            self.configured = True
        elif "pair_style" in commands or "pair_coeff" in commands:
            raise ValueError("Unexpected reconfiguration")
        super()._run(commands)


def rewrite(commands, mode):
    if mode not in SCHEDULE:
        raise ValueError("Unknown interaction")
    original, file = SCHEDULE["original"]
    field, name = SCHEDULE[mode]
    line = "pair_style " + original + '\npair_coeff * * "'
    if (
        commands.count(line) != 1
        or commands.count("pair_style ") != 1
        or commands.count("pair_coeff ") != 1
        or commands.count("/" + file + '" C H\n') != 1
    ):
        raise ValueError("Unexpected force template")
    return commands.replace(line, "pair_style " + field + '\npair_coeff * * "').replace(
        "/" + file + '" C H\n', "/" + name + '" C H\n'
    )


@contextmanager
def engine(path, root, mode, z, y, n):
    if not 0 < n < len(z) or not np.isin(z, [1, 6]).all():
        raise ValueError("Expected two nonempty subsets of C and H")
    parts = Atoms(z[:n], y[:n]), Atoms(z[n:], y[n:])
    source = parameters(root, mode)
    with tempfile.TemporaryDirectory() as folder, Interaction(path, mode) as service:
        local = Path(folder).resolve()
        lammps.write_data(local, parts)
        copy = local / source.name
        shutil.copyfile(source, copy)
        if digest(copy) != settings()["parameters"][copy.name]:
            raise ValueError("Changed parameters")
        service.setup(local, parts)
        if service.version != 20250722 or not service.configured:
            raise ValueError("Unexpected LAMMPS configuration")
        yield service


def distance_map(edges):
    graph = {}
    for a, b in edges.tolist():
        graph.setdefault(a, set()).add(b)
        graph.setdefault(b, set()).add(a)
    return graph


def steps(graph, a, b):
    if a == b or a not in graph or b not in graph:
        raise ValueError("Invalid pair")
    edge = {a}
    seen = set()
    for count in range(1, len(graph)):
        seen.update(edge)
        edge = set().union(*(graph[k] for k in edge)) - seen
        if b in edge:
            return count
        if not edge:
            break
    raise ValueError("Disconnected drawing")


def carbon_pairs(part, y, graph):
    """Site IDs are in the completed gear order, including any original hydrogens."""
    idx = np.flatnonzero(part.atoms.numbers == 6)
    pairs = idx[cKDTree(y[idx]).query_pairs(2.0, output_type="ndarray")]
    xyz = part.atoms.xyz
    result = []
    for a, b in sorted(pairs.tolist()):
        if b in graph[a]:
            continue
        length = float(np.linalg.norm(y[b] - y[a]))
        if length < 2:
            result.append(
                dict(
                    pair=[a, b],
                    hops=steps(graph, a, b),
                    distance_A=length,
                    initial_A=float(np.linalg.norm(xyz[b] - xyz[a])),
                )
            )
    return result


def summarize(items):
    records = [value for points in items.values() for value in points]

    def peak(k):
        return max((frame[k] for frame in records), default=None)

    for points in items.values():
        for index, frame in enumerate(points):
            if (
                frame["index"] != index
                or not 0 <= frame["energy_error_eV"] <= 2e-6
                or not 0 <= frame["force_error_eV_A"] <= 2e-6
                or frame["sites"] != frame["hub"] + frame["rim"] + frame["free"]
            ):
                raise ValueError("Changed state inventory")
            wide, narrow = frame["difference_pN_nm"]
            delta = abs((4 * narrow - wide) / 3 - frame["holding_pN_nm"])
            if not math.isclose(delta, frame["error_pN_nm"], rel_tol=0, abs_tol=2e-7):
                raise ValueError("Different finite difference")
            contacts = frame["close"]
            pairs = [tuple(pair["pair"]) for pair in contacts]
            if (
                pairs != sorted(set(pairs))
                or any(not 0 <= i < j < frame["sites"] for i, j in pairs)
                or any(
                    not 0 < row["distance_A"] < 2 or not 2 <= row["hops"] < frame["sites"]
                    for row in contacts
                )
            ):
                raise ValueError("Bad extra pair")
    extra = [row for frame in records for row in frame["close"]]
    return dict(
        points=len(records),
        atom_records=sum(q["sites"] for q in records),
        maximum_energy_error_eV=peak("energy_error_eV"),
        maximum_force_error_eV_A=peak("force_error_eV_A"),
        maximum_fd_error_pN_nm=peak("error_pN_nm"),
        close_pair_records=len(extra),
        longest_route=max((q["hops"] for q in extra), default=None),
        shortest_distance_A=min((q["distance_A"] for q in extra), default=None),
    )
