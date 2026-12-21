"""Grounded completion examples. Labels never appear in the model's input fields."""

from __future__ import annotations

import hashlib
import json
import math
import string
from collections import Counter
from dataclasses import asdict, dataclass

import numpy as np
import pyarrow as pa

from .records import SYMBOLS

VERSION = "tasks-v1"
SPLITS = ("train", "validation", "test")
EXCLUDE = {"graphene-d2", "graphene-d3", "graphene-qmc", "md22-tube", "md22-cage", "moore"}
LETTERS = string.ascii_uppercase

SCHEMA = pa.schema(
    {
        "id": pa.string(),
        "split": pa.string(),
        "group": pa.string(),
        "task": pa.string(),
        "source": pa.string(),
        "object": pa.string(),
        "source_rows": pa.list_(pa.int64()),
        "prompt": pa.string(),
        "actions": pa.list_(pa.string()),
        "answer": pa.string(),
        "details": pa.string(),
    },
    metadata={b"atompile": VERSION.encode()},
)


def fingerprint(value):
    return hashlib.sha256(value.encode()).hexdigest()


def seed(value):
    return int(fingerprint(value)[:16], 16)


def composition(numbers):
    """Different supercells and orderings of a stoichiometry share one global split."""
    counts = Counter(numbers)
    d = math.gcd(*counts.values())
    return "composition/" + ",".join(
        f"{SYMBOLS[n]}{count // d}" for n, count in sorted(counts.items())
    )


def split_for(group):
    bucket = seed("atompile-split-1/" + group) % 100
    return "train" if bucket < 84 else ("validation" if bucket < 92 else "test")


@dataclass(frozen=True)
class Example:
    split: str
    group: str
    task: str
    source: str
    object: str
    source_rows: tuple[int, ...]
    prompt: str
    actions: tuple[str, ...]
    answer: str
    details: str = "{}"

    @property
    def id(self):
        return fingerprint(self.prompt)

    def __post_init__(self):
        if self.split not in SPLITS or not self.group or not self.source or not self.task:
            raise ValueError("Missing group, split or task")
        if (
            self.answer not in self.actions
            or not 2 <= len(set(self.actions)) == len(self.actions) <= 1024
        ):
            raise ValueError("Answer must be an unambiguous allowed action")
        if "<|" in self.prompt or not self.prompt.strip():
            raise ValueError("Untrusted control token or empty input")

    def row(self):
        return {"id": self.id, **asdict(self)}

    @classmethod
    def read(cls, row):
        data = row.copy()
        identity = data.pop("id")
        data["actions"] = tuple(data["actions"])
        data["source_rows"] = tuple(data["source_rows"])
        ex = cls(**data)
        if ex.id != identity:
            raise ValueError("Modified prompt")
        return ex


def brief(task, row, body, choices, correct, *, indices=None, **meta):
    group = composition(row["atomic_numbers"])
    actions = tuple(LETTERS[: len(choices)])
    options = "  ".join(f"{tag} {option}" for tag, option in zip(actions, choices, strict=True))
    return Example(
        split_for(group),
        group,
        task,
        row["source"],
        row["object"],
        (row["source_row"],) if indices is None else indices,
        f"{body}\n{options}\nReturn one letter.",
        actions,
        actions[correct],
        json.dumps(meta, sort_keys=True, allow_nan=False, separators=(",", ":")),
    )


def neighbors(row, center, cutoff=5.0, limit=10):
    """All periodic images in a ball, including periodic self images except the origin.

    Integer bounds follow from the reciprocal lengths. Avoid unbounded image
    enumerations on near-singular or extremely thin input cells.
    """
    pos = np.asarray(row["positions_angstrom"], dtype=float)
    delta = pos - pos[center]
    periodic = np.asarray(row["pbc"], dtype=bool)
    if periodic.any():
        basis = np.asarray(row["cell_angstrom"], dtype=float)[periodic]
        if np.linalg.matrix_rank(basis) < len(basis):
            return None
        inverse = np.linalg.pinv(basis)
        delta -= np.rint(delta @ inverse) @ basis
        reach = np.floor(0.500000001 + cutoff * np.linalg.norm(inverse, axis=0))
        if np.max(reach) > 12 or len(pos) * np.prod(2 * reach + 1) > 240000:
            return None
        shifts = np.stack(
            np.meshgrid(*(np.arange(-k, k + 1) for k in reach), indexing="ij"), axis=-1
        )
        delta = (delta[None, :, :] + (shifts.reshape(-1, len(basis)) @ basis)[:, None, :]).reshape(
            -1, 3
        )
    radius = np.linalg.norm(delta, axis=1)
    if np.sum(radius < 0.35) != 1:
        return None
    # Equivalent periodic images can have radii that differ only in the last
    # bit on different CPU targets. Resolve those ties by physical offset,
    # independent of image enumeration and the platform's reduction order.
    key = radius.round(8)
    order = np.flatnonzero((key > 0.35) & (key <= cutoff))
    x, y, z = delta[order].round(8).T
    order = order[np.lexsort((z, y, x, key[order]))[:limit]]
    return order % len(pos), delta[order], radius[order]


def random_axes(rng):
    """One of the 24 proper signed permutations. Coordinates and forces turn together."""
    rotation = np.eye(3)[rng.permutation(3)] * rng.choice([-1.0, 1.0], 3)
    if np.linalg.det(rotation) < 0:
        rotation[:, 0] *= -1
    return rotation


def site_prompt(row, rng, task):
    numbers = np.asarray(row["atomic_numbers"])
    if not 2 <= len(numbers) <= 2048:
        return None
    choices = None
    if task == "force":
        if row["forces_ev_a"] is None:
            return None
        forces = np.asarray(row["forces_ev_a"])
        sizes = np.linalg.norm(forces, axis=1)
        candidates = np.flatnonzero((sizes > 0.05) & (sizes < 30))
        if not len(candidates):
            return None
        index = int(rng.choice(candidates))
    else:
        if task == "species" and len(set(numbers)) < 2:
            return None
        index = int(rng.integers(len(numbers)))
    env = neighbors(row, index, limit=8)
    if env is None:
        return None
    atoms, xyz, r = env
    if len(atoms) < 2:
        return None
    rot = random_axes(rng)
    xyz = xyz @ rot
    label = SYMBOLS[numbers[index]]
    details = {
        "center": index,
        "basis": rot.astype(int).tolist(),
        "neighbor_indices": atoms.tolist(),
    }
    if task == "force":
        force = forces[index] @ rot
        axis = int(np.argmax(np.abs(force)))
        if np.partition(np.abs(force), 1)[1] > 0.93 * abs(force[axis]):
            return None
        answer = 2 * axis + int(force[axis] < 0)
        choices = ("+x", "-x", "+y", "-y", "+z", "-z")
        question = f"Estimate the largest signed Cartesian force component on {label} at the origin ({row['method']})."
        details["target_force_ev_a"] = force.tolist()
    elif task == "species":
        # Match distractors to plausible elements and the other species in a frame.
        pool = sorted(
            (set(map(int, numbers)) | {1, 5, 6, 7, 8, 9, 14, 15, 16, 17, 32})
            - {int(numbers[index])}
        )
        options = [label] + [SYMBOLS[z] for z in rng.choice(pool, 3, replace=False)]
        rng.shuffle(options)
        choices = options
        answer = choices.index(label)
        question = "Identify the masked atom at the origin."
    elif task == "angle":
        angle = math.degrees(
            math.acos(float(np.clip(np.dot(xyz[0], xyz[1]) / (r[0] * r[1]), -1, 1)))
        )
        edges = [75.0, 100.0, 115.0, 140.0, 165.0]
        if min(abs(v - angle) for v in edges) < 1.0:
            return None
        question = f"Which interval contains the angle between the first two neighbors at {label}?"
        choices = ("<75°", "75–100°", "100–115°", "115–140°", "140–165°", ">165°")
        answer = int(np.searchsorted(edges, angle))
        details["angle_deg"] = angle
    elif task == "shell":
        threshold = float(rng.choice([1.65, 1.95, 2.4, 2.85, 3.2]))
        count = int(np.sum(r < threshold))
        if count == 0 or np.min(np.abs(r - threshold)) < 0.005:
            return None
        question = f"How many listed sites are within {threshold:g} Å of {label} at the origin?"
        choices = ("0", "1", "2", "3", "4", "5 or more")
        answer = min(count, 5)
        details["within"] = count
    else:
        raise ValueError(task)
    lines = []
    for atom, vec in zip(atoms, xyz, strict=True):
        symbol = "?" if task == "species" and atom == index else SYMBOLS[numbers[atom]]
        lines.append(symbol + " " + " ".join(f"{v if abs(v) >= 0.0005 else 0.0:.3f}" for v in vec))
    context = "\n".join(lines)
    return brief(
        task,
        row,
        f"{question}\nNearest offsets in Å, up to eight within 5 Å\n{context}",
        choices,
        answer,
        **details,
    )


def charge_prompt(row, signal, rng):
    """Compare like species pairs, without feeding the answer or the electron counts."""
    z = row["atomic_numbers"]
    values = np.asarray(signal["midpoint_density_e_a3"])
    pairs = np.asarray(signal["pairs"], dtype=int)
    distances = np.asarray(signal["distances_angstrom"])
    pool = np.flatnonzero((distances > 0.65) & (distances < 3.5) & (values > 0.001) & (values < 8))
    if len(pool) < 2:
        return None
    for _ in range(16):
        choice = rng.choice(pool, 2, replace=False)
        a, b = values[choice]
        if abs(a - b) < 0.05 * max(a, b) or abs(a - b) < 0.002:
            continue
        descriptions = []
        for i in choice:
            u, v = pairs[i]
            descriptions.append(f"{SYMBOLS[z[u]]}–{SYMBOLS[z[v]]} at {distances[i]:.3f} Å")
        if descriptions[0] == descriptions[1]:
            continue
        return brief(
            "density",
            row,
            f"Estimate which pair has higher electron density at its midpoint ({row['method']}).",
            descriptions,
            int(b > a),
            pairs=pairs[choice].tolist(),
            density_e_a3=values[choice].tolist(),
        )
    return None


def mode_prompt(row, signal):
    if (
        not row["configuration"].endswith("/unperturbed")
        or signal["predicted_phonon_stable"] is None
    ):
        return None
    n = row["n_atoms"]
    lengths = np.linalg.norm(row["cell_angstrom"], axis=1)
    volume = abs(float(np.linalg.det(row["cell_angstrom"]))) / n
    neighbors0 = neighbors(row, 0, limit=6)
    if neighbors0 is None or len(neighbors0[0]) < 2:
        return None
    env = ", ".join(
        f"{SYMBOLS[row['atomic_numbers'][i]]} {r:.3f}"
        for i, r in zip(neighbors0[0], neighbors0[2], strict=True)
    )
    shape = " ".join(f"{s:.3f}" for s in lengths)
    return brief(
        "phonon",
        row,
        f"Estimate the harmonic phonon stability label for {signal['formula']} ({row['method']}). "
        f"Supercell lengths {shape} Å, volume {volume:.2f} Å³ per atom. "
        f"First {SYMBOLS[row['atomic_numbers'][0]]} site has neighbors in Å of {env}.",
        ("stable", "unstable"),
        int(not signal["predicted_phonon_stable"]),
        system=signal["system"],
        minimum_thz=signal["min_frequency_thz"],
    )


def energy_prompt(a, b, rng):
    """Compare small full geometries under the same method, boundary and source."""
    if any(r["energy_ev"] is None or not 2 <= r["n_atoms"] <= 18 for r in (a, b)):
        return None
    if any(
        a[field] != b[field] for field in ["source", "object", "pbc", "method", "atomic_numbers"]
    ):
        return None
    if abs(a["energy_ev"] - b["energy_ev"]) < 0.02:
        return None
    if rng.random() < 0.5:
        a, b = b, a

    def compact(r):
        rows = []
        if any(r["pbc"]):
            rows.append("Cell " + " ".join(f"{v:.3f}" for v in np.ravel(r["cell_angstrom"])))
        for n, xyz in zip(r["atomic_numbers"], r["positions_angstrom"], strict=True):
            rows.append(SYMBOLS[n] + " " + " ".join(f"{v:.3f}" for v in xyz))
        return "\n".join(rows)

    first, second = compact(a), compact(b)
    if first == second:
        return None
    return brief(
        "energy",
        a,
        f"Which configuration has lower total energy under {a['method']}? Coordinates in Å.\nA\n{first}\nB\n{second}",
        ("first", "second"),
        int(b["energy_ev"] < a["energy_ev"]),
        indices=(a["source_row"], b["source_row"]),
        energy_ev=[a["energy_ev"], b["energy_ev"]],
    )
