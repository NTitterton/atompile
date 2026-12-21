"""Questions about a single nonperiodic XYZ frame in the AtomPile training format."""

from __future__ import annotations

import itertools
import re
import string
from dataclasses import dataclass

import numpy as np

from atompile.records import NUMBERS, SYMBOLS
from atompile.tasks import neighbors
from nanollm.posttrain.symmetry import BINS, CUTOFFS, TASKS, angle

LABELS = {
    "shell": ("0", "1", "2", "3", "4", "5 or more"),
    "angle": ("<75°", "75–100°", "100–115°", "115–140°", "140–165°", ">165°"),
    "force": ("+x", "-x", "+y", "-y", "+z", "-z"),
    "species": ("H", "C", "N", "O"),
}
DIRECTIONS = np.repeat(np.eye(3, dtype=int), 2, axis=0)
DIRECTIONS[1::2] *= -1
IDENTITY = np.eye(3, dtype=int)


def read_xyz(path):
    """Require one explicit frame. Treat '?' as unknown only at a masked center."""
    with path.open(encoding="utf-8-sig") as f:
        count = f.readline().strip()
        if not re.fullmatch("[0-9]{1,7}", count) or not 3 <= int(count) <= 1_000_000:
            raise ValueError("Expected an XYZ count between 3 and 1000000")
        n = int(count)
        comment = f.readline()
        if not comment or re.search(r"\b(?:Lattice|pbc|Properties)\s*=", comment, re.I):
            raise ValueError("Use one plain, nonperiodic XYZ in angstroms with a comment line")
        z = np.empty(n, dtype=np.int16)
        positions = np.empty((n, 3))
        for i in range(n):
            fields = f.readline().split()
            if len(fields) != 4 or (fields[0] not in NUMBERS and fields[0] != "?"):
                raise ValueError(f"Expected symbol x y z on line {i + 3}")
            z[i] = NUMBERS.get(fields[0], 0)
            positions[i] = fields[1:]
        if any(line.strip() for line in f):
            raise ValueError("Unexpected second frame or trailing data")
        if not np.isfinite(positions).all() or np.max(np.abs(positions)) > 1e7:
            raise ValueError("Coordinates outside supported range")
    return z, positions


def axes():
    """Identity first, then the other proper signed permutations in a fixed order."""
    yield IDENTITY
    for order in itertools.permutations(range(3)):
        for signs in itertools.product((-1, 1), repeat=3):
            rot = IDENTITY[list(order)] * signs
            if not np.array_equal(rot, IDENTITY) and np.linalg.det(rot) > 0:
                yield rot


def signed_label(vector):
    i = int(np.argmax(np.abs(vector)))
    return 2 * i + int(vector[i] < 0)


@dataclass(frozen=True)
class Query:
    task: str
    center: int
    atoms: list[int]
    symbols: list[str]
    xyz: np.ndarray
    question: str
    options: tuple[str, ...]
    reference: dict | None

    @property
    def actions(self):
        return tuple(string.ascii_uppercase[: len(self.options)])

    def render(self, rotation=IDENTITY):
        lines = [self.question, "Nearest offsets in Å, up to eight within 5 Å"]
        for symbol, v in zip(self.symbols, self.xyz @ rotation, strict=True):
            lines.append(
                symbol + " " + " ".join(f"{x if abs(x) >= 0.0005 else 0.0:.3f}" for x in v)
            )
        lines.append("  ".join(f"{a} {b}" for a, b in zip(self.actions, self.options, strict=True)))
        lines.append("Return one letter.")
        return "\n".join(lines)

    def describe(self):
        return dict(
            task=self.task,
            center=self.center,
            neighbor_indices=self.atoms,
            prompt=self.render(),
            actions=dict(zip(self.actions, self.options, strict=True)),
            reference=self.reference,
        )

    def aggregate(self, outputs, rotations):
        """Undo force rotations before averaging conditional choice probabilities."""
        rows, mass, valid = [], [], []
        for pred, rotation in zip(outputs, rotations, strict=True):
            moves = pred["moves"]
            if len(moves) != len(self.actions) or set(moves) != set(self.actions):
                raise ValueError("Every alternative must be scored exactly once")
            by_action = dict(zip(moves, pred["probabilities"], strict=True))
            probs = np.array([by_action[a] for a in self.actions], dtype=float)
            m = pred["legal_mass"]
            if not (np.all(probs >= 0) and abs(probs.sum() - 1) < 1e-5 and 0 <= m <= 1):
                raise ValueError("Invalid probabilities")
            if self.task == "force":
                # Entry i in the original frame is shown as direction i @ R.
                probs = probs[[signed_label(v) for v in DIRECTIONS @ rotation]]
            rows.append(probs)
            mass.append(m)
            valid.append(pred["unconstrained_top_is_legal"])
        if not rows:
            raise ValueError("No model responses")
        scores = np.array(rows)
        avg = scores.mean(0)
        top = int(avg.argmax())
        return dict(
            answer=self.options[top],
            conditional=dict(zip(self.options, avg.tolist(), strict=True)),
            rotations=len(rows),
            agreeing_views=int((scores.argmax(1) == top).sum()),
            mean_legal_mass=float(np.mean(mass)),
            unconstrained_legal_count=int(np.count_nonzero(valid)),
            identity_answer=self.options[int(scores[0].argmax())],
            identity_conditional=dict(zip(self.options, scores[0].tolist(), strict=True)),
            mean_total_variation=float(np.mean(np.abs(scores - avg).sum(axis=1) * 0.5)),
        )

    def predict(self, designer, *, ensemble=False):
        rotations = list(axes()) if ensemble else [IDENTITY]
        answers = (
            designer.predict(self.render(r), self.actions, keep=len(self.actions))
            for r in rotations
        )
        return self.aggregate(answers, rotations)


def prepare(z, xyz, center, task, *, cutoff=None, choices=None, method=None):
    if task not in TASKS or not 0 <= center < len(z):
        raise ValueError("Specify a supported task and a zero-based center in the frame")
    z = np.asarray(z)
    xyz = np.asarray(xyz, dtype=float)
    if (
        z.ndim != 1
        or not np.issubdtype(z.dtype, np.integer)
        or np.any(z < 0)
        or np.any(z >= len(SYMBOLS))
        or xyz.shape != (len(z), 3)
        or not np.isfinite(xyz).all()
    ):
        raise ValueError("Invalid atomic frame")
    if np.any(z == 0) and not (task == "species" and np.flatnonzero(z == 0).tolist() == [center]):
        raise ValueError("Only the masked center may use ?")
    if (
        (choices is not None and task != "species")
        or (cutoff is not None and task != "shell")
        or (method is not None and task != "force")
    ):
        raise ValueError("Use --choices for species, --cutoff for shell and --method for force")
    env = neighbors(dict(positions_angstrom=xyz, pbc=[False] * 3), center, limit=8)
    if env is None or len(env[0]) < 2:
        raise ValueError("Need two neighbors within 5 Å and no overlap with the center")
    atoms, offsets, radii = env
    symbols = [SYMBOLS[z[j]] for j in atoms]
    element = SYMBOLS[z[center]]
    options = LABELS[task]
    reference = None
    if task == "angle":
        question = (
            f"Which interval contains the angle between the first two neighbors at {element}?"
        )
        theta = angle(offsets)
        reference = dict(
            angle_deg=theta,
            answer=options[int(np.searchsorted(BINS, theta))],
            near_boundary=bool(np.min(np.abs(BINS - theta)) < 1.0),
        )
    elif task == "shell":
        cutoff = 1.95 if cutoff is None else cutoff
        if cutoff not in CUTOFFS:
            raise ValueError(f"Choose a training cutoff from {CUTOFFS}")
        question = f"How many listed sites are within {cutoff:g} Å of {element} at the origin?"
        count = int(np.sum(radii < cutoff))
        reference = dict(
            within=count,
            answer=options[min(count, 5)],
            near_boundary=bool(np.min(np.abs(radii - cutoff)) < 0.005),
        )
    elif task == "species":
        question = "Identify the masked atom at the origin."
        if choices is not None:
            options = tuple(choices)
        if len(options) != 4 or len(set(options)) != 4 or any(k not in NUMBERS for k in options):
            raise ValueError("Choose four distinct element symbols")
        if z[center]:
            if element not in options:
                raise ValueError("Include the center element among --choices")
            reference = dict(answer=element)
    else:
        if not method or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9 /+.,()_-]{0,63}", method):
            raise ValueError("Name the method with --method, e.g. PBE or PBE-D3(BJ)/def2-SVP")
        question = f"Estimate the largest signed Cartesian force component on {element} at the origin ({method})."
    return Query(task, center, atoms.tolist(), symbols, offsets, question, options, reference)
