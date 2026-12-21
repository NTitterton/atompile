"""Independent geometry, label and permutation checks on questions about atomic sites."""

from __future__ import annotations

import itertools
import json
import re
from collections import defaultdict
from dataclasses import replace

import numpy as np

from atompile.tasks import seed

TASKS = ("shell", "angle", "species", "force")
BINS = np.array([75.0, 100.0, 115.0, 140.0, 165.0])
CUTOFFS = (1.65, 1.95, 2.4, 2.85, 3.2)
# For row vectors, x' = y, y' = z, z' = x. A proper rotation with no fixed axis label.
CYCLE = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]])


def parts(ex):
    question, label, *lines, choices, end = ex.prompt.splitlines()
    if (
        ex.task not in TASKS
        or label != "Nearest offsets in Å, up to eight within 5 Å"
        or not 2 <= len(lines) <= 8
        or end != "Return one letter."
    ):
        raise ValueError("Unrecognized site prompt")
    values = []
    for token, choice in zip(ex.actions, choices.split("  "), strict=True):
        if not choice.startswith(token + " "):
            raise ValueError("Mismatched choice labels")
        values.append(choice[len(token) + 1 :])
    fields = [line.split() for line in lines]
    xyz = np.array([p[1:] for p in fields], dtype=float)
    if xyz.shape != (len(lines), 3) or not np.isfinite(xyz).all():
        raise ValueError("Invalid offsets")
    return question, label, lines, values, end, xyz


def angle(points):
    a, b = points[:2]
    den = np.linalg.norm(a) * np.linalg.norm(b)
    if den <= 0:
        raise ValueError("Invalid bond vector")
    return float(np.degrees(np.arccos(np.clip(a @ b / den, -1, 1))))


def count(question, xyz):
    m = re.search(r"within ([0-9.]+) Å", question)
    if not m:
        raise ValueError("Unknown shell cutoff")
    return min(int((np.linalg.norm(xyz, axis=1) < float(m[1])).sum()), 5)


def direct(ex):
    """Use only visible numbers to solve the two geometric tasks."""
    q, _, _, values, _, xyz = parts(ex)
    if ex.task == "angle":
        key = ("<75°", "75–100°", "100–115°", "115–140°", "140–165°", ">165°")[
            np.searchsorted(BINS, angle(xyz))
        ]
    elif ex.task == "shell":
        key = ("0", "1", "2", "3", "4", "5 or more")[count(q, xyz)]
    else:
        raise ValueError("Needs a geometric target")
    return ex.actions[values.index(key)]


def mutations(ex):
    """Each variant is tested only against its original. Never chain perturbations."""
    q, heading, lines, choices, end, xyz = parts(ex)
    tokens = ex.actions
    old = tokens.index(ex.answer)
    identity = list(range(len(tokens)))
    original = list(range(len(xyz)))

    def altered(
        kind,
        *,
        prompt=q,
        body=lines,
        options=choices,
        permutation=identity,
        target=None,
        **metadata,
    ):
        answer = permutation[old] if target is None else target
        options = "  ".join(f"{t} {c}" for t, c in zip(tokens, options, strict=True))
        info = dict(
            parent=ex.id,
            operation=kind,
            answer_map=permutation if target is None else None,
            **metadata,
        )
        changed = replace(
            ex,
            prompt="\n".join([prompt, heading, *body, options, end]),
            answer=tokens[answer],
            details=json.dumps(info, separators=(",", ":"), sort_keys=True),
        )
        if ex.task in ("angle", "shell") and direct(changed) != changed.answer:
            raise ValueError("Variant geometry disagrees with visible answer")
        return changed

    if ex.task in ("angle", "shell") and direct(ex) != ex.answer:
        raise ValueError("Original geometry cannot be solved from its printed numbers")
    turn = xyz @ CYCLE
    turned = [
        line.split()[0] + " " + " ".join(f"{v if v != 0 else 0.0:.3f}" for v in vector)
        for line, vector in zip(lines, turn, strict=True)
    ]
    perm = identity
    if ex.task == "force":
        if choices != ["+x", "-x", "+y", "-y", "+z", "-z"]:
            raise ValueError("Unexpected signed axes")
        perm = [4, 5, 0, 1, 2, 3]
        force = np.asarray(json.loads(ex.details)["target_force_ev_a"]) @ CYCLE
        index = int(np.argmax(np.abs(force)))
        if perm[old] != 2 * index + int(force[index] < 0):
            raise ValueError("Rotation and force disagree")
    yield altered("cycle", body=turned, permutation=perm, rotation=CYCLE.tolist())
    # Reversing the first two points leaves their angle unchanged.
    order = ([1, 0] + original[:1:-1]) if ex.task == "angle" else original[::-1]
    yield altered("reorder", body=[lines[i] for i in order], order=order)
    distance = 1 + seed(ex.id + "-labels") % (len(choices) - 1)
    perm = [(i - distance) % len(tokens) for i in identity]
    yield altered("relabel", options=choices[distance:] + choices[:distance], permutation=perm)

    if ex.task == "shell":
        lengths = np.linalg.norm(xyz, axis=1)
        for cutoff in sorted(CUTOFFS, key=lambda c: seed(ex.id + str(c))):
            question = re.sub(r"within [0-9.]+ Å", f"within {cutoff:g} Å", q)
            new = count(question, xyz)
            if new != old and new > 0 and np.min(np.abs(lengths - cutoff)) >= 0.01:
                yield altered("changed", prompt=question, target=new, cutoff=cutoff)
                break
    if ex.task == "angle":
        pairs = list(itertools.combinations(original, 2))
        for i, j in sorted(pairs, key=lambda ij: seed(ex.id + str(ij))):
            value = angle(xyz[[i, j]])
            new = int(np.searchsorted(BINS, value))
            if new != old and np.min(np.abs(BINS - value)) >= 1:
                order = [i, j] + [k for k in original if k not in (i, j)]
                yield altered("changed", body=[lines[k] for k in order], target=new, order=order)
                break


def score(original, variants, predictions):
    """Report accuracy jointly and consistency with each transformed label map."""
    parents = {e.id: e for e in original}
    records = defaultdict(list)
    for ex in variants:
        info = json.loads(ex.details)
        parent = parents[info["parent"]]
        p = predictions[parent.id]
        q = predictions[ex.id]
        mapping = info["answer_map"]
        if (
            parent.task != ex.task
            or parent.actions != ex.actions
            or p not in ex.actions
            or q not in ex.actions
        ):
            raise ValueError("Incompatible predictions")
        mapped = ex.actions[mapping[ex.actions.index(p)]] if mapping else None
        records[(ex.task, info["operation"])].append(
            (parent.answer == p, ex.answer == q, p != q, ex.answer != parent.answer, mapped == q)
        )
    table = defaultdict(dict)
    for (task, op), samples in sorted(records.items()):
        good, after, change, expected, stable = np.array(samples).T
        if not np.all(
            expected == (op in ("changed", "relabel") or task == "force" and op == "cycle")
        ):
            raise ValueError("Unexpected transformation target")
        table[task][op] = dict(
            pairs=len(samples),
            original=float(good.mean()),
            variant=float(after.mean()),
            both_correct=float((good & after).mean()),
            correct_given_original=float(after[good].mean()) if good.any() else None,
            moved=float(change.mean()),
            should_move=bool(expected[0]),
            consistency=float(stable.mean()) if op != "changed" else None,
        )
    return dict(table)


def challenge(original, reserved=()):
    """Exclude copies of known prompts and all members of ambiguous collisions."""
    from collections import Counter

    if not original or any(ex.task not in TASKS for ex in original):
        raise ValueError("Missing site examples")
    seen = {ex.id for ex in original}
    if len(seen) != len(original):
        raise ValueError("Repeated parent")
    seen.update(reserved)
    proposals = [row for parent in original for row in mutations(parent)]
    counts = Counter(r.id for r in proposals)
    selected = [r for r in proposals if counts[r.id] == 1 and r.id not in seen]
    if not selected:
        raise ValueError("No new transformations")
    return selected, dict(
        parents=len(original),
        generated=len(proposals),
        removed=len(proposals) - len(selected),
        kept=len(selected),
        tasks=dict(Counter(r.task for r in selected)),
        operations=dict(Counter(json.loads(r.details)["operation"] for r in selected)),
    )
