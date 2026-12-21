"""Answer public Matched Science prompts by geometry retrieval from training only."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from decimal import Decimal, localcontext
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist, pdist

from atompile import science_rules as rules
from atompile.fetch import atomic_json, digest
from atompile.snapshot import Snapshot
from atompile.tasks import fingerprint

CFG = Path(__file__).resolve().parents[1] / "configs/matched-neighbors.json"
DEFAULT = Path("artifacts/experiments/matched")
TYPES = ("species", "population", "force")
AXES = np.stack([np.eye(3), -np.eye(3)], axis=1).reshape(6, 3)


def site(body):
    lines = body.splitlines()[2:]
    if not 2 <= len(lines) <= 8:
        raise ValueError("Missing neighbors")
    coords = np.zeros((9, 3))
    coords[1 : len(lines) + 1] = [rules.xyz(row) for row in lines]
    return pdist(coords), coords


def charge(labels):
    if len(labels) != 2:
        raise ValueError("Expected two sites")
    pairs = np.zeros((2, 5))
    for j, text in enumerate(labels):
        radii = list(map(float, text.split()[3::2]))
        if not 1 <= len(radii) <= 5 or not all(0 < k <= 5 for k in radii):
            raise ValueError("Bad neighbor distances")
        pairs[j, : len(radii)] = radii
    return pairs


def carry(x, y, action):
    """Transport the signed unit vector in x to y, ignoring unresolved directions."""
    if x.shape != y.shape or x.ndim != 2 or x.shape[1] != 3 or not 0 <= action < 6:
        raise ValueError("Incompatible neighbors or action")
    u, s, vt = np.linalg.svd(x.T @ y, full_matrices=False)
    use = s > s[0] * 1e-10
    direction = AXES[action] @ u[:, use] @ vt[use]
    return int((AXES @ direction).argmax()), int(sum(use))


@dataclass
class Bank:
    ids: list
    vectors: np.ndarray
    coords: np.ndarray | None
    labels: np.ndarray


def banks(training):
    tmp = {k: ([], [], [], []) for k in TYPES}
    prev = None
    for batch in training.batches(
        "supervised", "train", columns=["id", "task", "prompt", "completion"], batch_size=2048
    ):
        for r in batch.to_pylist():
            uid = r["id"]
            text = r["prompt"][0]["content"]
            answer = r["completion"][0]["content"]
            t = r["task"]
            if (
                t not in tmp
                or uid != fingerprint(text)
                or (prev is not None and prev >= uid)
                or r["prompt"] != [dict(role="user", content=text)]
                or r["completion"] != [dict(role="assistant", content=answer)]
            ):
                raise ValueError("Training order or prompt changed")
            prev = uid
            ids, features, xyz, labels = tmp[t]
            body, letters, options = rules.parts(text)
            target = letters.index(answer)
            if t == "population":
                rows = charge(options)
                ids.extend((uid, uid))
                features.extend((rows.ravel(), rows[::-1].ravel()))
                labels.extend((target, 1 - target))
            else:
                vector, x = site(body)
                ids.append(uid)
                features.append(vector)
                if t == "force":
                    xyz.append(x)
                labels.append(options[target] if t == "species" else target)
    return {
        t: Bank(ids, np.array(f), np.array(x) if x else None, np.array(labels))
        for t, (ids, f, x, labels) in tmp.items()
    }


def nearest(distances, query, bank, task):
    """Resolve close scores from the displayed decimals, then keep the first true tie."""
    idx = int(np.argmin(distances))
    if not np.isfinite(distances[idx]):
        return idx
    tied = np.flatnonzero(distances <= distances[idx] + 1e-12 * max(1, distances[idx]))
    if len(tied) == 1:
        return idx

    # Distances for charge have two decimal places. Site coordinates have
    # three, so all squared site separations are integers in (0.001 Å)^2.
    def resolve(vec):
        if task == "population":
            return [Decimal(round(float(r) * 100)) * 10 for r in vec]
        return [Decimal(round((float(r) * 1000) ** 2)).sqrt() for r in vec]

    with localcontext() as ctx:
        ctx.prec = 60
        a = resolve(query)

        def cost(j):
            b = resolve(bank[j])
            score = sum((x - y) ** 2 for x, y in zip(a, b, strict=True))
            return score.quantize(Decimal("1e-40"))

        return int(min(tied, key=cost))


def predict(q, lookup):
    if set(q) != {"section", "id", "prompt", "choices", "task"} or q["section"] != "science":
        raise ValueError("Expected an unlabelled science question")
    task = q["task"]
    bank = lookup[task]
    text = q["prompt"][0]["content"]
    body, letters, options = rules.parts(text)
    if (
        q["id"] != fingerprint(text)
        or letters != tuple(q["choices"])
        or q["prompt"] != [dict(role="user", content=text)]
    ):
        raise ValueError("Changed public prompt")
    if task == "population":
        v = charge(options).ravel()
    else:
        v, y = site(body)
    distances = cdist(v[None], bank.vectors, "sqeuclidean")[0]
    missing = []
    if task == "species":
        available = np.zeros(distances.shape, dtype=bool)
        for option in options:
            winners = bank.labels == option
            if not winners.any():
                missing.append(option)
            available |= winners
        distances[~available] = np.inf
    idx = nearest(distances, v, bank.vectors, task)
    rank = None
    if not np.isfinite(distances[idx]):
        if len(missing) != len(options):
            raise ValueError("Unexpected nonfinite distance")
        return None, dict(uid=None, distance=None, rank=None, missing=missing)
    if task == "species":
        choice = options.index(bank.labels[idx])
    elif task == "population":
        choice = int(bank.labels[idx])
    else:
        choice, rank = carry(bank.coords[idx], y, int(bank.labels[idx]))
    return letters[choice], dict(
        uid=bank.ids[idx],
        distance=round(float(np.sqrt(distances[idx])), 10),
        rank=rank,
        missing=missing,
    )


def answer(snapshot, prompts, out, receipt=None):
    for path in (out, receipt):
        if path and (
            path.exists() or path.is_symlink() or path.resolve().is_relative_to(snapshot.root)
        ):
            raise ValueError("Choose new output paths outside the dataset")
    if receipt and out.resolve() == receipt.resolve():
        raise ValueError("Keep the receipt separate")
    training = banks(snapshot)
    readings = {}
    lines = []
    with prompts.open(encoding="utf8") as stream:
        for line in stream:
            q = json.loads(line)
            if q["id"] in readings:
                raise ValueError("Repeated prompt")
            label, info = predict(q, training)
            lines.append(json.dumps(dict(id=q["id"], answer=label)) + "\n")
            readings[q["id"]] = info
    if not readings:
        raise ValueError("Empty exam")
    with out.open("x", encoding="utf8") as f:
        f.writelines(lines)
    if receipt:
        atomic_json(
            receipt,
            dict(
                dataset=snapshot.sha256,
                config=digest(CFG),
                prompts=digest(prompts),
                answers=digest(out),
                script=digest(Path(__file__)),
                readings=readings,
            ),
        )
    return len(readings)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("prompts", type=Path)
    p.add_argument("answers", type=Path)
    p.add_argument("--training", type=Path, default=DEFAULT)
    p.add_argument("--receipt", type=Path)
    args = p.parse_args()
    settings = json.loads(CFG.read_bytes())
    dataset = Snapshot(args.training, sha256=settings["dataset"])
    print(answer(dataset, args.prompts, args.answers, args.receipt), "questions")
