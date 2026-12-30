"""Choose an equal-mass edit using a limited correction to a fixed spring estimate."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file

from . import bounded_choices as q
from . import integrity
from . import single_choices as previous
from .chain_lookup import read
from .fetch import digest

task, api = q.b, q.api
ROLES = {f"bounded-{arm}-{seed}": ("bounded", arm, seed) for seed in task.SEEDS for arm in q.t.ARMS}
DESIGNERS = ("base", "prior", *(k for k, (_, role, _) in ROLES.items() if role != "tester"))
DEFAULT = "bounded-league-" + str(task.SEEDS[0])
SNAPSHOT = Path("artifacts/experiments/bounded-players")
N, CODES = 96, 2508


def _validate(raw, n, name):
    previous.check(raw, n, name.replace("bounded-", "isolated-"))


def names(player):
    if player not in DESIGNERS:
        raise ValueError("Choose a designer")
    if player == "prior":
        return ()
    if player == "base":
        return ("base",)
    branch, arm, seed = ROLES[player]
    roles = ("base", player)
    if arm == "league":
        roles += ("sectors", f"{branch}-tester-{seed}")
    return roles


def select(row, player, labels, values):
    """Use one score per code, preserving multiplicity and physical tie order."""
    keys = names(player)
    panel = task.catalog([row])
    if labels != panel.labels or set(values) != set(keys):
        raise ValueError("Unexpected chain codes or players")
    for name, raw in values.items():
        _validate(raw, len(labels), name)
    if player == "prior":
        scores = panel.fixed()
    elif player == "base":
        z = values[player]
        scores = (z[:, 0] - z[:, 1]).astype(np.float64)
    else:
        scores = task.policy(panel, values[player], values["base"])
    indices = panel.index[0, : len(row["chains"])]
    ratings = scores[indices]
    costs = q.a.joint(ratings, row["pairs"])
    winner = int(costs.argmax())
    removed, filled = api.exchange(row, winner)
    decision = dict(
        player=player,
        action=winner,
        remove=list(removed),
        fill=list(filled),
        ties=int((costs == costs.max()).sum()),
        score=float(costs[winner]),
        scores=ratings.tolist(),
    )
    if len(keys) == 4:
        residual = q.a.test_logits(values[keys[-1]], values["sectors"])
        logits = panel.adversary(residual)[0]
        decision["tester"] = dict(
            player=keys[-1], sector=int(logits.argmax()), logits=logits.tolist()
        )
    return dict(
        id=row["id"],
        parent=row["parent"],
        prompt=task.game.prompt.INSTRUCTION,
        labels=list(labels),
        chain_index=indices.tolist(),
        decision=decision,
    )


def dictionary(labels, values, pin):
    """The same code must point at the same float32 row for every submitted gear."""
    if (
        not isinstance(labels, list)
        or len(labels) != CODES
        or labels != sorted(set(labels))
        or api.fingerprint(labels) != pin
        or set(values) != set(q.READS)
    ):
        raise ValueError("Invalid chain dictionary")
    for tag in labels:
        task.game.prior(tag)
    for name, x in values.items():
        _validate(x, len(labels), name)
    return {name: i for i, name in enumerate(labels)}


def query(row, player, lookup, arrays):
    labels = task.catalog([row]).labels
    keys = names(player)
    if keys:
        unknown = [tag for tag in labels if tag not in lookup]
        if unknown:
            raise ValueError(
                f"{len(unknown)} unobserved codes. Use live inference for this inventory."
            )
        indices = np.array([lookup[tag] for tag in labels], dtype=np.int64)
        if (
            len(set(indices)) != len(indices)
            or min(indices) < 0
            or any(k not in arrays or len(arrays[k]) <= max(indices) for k in keys)
        ):
            raise ValueError("Missing code scores")
        values = {k: arrays[k][indices] for k in keys}
    else:
        values = {}
    return select(row, player, labels, values)


def check_action(answer, note, index, way):
    if (
        way not in q.WAYS
        or type(index) is not int
        or not 0 <= index < len(note["ids"])
        or note["ids"][index] != answer["id"]
    ):
        raise ValueError("Unknown test question")
    rec = note["answers"][way]
    result = answer["decision"]
    if rec["designers"][result["player"]][index] != result["action"]:
        raise ValueError("Different carbon exchange")
    keys = names(result["player"])
    if len(keys) == 4 and (
        result["tester"]["player"] != keys[-1]
        or rec["testers"][keys[-1]][index] != result["tester"]["sector"]
    ):
        raise ValueError("Different sector")
    return answer


def checked(folder, way, *, sha256=None):
    if way not in q.WAYS:
        raise ValueError("Expected shared or unshared readouts")
    args = (
        dict(sha256=sha256) if sha256 is not None else dict(index=Path("reports/experiments.json"))
    )
    stamp = integrity.verify(folder, **args)
    if stamp["experiment"] != integrity.BOUNDED_PLAYERS:
        raise ValueError("Wrong snapshot")
    labels = json.loads((folder / "codes.json").read_bytes())
    note = json.loads((folder / "choices.json").read_bytes())
    path = folder / "logits" / (way + ".safetensors")
    if (
        note["protocol"] != task.RULES
        or digest(path) != note["runs"]["first"]["files"][way]
        or path.stat().st_size > 3_000_000
    ):
        raise ValueError("Changed score matrix")
    values = load_file(path)
    return dictionary(labels, values, note["labels"]), values, note


def cached(row, player=DEFAULT, folder=SNAPSHOT, *, way="unshared", sha256=None):
    """No model framework. Reject uncovered codes instead of substituting another rating."""
    if player == "prior":
        return query(row, player, {}, {})
    lookup, values, _ = checked(folder, way, sha256=sha256)
    return query(row, player, lookup, values)


def inventories(directory=Path("reports")):
    """Recreate all 96 menus without opening the measured edits."""
    from atombench import interiors

    plan = directory / "new-wheels.json"
    header = read(plan, 100_000)
    if digest(plan) != interiors.PLAN or header["rules"] != task.RULES:
        raise ValueError("Unexpected gear plan")
    body = directory / "new-wheels.json.gz"
    if body.is_symlink() or not body.is_file() or body.stat().st_size > 2_000_000:
        raise ValueError("Unknown gear ledger")
    if digest(body) != "ac9b9655fba5b6aa11170b71a9875aa5a06f1a7be1a31bb729707e4f0a1d9139":
        raise ValueError("Different geometry archive")
    return interiors.inventory(header, body.read_bytes())


def replay(index, player=DEFAULT, *, way="unshared", directory=Path("reports"), sha256=None):
    """Reconstruct a submitted decision directly from two small public compressed files."""
    if way not in q.WAYS or type(index) is not int or not 0 <= index < N:
        raise ValueError("Expected one known question and one implementation")
    rows = inventories(directory)
    row = rows[index]
    if player == "prior":
        return query(row, player, {}, {})
    picks = directory / "bounded-choices.json"
    scores = directory / "bounded-scores.json.gz"
    note = read(picks, 2_000_000)
    if (
        (sha256 is not None and digest(picks) != sha256)
        or note["protocol"] != task.RULES
        or note["plan"] != digest(directory / "new-wheels.json")
        or note["ids"] != [r["id"] for r in rows]
        or scores.is_symlink()
        or not scores.is_file()
        or scores.stat().st_size > 24_000_000
        or digest(scores) != note["logits"]
    ):
        raise ValueError("Different submitted players or raw scores")
    full = task.catalog(rows)
    raw = json.loads(read(scores, 24_000_000, True))
    values = q.decode(raw[way], len(full.labels))
    lookup = dictionary(list(full.labels), values, note["labels"])
    return check_action(query(row, player, lookup, values), note, index, way)
