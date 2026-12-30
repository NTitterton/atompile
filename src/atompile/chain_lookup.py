"""Look up independent GPT-OSS scores before choosing among physical carbon exchanges."""

from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file

from . import integrity
from . import single_choices as q
from .fetch import digest

task, api = q.task, q.api
DEFAULT = "guided-league-" + str(q.t.SEEDS[0])
SNAPSHOT = Path("artifacts/experiments/chain-players")


def names(player):
    if player not in q.DESIGNERS:
        raise ValueError("Choose a designer")
    if player == "prior":
        return ()
    if player == "base":
        return ("base",)
    branch, arm, seed = q.ROLES[player]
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
        q.check(raw, len(labels), name)
    if player == "prior":
        scores = panel.fixed()
    elif player == "base":
        z = values[player]
        scores = (z[:, 0] - z[:, 1]).astype(np.float64)
    else:
        scores = task.policy(panel, q.ROLES[player][0], values[player], values["base"])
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
        prompt=task.prompt.INSTRUCTION,
        labels=list(labels),
        chain_index=indices.tolist(),
        decision=decision,
    )


def dictionary(labels, values, pin):
    """The same code must point at the same float32 row for every submitted gear."""
    if (
        not isinstance(labels, list)
        or len(labels) != task.SHAPE["test"][2]
        or labels != sorted(set(labels))
        or api.fingerprint(labels) != pin
        or set(values) != set(q.READS)
    ):
        raise ValueError("Invalid chain dictionary")
    for tag in labels:
        task.prior(tag)
    for name, x in values.items():
        q.check(x, len(labels), name)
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
    if stamp["experiment"] != integrity.CHAIN_PLAYERS:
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


def cached(row, player=DEFAULT, folder=SNAPSHOT, *, way="shared", sha256=None):
    """No model framework. Reject uncovered codes instead of substituting another rating."""
    if player == "prior":
        return query(row, player, {}, {})
    lookup, values, _ = checked(folder, way, sha256=sha256)
    return query(row, player, lookup, values)


def read(path, limit, compressed=False):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > limit:
        raise ValueError("Missing or oversized file")
    if compressed:
        with gzip.open(path, "rb") as f:
            raw = f.read(limit + 1)
        if len(raw) > limit:
            raise ValueError("Oversized expansion")
        return raw
    return json.loads(path.read_bytes())


def inventories(directory=Path("reports")):
    """No forces, responses, tokenizers or model framework needed."""
    plan = directory / "exchange-parents.json"
    header = read(plan, 100_000)
    if (
        digest(plan) != "e7757a661b38f943ba8f8346dddd049f4fb3fcc25aa883c4aa7496d3da3ef8dd"
        or header["protocol"] != api.SPEC
    ):
        raise ValueError("Unexpected inventory")
    raw = read(directory / "exchange-parents.json.gz", 39_000_000, True)
    if len(raw) != header["uncompressed"] or hashlib.sha256(raw).hexdigest() != header["sha256"]:
        raise ValueError("Wrong inventory payload")
    data = json.loads(raw)
    rows = [r for r in data["test"] if r["pairs"]]
    if len(rows) != task.SHAPE["test"][0]:
        raise ValueError("Wrong game count")
    return rows


def replay(index, player=DEFAULT, *, way="shared", directory=Path("reports"), sha256=None):
    """Reconstruct a submitted decision directly from two small public compressed files."""
    if way not in q.WAYS or type(index) is not int or not 0 <= index < task.SHAPE["test"][0]:
        raise ValueError("Expected one known question and one implementation")
    rows = inventories(directory)
    row = rows[index]
    if player == "prior":
        return query(row, player, {}, {})
    picks = directory / "single-choices.json"
    scores = directory / "single-scores.json.gz"
    note = read(picks, 2_000_000)
    if (
        (sha256 is not None and digest(picks) != sha256)
        or note["protocol"] != task.RULES
        or note["inventory"] != digest(directory / "exchange-parents.json")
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
