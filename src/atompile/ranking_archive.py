"""A complete training and transfer exercise from the Edit Ranking tables alone."""

from __future__ import annotations

import re

import numpy as np

from . import guide, tables
from . import ranking_choices as c
from . import ranking_results as results
from . import sector_tables as st
from .shim_results import rows
from .snapshot import Snapshot

g = c.game
Stock = st.Stock
DIRECTORY = tables.DEFAULT / "edit-ranking"
STAGES = {"train": 996, "test": 335}
LINEUP = (
    *((view, player) for view in c.VIEWS for player in c.PLAYERS),
    *(("rule", name) for name in c.RULES),
)
COUNTS = dict(
    rotors=dict(geometry=3),
    games=STAGES,
    measurements={k: 7 * v for k, v in STAGES.items()},
    decisions=dict(test=len(LINEUP) * STAGES["test"]),
    coefficients=dict(train=2),
)


def evidence(source=DIRECTORY, *, sha256=None):
    if sha256 is None:
        sha256 = guide.read()["editions"].get("edit-ranking", {}).get("manifest")
    if not isinstance(sha256, str) or not re.fullmatch("[0-9a-f]{64}", sha256):
        raise ValueError("Expected a trusted Edit Ranking manifest digest")
    db = Snapshot(source, sha256=sha256)
    if db.counts != COUNTS:
        raise ValueError("Unexpected ranking inventory")
    return db


def validate(row, split):
    """Check both numerical order and the labels in original physical order."""
    if split not in STAGES or row["split"] != split:
        raise ValueError("Unexpected split")
    if split == "train":
        obs, bits = st.validate({**row, "relabelled": None}, split)
    else:
        if (
            row["branch"] not in results.BRANCHES
            or row["seed"] not in results.a.ORIGINS
            or not re.fullmatch(r"(?:once|refresh)\.\d{6}\.\d{4}", row["id"])
            or not row["id"].startswith(f"{row['branch']}.{row['seed']}.")
            or sum(q["ranked"] for q in row["options"]) != 3
            or len({q["carbon_sha256"] for q in row["options"]}) != 6
        ):
            raise ValueError("Unexpected lighter search")
        obs = g.observe(row)
        bits = g.outcomes(row["stiffness_A2"])
        if (
            row["prompt"] != g.prompt(obs)
            or row["passed"] != bits.tolist()
            or row["score"] != g.score(bits).tolist()
        ):
            raise ValueError("Changed responses or prompt")
        for letter in g.LETTERS:
            st.apply(row, letter)
    if row["order"] != c.rank.ordering(obs) or any(
        row[v] != c.rank.questions(obs, v) for v in c.rank.VIEWS
    ):
        raise ValueError("Different individual requests")
    return obs, bits


def games(db, split):
    if split not in STAGES:
        raise ValueError("Unknown split")
    seen = set()
    occupied = set()
    for row in rows(db, "games", split):
        validate(row, split)
        if row["id"] in seen:
            raise ValueError("Duplicate ranking group")
        seen.add(row["id"])
        menu = {row["carbon_sha256"], *(m["carbon_sha256"] for m in row["options"])}
        if (
            len(menu) != 7
            or (split == "test" and menu & occupied)
            or row["carbon_sha256"] in occupied
        ):
            raise ValueError("Unexpected drawing reuse")
        occupied.update(menu)
        yield row
    if len(seen) != STAGES[split]:
        raise ValueError("Missing games")


def training(source=DIRECTORY, *, sha256=None):
    """Yield only the training games. No evaluation fields are needed for a fit."""
    yield from games(evidence(source, sha256=sha256), "train")


def prompts(row, view):
    """The prompt sequence and the physical index corresponding to each reply."""
    if view not in c.rank.VIEWS:
        raise ValueError("Expected plain or ranked")
    validate(row, row["split"])
    return tuple(zip(row[view], row["order"], strict=True))


def read_coefficients(db, training_rows=None):
    records = list(rows(db, "coefficients", "train"))
    if [q["method"] for q in records] != ["ridge", "ordinal"]:
        raise ValueError("Expected two regression controls")
    weights = {q["method"]: q["weights"] for q in records}
    for key, n in (("ridge", 26), ("ordinal", 34)):
        x = np.asarray(weights[key])
        if x.dtype.kind != "f" or x.shape != (n,) or not np.isfinite(x).all():
            raise ValueError("Unexpected regression size or values")
    if training_rows is not None:
        obs = [g.observe(q) for q in training_rows]
        bits = [q["passed"] for q in training_rows]
        for method, cls in (("ridge", g.Rules), ("ordinal", c.rank.Ordinal)):
            if not np.allclose(cls(obs, bits).weights, weights[method], rtol=0, atol=1e-10):
                raise ValueError("Could not recover the regression fit")
    return weights


def dimensions(view, name):
    if view not in c.VIEWS or name not in c.PLAYERS:
        raise ValueError("Unknown role")
    n = 8 if name in c.TESTERS else 6
    if view == "original":
        return (14 if name == "base" else n,)
    return 6, 10 if name == "base" else 8 if name in c.TESTERS else 2


def decision(row, menu, view, key):
    if (row["id"], row["view"], row["player"]) != (menu["id"], view, key):
        raise ValueError("Different player order")
    alphabet = g.SECTORS if key in c.TESTERS else g.LETTERS
    i = g.integer(row["physical"], 0, len(alphabet) - 1)
    if row["symbol"] != alphabet[i] or row["carbon_sha256"] != (
        None if key in c.TESTERS else menu["options"][i]["carbon_sha256"]
    ):
        raise ValueError("Different action")
    values = row["logits"]
    if view == "rule":
        if key not in c.RULES or values is not None:
            raise ValueError("Unexpected rule input")
        return i, None
    shape = dimensions(view, key)
    flat = c.values(values, (int(np.prod(shape)),))
    return i, flat.reshape(shape).tolist()


def decisions(menus, records, weights):
    """Recover raw logits, estimates, actions and all relabelling checks."""
    observed = [g.observe(q) for q in menus]
    answers = {view: {p: [] for p in c.PLAYERS} for view in c.VIEWS}
    data = {view: {p: [] for p in c.PLAYERS} for view in c.VIEWS}
    rules = {p: [] for p in c.RULES}
    it = iter(records)
    for menu in menus:
        for view, name in LINEUP:
            row = next(it, None)
            if row is None:
                raise ValueError("Missing decision")
            i, raw = decision(row, menu, view, name)
            if view == "rule":
                rules[name].append(i)
            else:
                answers[view][name].append(i)
                data[view][name].append(raw)
    if next(it, None) is not None or rules != c.controls(observed, weights):
        raise ValueError("Extra decision or different controls")
    views = {v: c.describe(v, observed, data[v]) for v in c.VIEWS}
    if any(views[v]["choices"] != answers[v] for v in c.VIEWS):
        raise ValueError("Actions disagree with logits")
    duplicates = {v: c.duplicates(observed, v) for v in c.VIEWS}
    return dict(views=views, controls=rules, duplicates=duplicates), data


def grade(db):
    menus = list(games(db, "test"))
    coefficients = read_coefficients(db)
    doc, data = decisions(menus, rows(db, "decisions", "test"), coefficients)
    return results.grades(menus, [r["stiffness_A2"] for r in menus], coefficients, doc, data)
