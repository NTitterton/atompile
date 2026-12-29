"""Play a single carbon exchange and regrade both presentations from portable tables."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass

import numpy as np

from . import exchange_prompt as prompts
from . import exchange_results as results
from . import guide, sector_tables, tables
from .shim_results import rows
from .snapshot import Snapshot

c = results.choices
api, t, strategy = c.api, c.t, c.a
NAME = "open-exchange"
DIRECTORY = tables.DEFAULT / NAME
SIZES = {"train": 996, "test": 440}
COUNTS = dict(
    rotors=dict(geometry=3),
    games=SIZES,
    measurements=SIZES,
    coefficients=dict(train=1),
    decisions=dict(test=SIZES["test"]),
)
FIELDS = ("sign", "sites", "azimuth_deg", "radius_dA", "z_dA", "estimate_ppm")
LINEUP = (
    *((v, k) for v in t.VIEWS for k in c.PLAYERS),
    *(("rule", k) for k in t.CONTROLS),
)


def evidence(source=DIRECTORY, *, sha256=None):
    if sha256 is None:
        sha256 = guide.read()["editions"].get(NAME, {}).get("manifest")
    if not isinstance(sha256, str) or not re.fullmatch("[0-9a-f]{64}", sha256):
        raise ValueError("Expected a trusted Open Exchange digest")
    db = Snapshot(source, sha256=sha256)
    if db.counts != COUNTS:
        raise ValueError("Unexpected exchange inventory")
    return db


def inventory(row):
    """Decode the six fields for each chain, with no measurement lookup."""
    if any(set(ch) != set(FIELDS) for ch in row["chains"]):
        raise ValueError("Wrong chain fields")
    data = dict(
        id=row["id"],
        parent=row["carbon_sha256"],
        screen=row["screen"],
        pairs=row["pairs"],
        chains=[[ch[k] for k in FIELDS] for ch in row["chains"]],
    )
    api.check(data)
    return data


def validate(row, split):
    if split not in SIZES or row["split"] != split:
        raise ValueError("Invalid exchange split")
    r = inventory(row)
    uid = row["id"]
    branch, seed = row["branch"], row["seed"]
    if split == "test":
        if (
            branch not in results.ARMS
            or seed not in sector_tables.sector_results.ORIGINS
            or not re.fullmatch(rf"{branch}\.{seed}\.\d{{4}}", uid)
        ):
            raise ValueError("Unknown evaluation origin")
    elif (
        branch not in ("grid", "graph-regular", "graph-varied", "spring-regular", "spring-varied")
        or seed != (None if branch == "grid" else 240317)
        or not re.fullmatch(r"opening\.\d{4}", uid)
    ):
        raise ValueError("Unknown training origin")
    deleted = set(sector_tables.apply(row))
    for sign, path, *_ in r["chains"]:
        sites = set(path)
        if max(sites) >= 11274 or (
            not sites.isdisjoint(deleted) if sign < 0 else not sites.issubset(deleted)
        ):
            raise ValueError("Chain disagrees with present carbon sites")
    if (
        row["available"] != len(r["screen"])
        or row["moves"] != len(r["pairs"])
        or type(row["pair_mDa"]) is not int
        or row["pair_mDa"] <= 0
        or len(row["counts"]) != 3
        or not all(type(i) is int and i > 0 for i in row["counts"])
    ):
        raise ValueError("Invalid counts")
    for view in t.VIEWS:
        request = "".join(prompts.prompt(r, view)) if r["pairs"] else None
        if row[view] != request:
            raise ValueError("Unexpected request")
    return r


def games(db, split):
    """Yield all drawings including those with no legal trade, in receipt order."""
    if split not in SIZES:
        raise ValueError("Unknown split")
    seen, ids = set(), set()
    for row in rows(db, "games", split):
        r = validate(row, split)
        if r["id"] in ids or r["parent"] in seen:
            raise ValueError("Duplicate drawing or name")
        ids.add(r["id"])
        seen.add(r["parent"])
        yield row
    if len(seen) != SIZES[split]:
        raise ValueError("Missing drawings")


class Stock(sector_tables.Stock):
    def rebuild(self, row, number=None):
        """Build both the edited body and its hydrogen caps on the shared lattice."""
        ids = sector_tables.apply(row)
        if number is not None:
            ids = api.edit(inventory(row), number, ids)
        body = dict(row, body_carbons=ids, carbon_sha256=sector_tables.gb.cuts.stamp(ids))
        return super().rebuild(body)


def response(row, record):
    """Check the exact gain bytes and the correspondence between load and drawing."""
    n = len(row["pairs"])
    if row["id"] != record["id"] or record["parent"] != row["carbon_sha256"]:
        raise ValueError("Mismatched parent")
    raw = record["details_json"]
    if not n:
        if raw is not None or record["gains_ppm"] != []:
            raise ValueError("Unexpected measurements on an empty menu")
        return None, None
    gains = t.validate(record["gains_ppm"], n)
    meta = json.loads(raw)
    if (
        api.canonical(meta).decode() != raw
        or meta["moves"] != n
        or meta["id"] != row["id"]
        or meta["parent"] != record["parent"]
        or meta["raw"] != hashlib.sha256(gains.astype("<i8", copy=False).tobytes()).hexdigest()
        or [i for i, _ in meta["failed"]] != np.flatnonzero(gains[:, 0] == t.FAILED).tolist()
    ):
        raise ValueError("Damaged responses")
    return meta, gains


@dataclass(frozen=True, eq=False, repr=False)
class Game:
    """One simultaneous design and attack. Indices always refer to physical pairs."""

    _row: bytes
    gains: np.ndarray

    def __init__(self, row, gains):
        api.check(row)
        x = t.validate(gains, len(row["pairs"]))
        frozen = np.frombuffer(x.tobytes(), dtype=x.dtype).reshape(x.shape)
        object.__setattr__(self, "_row", api.canonical(row))
        object.__setattr__(self, "gains", frozen)

    @property
    def row(self):
        """Return a fresh inventory so edits cannot detach labels from physical trades."""
        return json.loads(self._row)

    def request(self, view="original"):
        """Return text and the indices of allowed endpoints in presentation order."""
        row = self.row
        text = "".join(prompts.prompt(row, view))
        n = len(row["chains"])
        pairs = np.asarray(row["pairs"], dtype=np.int64)
        if view == "reverse":
            pairs = (n - 1) - pairs
        return text, pairs

    def select(self, scores, view="original"):
        """Map a vector of presented chain scores to the best legal physical move."""
        x = np.asarray(scores)
        row = self.row
        if x.dtype.kind not in "fiu" or x.shape != (len(row["chains"]),) or view not in t.VIEWS:
            raise ValueError("Wrong scores or presentation")
        return int(strategy.joint(x, row["pairs"], view == "reverse").argmax())

    def play(self, move, sector, *, shifted=False):
        """Apply the same move at either grid origin. Include failed solves in play."""
        row = self.row
        remove, fill = api.exchange(row, move)
        if type(sector) is not int or not 0 <= sector < 8 or type(shifted) is not bool:
            raise ValueError("Expected a sector from 0 through 7 and a grid choice")
        v = self.gains[move, 8:] if shifted else self.gains[move, :8]
        s = t.bounded(v)
        reward = float((s[sector] + s.min()) / 2)
        return dict(
            id=row["id"],
            move=move,
            remove=remove,
            fill=fill,
            sector=sector,
            shifted=shifted,
            designer=reward,
            tester=-reward,
            minimum=float(s.min()),
            gains_ppm=v.tolist(),
            passed=bool(v.min() >= 2000),
            failed=bool(v[0] == t.FAILED),
        )


def measured(db, split):
    """Read one complete split. Each unmatched or extra outcome is an error."""
    for row, values in zip(games(db, split), rows(db, "measurements", split), strict=True):
        meta, gains = response(row, values)
        yield row, meta, gains


def training(source=DIRECTORY, *, sha256=None):
    """Read only games/train and measurements/train, skipping empty games."""
    db = evidence(source, sha256=sha256)
    for row, _, gains in measured(db, "train"):
        if gains is not None:
            yield Game(inventory(row), gains)


def coefficients(db):
    (weights,) = rows(db, "coefficients", "train")
    if set(weights) != {"intercept", "center", "scale", "slopes"} or not np.isfinite(
        weights["intercept"]
    ):
        raise ValueError("Unexpected linear predictor")
    for k in ("center", "scale", "slopes"):
        x = np.asarray(weights[k])
        if x.shape != (18,) or not np.isfinite(x).all() or (k == "scale" and (x <= 0).any()):
            raise ValueError("Invalid linear parameters")
    return weights


def recover(parents, records, weights):
    """Check the complete deterministic roster and rederive its decisions from scores."""
    raw = {view: {name: [] for name in c.PLAYERS} for view in t.VIEWS}
    picks = {key: [] for key in LINEUP}
    cases = []
    for row, chunk in zip(parents, records, strict=True):
        if chunk["id"] != row["id"]:
            raise ValueError("Different decision order")
        r = inventory(row)
        if not r["pairs"]:
            if chunk["submissions"] != []:
                raise ValueError("Choice on empty game")
            continue
        cases.append((row, r))
        for (view, name), answer in zip(LINEUP, chunk["submissions"], strict=True):
            move = answer["action"]
            values = answer["scores"]
            if (
                (answer["view"], answer["player"]) != (view, name)
                or type(move) is not int
                or (view == "rule" and values is not None)
            ):
                raise ValueError("Unexpected submitted choice")
            picks[view, name].append(move)
            if view != "rule":
                raw[view][name].append(values)
    inventories = [r for _, r in cases]
    rules = [strategy.recommend(r, weights) for r in inventories]
    controls = {k: [m[k] for m in rules] for k in t.CONTROLS}
    note, attacks = c.commit(raw, inventories, controls)
    expected = note["answers"]
    for (view, name), seq in picks.items():
        role = "testers" if name in t.TESTERS else "designers"
        design = controls if view == "rule" else expected[view][role]
        if design[name] != seq:
            raise ValueError("Saved decision differs from recorded scores or control")
    return (
        cases,
        dict(
            linear=weights, ids=[r["id"] for r in inventories], payload=api.fingerprint(raw), **note
        ),
        raw,
        attacks,
    )


def grade(db):
    """Regrade without the training split, original code checkout or model weights."""
    parents = []
    gains = []
    for row, _, x in measured(db, "test"):
        parents.append(row)
        if x is not None:
            gains.append(x)
    cases, note, _, attacks = recover(parents, rows(db, "decisions", "test"), coefficients(db))
    return results.report(cases, gains, parents, note["answers"], attacks)
