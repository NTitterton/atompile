"""Play the Whole Pattern game directly from the portable measurement tables.

Each site occupies a single shard. An installation has fifteen or sixteen
overlapping bands. A game selects one band and an action selects one of the
eight signed loads in it. The sixteen cuts apply at every angle.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

import numpy as np

from . import guide, tables
from . import pattern_grids as grids
from . import pattern_results as results
from .shim_results import rows
from .snapshot import Snapshot

game, c, p = results.game, results.c, results.p
teacher = results.teacher
ROOT = tables.DEFAULT / "whole-pattern"
GAMES = {s: len(game.requests(s)) for s in game.PARTS}
COUNTS = dict(
    rotors=dict(geometry=3),
    edits=dict(geometry=224),
    layouts=dict(size=40, mixed=21),
    excluded=dict(geometry=17619),
    games=GAMES,
    panels={part: n * c.ANGLES for part, n in game.SIZE.items()},
    targets=dict(train=GAMES["train"]),
    decisions=dict(test=len(p.PLAYERS) * p.N),
    outcomes=dict(test=len(results.ROSTER) * p.N),
    checks=dict(test=len(grids.SITES) * len(grids.NAMES)),
)


def evidence(root=ROOT, *, sha256=None):
    if sha256 is None:
        sha256 = guide.read()["editions"].get("whole-pattern", {}).get("manifest")
    if not isinstance(sha256, str) or not re.fullmatch("[a-f0-9]{64}", sha256):
        raise ValueError("Need a trusted Whole Pattern manifest")
    db = Snapshot(root, sha256=sha256)
    if db.counts != COUNTS:
        raise ValueError("Unexpected Whole Pattern inventory")
    return db


def questions(part):
    for i, q in enumerate(game.requests(part)):
        site, band = divmod(i, game.BANDS[part])
        yield dict(
            id=i,
            site=site,
            band=band,
            span_mA=q.span,
            axial_mA=q.axial,
            register=q.register,
            phase_32=q.phase,
            loads=list(q.loads),
            prompt=game.prompt(q),
        )


def request(part, index):
    reqs = game.requests(part)
    return reqs[game.integer(index, len(reqs))]


def exclusions(db):
    return game.balance([item["code"] for item in rows(db, "excluded", "geometry")])


def panel(db, part, site):
    if part not in game.PARTS:
        raise ValueError("Unknown partition")
    game.integer(site, game.SIZE[part])
    pieces = []
    locations = []
    for batch in db.batches("panels", part, offset=site * c.ANGLES, take=c.ANGLES):
        if not batch.num_rows or any(col.null_count for col in batch.columns):
            raise ValueError("Missing torque data")
        s, theta, scope, ticks = batch.columns
        i = len(locations)
        if s.to_pylist() != [site] * len(s) or theta.to_pylist() != list(range(i, i + len(theta))):
            raise ValueError("Different table order")
        scopes = [tuple(q) for q in scope.to_pylist()]
        sizes = [4 ** len(u) * len(c.torques(part)) for u in scopes]
        numbers = ticks.flatten()
        if (
            numbers.null_count
            or np.diff(ticks.offsets.to_numpy()).tolist() != sizes
            or str(numbers.type) != "int32"
        ):
            raise ValueError("Unexpected angular readings")
        locations.extend(scopes)
        pieces.append(numbers.to_numpy().reshape(-1, len(c.torques(part))))
    if len(locations) != c.ANGLES:
        raise ValueError("Incomplete site")
    return c.Panel(part, tuple(locations), np.concatenate(pieces).astype("<i4", copy=False))


def verify(site, measurements, record):
    data = measurements.pack()
    observed = dict(
        site=site, sha256=hashlib.sha256(data).hexdigest(), bytes=len(data), **measurements.info()
    )
    if observed != record:
        raise ValueError("Different torque payload")
    return observed["readings"]


@dataclass(frozen=True)
class Match:
    """A single simultaneous move. The designer minimizes, the tester maximizes."""

    part: str
    site: int
    readings: c.Panel
    blocked: frozenset

    def __post_init__(self):
        if self.part not in game.PARTS or self.readings.part != self.part:
            raise ValueError("Wrong placement partition")
        game.integer(self.site, game.SIZE[self.part])
        if self.blocked != game.balance(sorted(self.blocked)):
            raise ValueError("Invalid exclusions")

    @classmethod
    def read(cls, db, part, site):
        return cls(part, site, panel(db, part, site), exclusions(db))

    def observe(self, band):
        k = game.integer(band, game.BANDS[self.part])
        return request(self.part, self.site * game.BANDS[self.part] + k)

    def evaluate(self, band, word):
        """All eight actions. Integer cost is summed over 256 angles in squared ticks."""
        self.observe(band)
        return c.at_band(self.readings, word, band, self.blocked)

    def play(self, band, word, tester):
        game.action(word, tester)
        obs = self.observe(band)
        out = self.evaluate(band, word)
        cost = out["cost"][tester] / c.DENOM
        return dict(
            load_pN_nm=obs.loads[tester],
            illegal=out["illegal"],
            clipped=out["clipped"][tester],
            missed=out["missed"][tester],
            cost=cost,
            designer=-cost / (c.SCALE / c.TICKS) ** 2,
            tester=cost / (c.SCALE / c.TICKS) ** 2,
        )

    def all_costs(self, band, words):
        """Vectorized costs for a population, including every imbalance penalty."""
        self.observe(band)
        words = list(words)
        if not words or len(words) > 65536:
            raise ValueError("Need a nonempty population of at most 65536")
        keys = [game.read(w) for w in words]
        indices = np.array([c.selected(w) for w in words])
        terms = c.band(c.windows(self.readings.sums()), band)
        losses = terms[:, np.arange(game.N)[None, :], indices].sum(2).T
        return losses + np.array([key in self.blocked for key in keys])[:, None] * (
            c.ANGLES * c.ILLEGAL**2
        )


def decoded(db):
    logits = {key: [] for key in p.PLAYERS}
    actions = {key: [] for key in p.PLAYERS}
    expected = ((i, name) for i in range(p.N) for name in p.PLAYERS)
    for row, (i, key) in zip(rows(db, "decisions", "test"), expected, strict=True):
        choice = row["load_index"] if key in p.a.TESTERS else row["word"]
        if (
            (row["id"], row["player"]) != (i, key)
            or (row["word"] is None) != (key in p.a.TESTERS)
            or (row["load_index"] is None) != (key in p.a.DESIGNERS)
        ):
            raise ValueError("Unexpected decision")
        if key in p.a.TESTERS:
            game.integer(choice, 8)
        else:
            game.read(choice)
        logits[key].append(row["logits"])
        actions[key].append(choice)
    picks, probs = p.decode(logits, p.N)
    if actions != {**picks["designs"], **picks["testers"]}:
        raise ValueError("Incorrect recovered actions")
    return logits, picks, probs


def outcomes(records):
    """Recover unique physical responses shared by multiple strategies."""
    stream = iter(records)
    for i in range(p.N):
        selected, measurements, optima = {}, {}, {}
        for name in results.ROSTER:
            item = next(stream, None)
            if item is None or (item["id"], item["policy"]) != (i, name):
                raise ValueError("Missing or reordered result")
            word = item["word"]
            game.read(word)
            selected[name] = word
            y = {k: item[k] for k in ("illegal", "missed", "clipped", "cost")}
            raw = item["unclipped"]
            if len(raw) != 8 or any(
                v is not None
                and (not isinstance(v, str) or not re.fullmatch(r"0|[1-9][0-9]{0,20}", v))
                for v in raw
            ):
                raise ValueError("Invalid unclipped sums")
            y["unclipped"] = [None if z is None else int(z) for z in raw]
            if measurements.setdefault(word, y) != y:
                raise ValueError("Different results for one drawing")
            k = item["skipped"]
            if name in teacher.AFTER:
                if type(k) is not int or not 0 <= k <= 17619:
                    raise ValueError("Missing optimizer certificate")
                optima[name] = dict(word=word, cost=sum(y["cost"]), skipped=k)
            elif k is not None:
                raise ValueError("Unexpected optimizer certificate")
        yield dict(id=i, selected=selected, results=measurements, hindsight=optima)
    if next(stream, None) is not None:
        raise ValueError("Unused scores")


def grades(db, picks, probabilities, controls):
    """Reconstruct the published grades from choices and observed costs."""
    designs = {**picks["designs"], **controls}
    if set(designs) != set(p.ALL):
        raise ValueError("Unexpected controls")
    data = list(outcomes(rows(db, "outcomes", "test")))
    return results.grade(data, designs, picks["testers"], probabilities)
