"""Replay a simultaneous 16-tooth move from the two public feedback layouts.

The 49 observations available to a designer are separate from the
angular tables used for scoring. Only the latter cover combined edits.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from functools import cached_property

import numpy as np

from . import combination_results as scores
from . import guide, tables
from . import pattern_tables as w
from .shim_results import rows
from .snapshot import Snapshot

act, q, c = scores.act, scores.q, scores.c
game, p = q.game, act.p
ROOT = tables.DEFAULT / "tooth-combinations"
REQUESTS = {"train": game.requests("train"), "test": q.TEST}
PHASES = {"train": 1, "test": 2}
SITES = {"train": game.SIZE["train"], "test": len(q.LOCATIONS)}
COUNTS = {name: w.COUNTS[name] for name in ("rotors", "edits", "layouts", "excluded", "targets")}
COUNTS.update(
    games={key: len(v) for key, v in REQUESTS.items()},
    panels={k: v * PHASES[k] * c.ANGLES for k, v in SITES.items()},
    decisions={key: len(p.PLAYERS) * act.N for key in q.ORDERS},
    outcomes=dict(test=len(scores.ALL) * act.N),
)


def evidence(root=ROOT, *, sha256=None):
    if sha256 is None:
        sha256 = guide.read()["editions"].get("tooth-combinations", {}).get("manifest")
    if type(sha256) is not str or not re.fullmatch("[a-f0-9]{64}", sha256):
        raise ValueError("Need a trusted Tooth Combinations manifest")
    db = Snapshot(root, sha256=sha256)
    if db.counts != COUNTS:
        raise ValueError("Wrong Tooth Combinations inventory")
    return db


def bands(part):
    if part == "test":
        return q.BANDS
    if part == "train":
        return game.BANDS["train"]
    raise ValueError("Unknown partition")


def request(part, index):
    bands(part)
    tasks = REQUESTS[part]
    return tasks[game.integer(index, len(tasks))]


def question(part, index, probe):
    task = request(part, index)
    if probe.phases != PHASES[part]:
        raise ValueError("Incorrect phase count")
    site, band = divmod(index, bands(part))
    return dict(
        id=index,
        site=site,
        band=band,
        span_mA=task.span,
        axial_mA=task.axial,
        register=task.register,
        loads=list(task.loads),
        **probe.pack(),
        **{order: q.prompt(task, probe, order) for order in q.ORDERS},
    )


def feedback(row, part):
    """Read only the draft, all single substitutions and their actual integer costs."""
    obj = q.Feedback.unpack({k: row[k] for k in ("draft", "phases", "costs")})
    if question(part, row["id"], obj) != row:
        raise ValueError("Changed placement, load or encoded feedback")
    return obj


def questions(db, part):
    bands(part)
    for i, row in zip(range(len(REQUESTS[part])), rows(db, "games", part), strict=True):
        if row["id"] != i:
            raise ValueError("Unexpected question order")
        yield feedback(row, part)


@dataclass(frozen=True)
class Phase:
    """256 half-grid samples. Test loads begin at 713, distinct from Whole Pattern."""

    sites: tuple
    ticks: np.ndarray

    def __post_init__(self):
        c.header(self.sites)
        count = sum(4 ** len(scope) for scope in self.sites)
        if self.ticks.shape != (count, 2 * (q.BANDS + 3)) or self.ticks.dtype != np.dtype("<i4"):
            raise ValueError("Unexpected ledger shape or type")
        c.valid(self.ticks)
        self.ticks.flags.writeable = False

    blocks = c.Panel.blocks
    sums = c.Panel.sums
    at = c.Panel.at
    pack = c.Panel.pack
    info = c.Panel.info


def phases(db, site, part="test"):
    phase_count = PHASES[part]
    loads = 2 * (bands(part) + 3)
    game.integer(site, SITES[part])
    for phase in range(phase_count):
        block = c.ANGLES * (site * phase_count + phase)
        parts = []
        scopes = []
        for batch in db.batches("panels", part, offset=block, take=c.ANGLES):
            if batch.schema.names != ["site", "phase", "angle", "teeth", "ticks"] or any(
                col.null_count for col in batch.columns
            ):
                raise ValueError("Missing panel data")
            s, k, angle, teeth, ticks = batch.columns
            n = len(s)
            if (
                not n
                or s.to_pylist() != [site] * n
                or k.to_pylist() != [phase] * n
                or angle.to_pylist() != list(range(len(scopes), len(scopes) + n))
            ):
                raise ValueError("Out-of-order phase or angle")
            current = [tuple(a) for a in teeth.to_pylist()]
            readings = ticks.flatten()
            if (
                str(readings.type) != "int32"
                or readings.null_count
                or np.diff(ticks.offsets.to_numpy()).tolist()
                != [loads * 4 ** len(t) for t in current]
            ):
                raise ValueError("Inconsistent angle measurements")
            scopes.extend(current)
            parts.append(readings.to_numpy().reshape(-1, loads))
        if len(scopes) != c.ANGLES:
            raise ValueError("Missing phase samples")
        ticks = np.concatenate(parts).astype("<i4", copy=False)
        if part == "train":
            yield c.Panel(part, tuple(scopes), ticks)
        else:
            yield Phase(tuple(scopes), ticks)


def verify(site, phase, source, item):
    raw = source.pack()
    expected = dict(index=2 * site + phase, sha256=hashlib.sha256(raw).hexdigest(), size=len(raw))
    if expected != item:
        raise ValueError("Changed test phase")
    return source.ticks.size


@dataclass(frozen=True)
class Match:
    part: str
    site: int
    readings: tuple
    blocked: frozenset
    prompts: tuple

    def __post_init__(self):
        m = bands(self.part)
        game.integer(self.site, SITES[self.part])
        n = PHASES[self.part]
        if (
            len(self.readings) != n
            or len(self.prompts) != m
            or any(v.phases != n for v in self.prompts)
        ):
            raise ValueError("Wrong number of phases or observations")
        if self.part == "train":
            u = self.readings[0]
            if not isinstance(u, c.Panel) or u.part != "train":
                raise ValueError("Wrong training loads")
        elif not all(isinstance(t, Phase) for t in self.readings):
            raise ValueError("Expected both phases of a test installation")
        if len({v.draft for v in self.prompts}) != 1 or self.blocked != game.balance(
            sorted(self.blocked)
        ):
            raise ValueError("Wrong drafts or installation limits")

    @classmethod
    def read(cls, db, part, site):
        n = bands(part)
        game.integer(site, SITES[part])
        start = n * site
        panels = tuple(phases(db, site, part))
        records = [
            item
            for batch in db.batches("games", part, offset=start, take=n)
            for item in batch.to_pylist()
        ]
        if [x["id"] for x in records] != list(range(start, start + n)):
            raise ValueError("Missing band or reordered observation")
        return cls(
            part, site, panels, w.exclusions(db), tuple(feedback(rec, part) for rec in records)
        )

    @cached_property
    def terms(self):
        x = sum(c.windows(u.sums()) for u in self.readings)
        x.flags.writeable = False
        return x

    def observe(self, band):
        j = game.integer(band, bands(self.part))
        return request(self.part, self.site * bands(self.part) + j), self.prompts[j]

    def verify(self):
        """Compare every visible substitution with the full physical payoff function."""
        for j, probe in enumerate(self.prompts):
            estimated = q.Feedback.measure(probe.draft, c.band(self.terms, j), len(self.readings))
            if estimated.pack() != probe.pack():
                raise ValueError("Different single-edit feedback")
        return len(self.prompts)

    def rotation(self, band, word):
        """Interleave both phases on test cases. Keep the eight loads in protocol order."""
        game.integer(band, bands(self.part))
        series = [c.band(u.at(word).T, band).T for u in self.readings]
        return np.stack(series, 1).reshape(-1, 8)

    def evaluate(self, band, word):
        _, obs = self.observe(band)
        ticks = self.rotation(band, word)
        if self.part == "test":
            return scores.measure(c.band(self.terms, band), obs, word, ticks, self.blocked)
        return c.per_load(ticks, game.read(word) in self.blocked)

    def play(self, band, word, tester):
        game.action(word, tester)
        task, obs = self.observe(band)
        result = self.evaluate(band, word)
        loss = result["cost"][tester] / obs.denom
        reward = loss / (c.SCALE / c.TICKS) ** 2
        return dict(
            load_pN_nm=task.loads[tester],
            illegal=result["illegal"],
            missed=result["missed"][tester],
            clipped=result["clipped"][tester],
            cost=loss,
            designer=-reward,
            tester=reward,
        )

    def all_costs(self, band, words):
        """Full integer costs, including the center-of-mass penalty, for all eight loads."""
        _, obs = self.observe(band)
        words = list(words)
        if not 1 <= len(words) <= 65536:
            raise ValueError("Use 1 to 65536 candidates")
        digits = np.stack([q.digits(word) for word in words])
        cost = q.observed(c.band(self.terms, band), digits)
        illegal = np.array([game.read(w) in self.blocked for w in words])
        return cost + illegal[:, None] * obs.fine


def choices(records, probes, order):
    if order not in q.ORDERS or len(probes) != act.N:
        raise ValueError("Unknown test or layout")
    raw = {key: [] for key in p.PLAYERS}
    decisions = {key: [] for key in p.PLAYERS}
    expected = ((i, key) for i in range(act.N) for key in p.PLAYERS)
    for row, (i, key) in zip(records, expected, strict=True):
        tester = key in p.a.TESTERS
        if (
            (row["id"], row["player"]) != (i, key)
            or (row["word"] is None) != tester
            or (row["load_index"] is None) == tester
        ):
            raise ValueError("Wrong submitted action")
        action = row["load_index"] if tester else row["word"]
        if tester:
            game.integer(action, 8)
        else:
            game.read(action)
        decisions[key].append(action)
        raw[key].append(row["logits"])
    picks, _ = act.decode(raw, probes, order)
    if decisions != {**picks["designs"], **picks["testers"]}:
        raise ValueError("Wrong physical word or adversary")
    return dict(order=order, picks=picks, questions=act.N), raw


def decoded(db, probes):
    return {order: choices(rows(db, "decisions", order), probes, order) for order in q.ORDERS}


def outcomes(records, probes, blocked):
    """Check every policy, including the optimum, and merge repeated physical actions."""
    if len(probes) != act.N:
        raise ValueError("Missing observations")
    stream = iter(records)
    for i, probe in enumerate(probes):
        selected, results = {}, {}
        best = None
        for name in scores.ALL:
            entry = next(stream, None)
            if entry is None or (entry["id"], entry["policy"]) != (i, name):
                raise ValueError("Missing policy or reordered trial")
            word = entry["word"]
            game.read(word)
            selected[name] = word
            value = {
                k: entry[k]
                for k in ("cost", "missed", "clipped", "illegal", "edits", "overlap", "interaction")
            }
            raw = entry["unclipped"]
            if len(raw) != 8 or any(
                v is not None and (type(v) is not str or not re.fullmatch("0|[1-9][0-9]{0,20}", v))
                for v in raw
            ):
                raise ValueError("Invalid raw squares")
            value["unclipped"] = [int(z) if z is not None else None for z in raw]
            if results.setdefault(word, value) != value:
                raise ValueError("Unequal cost of identical drawing")
            skipped = entry["skipped"]
            if name == scores.HINDSIGHT:
                best = dict(word=word, cost=sum(value["cost"]), skipped=skipped)
            elif skipped is not None:
                raise ValueError("Unexpected solver certificate")
        item = dict(id=i, selected=selected, results=results, hindsight=best)
        scores.check_row(item, probe, blocked)
        yield item
    if next(stream, None) is not None:
        raise ValueError("Unused scores")


def grades(db):
    """Rebuild scores from compact tables alone. The full audit also checks optimality."""
    probes = list(questions(db, "test"))
    plays = decoded(db, probes)
    trials = list(outcomes(rows(db, "outcomes", "test"), probes, w.exclusions(db)))
    rules = [{k: t["selected"][k] for k in q.ARMS} for t in trials]
    return scores.grade(trials, *act.entries(probes, rules, plays))
