"""Use two reward tables for the same edits, and a separate blind set of decisions.

The game API is confined to practice. Only the selected test actions were
simulated, so a missing entry in the test measurements is an unknown outcome.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import five_brakes as prior
from . import reward_choices as ballot
from . import reward_results as tally

r, p, d = ballot.r, ballot.p, ballot.d
scores, joined = prior.scores, prior.joined
NAME = "reward-pairs"
DIRECTORY = joined.root(NAME)
SIZE = {"train": r.N, "test": r.M}
GRIDS = ("20fs", *r.STEPS)
UNIT = tally.CREDIT
BASES = ("coarse", "fine")
PLANS = dict(
    rules="rules-five-brake-design",
    encoding="rules-brake-players",
    service="rules-five-loads",
    limits="rules-cut-loads",
    recipe="tooth-recipe",
    protocol="rules-reward-steps",
    controls="brake-controls",
    plan="brake-drawings",
    training="brake-training",
    tasks="brake-tasks",
    parent="brake-fit",
    earlier="eight-moves",
    neighborhoods="eight-drawings",
    practice="reward-practice",
    fields="reward-fields",
    fit="reward-fit",
    questions="reward-questions",
    inputs="reward-tokens",
    answers="reward-choices",
    results="reward-results",
)


def sizes(n):
    if type(n) is not int or not r.M <= n <= r.M * len(r.METHODS):
        raise ValueError("Unexpected number of completed test wheels")
    return dict(
        rotors=dict(geometry=2),
        cuts=dict(geometry=1),
        starts=dict(settings=128),
        plans=dict(settings=len(PLANS)),
        questions=dict(SIZE),
        games=dict(train=r.N),
        coarse=dict(train=r.N * 16),
        trials=dict(train=2 * (r.N * 16 + 1), test=2 * (n + 1)),
        readouts=dict(test=r.M * len(ballot.PLAYERS)),
        moves=dict(test=r.M * len(r.METHODS)),
    )


def evidence(root=DIRECTORY, *, sha256=None):
    if sha256 is None:
        sha256 = joined.guide.read()["editions"].get(NAME, {}).get("manifest")
    if not joined.valid(sha256):
        raise ValueError("Supply a trusted Reward Pairs manifest")
    db = joined.Snapshot(root, sha256=sha256)
    n = db.counts.get("trials", {}).get("test", 0)
    if db.counts != sizes(n // 2 - 1):
        raise ValueError("Different game inventory")
    return db


def ident(split, i):
    if split not in SIZE or type(i) is not int or not 0 <= i < SIZE[split]:
        raise ValueError("Unknown reward question")
    return f"reward-{split}-{i:04d}"


def question(split, i, drawing, encoding):
    """Keep the exact GPT-OSS text separate from a plain-language task."""
    x, y = d.holes(drawing)
    text, markers = p.question(drawing, encoding)
    detail = "Evaluate the same 128 starts at 5 and 1.25 fs. A start has to pass all five brakes at both steps. Average its two credits, keeping failures at zero."
    if split == "train":
        detail = "Compare the original 20 fs credit with this alternative. " + detail
    return dict(
        id=ident(split, i),
        drawing=drawing,
        x=x,
        y=y,
        designer=prior.prompt.instructions(drawing) + " " + detail,
        prompt=text,
        markers=markers,
    )


def questions(db, split="test"):
    """Read the prompt table only, without consulting moves or measurements."""
    if split not in SIZE:
        raise ValueError("Choose train or test")
    for i, row in zip(range(SIZE[split]), joined.rows(db, "questions", split), strict=True):
        x, y = d.holes(row["drawing"])
        if (
            row["id"] != ident(split, i)
            or (row["x"], row["y"]) != (x, y)
            or any(not isinstance(row[k], str) or not row[k] for k in ("designer", "prompt"))
            or len(row["markers"]) != 16
            or len(set(row["markers"])) != 16
        ):
            raise ValueError("Different drawing or missing choices")
        yield row


def trials(db, split="test"):
    if split not in SIZE:
        raise ValueError("Choose train or test")
    previous = set()
    for row in joined.rows(db, "trials", split):
        entry = dict(row)
        step = entry.pop("step")
        key = entry["drawing"], step
        if step not in r.STEPS or key in previous:
            raise ValueError("Unexpected or duplicate resolution")
        previous.add(key)
        yield (*key, prior.recover(entry))


def payoff(i, form, screen, fine):
    words = d.choices(form)
    joint = []
    counts = []
    for word in words:
        first, second = [scores.Result.unpack(fine[word][k]) for k in r.STEPS]
        joint.append(r.joint(first, second).tolist())
        counts.append((first.robust & second.robust).bit_count())
    return dict(
        id=ident("train", i),
        drawing=form,
        coarse=[[2 * v for v in screen[w].totals()] for w in words],
        fine=joint,
        coarse_passed=[screen[w].robust.bit_count() for w in words],
        fine_passed=counts,
    )


@dataclass(frozen=True)
class Game:
    """All 16 actions and all 16 inspected openings share a common denominator."""

    id: str
    drawing: str
    coarse: tuple
    fine: tuple
    coarse_passed: tuple
    fine_passed: tuple

    def __post_init__(self):
        d.holes(self.drawing)
        for key in BASES:
            table = getattr(self, key)
            counts = getattr(self, key + "_passed")
            if (
                type(table) is not tuple
                or type(counts) is not tuple
                or len(table) != 16
                or len(counts) != 16
            ):
                raise ValueError("Require all edits at both resolutions")
            for row, n in zip(table, counts, strict=True):
                if (
                    type(row) is not tuple
                    or len(row) != 16
                    or type(n) is not int
                    or not 0 <= n <= 128
                    or any(
                        type(v) is not int or not 0 <= v <= r.SCALE or key == "coarse" and v % 2
                        for v in row
                    )
                    or sum((v + 2 * d.SCALE - 1) // (2 * d.SCALE) for v in row) > n
                ):
                    raise ValueError("Impossible start or opening score")

    def play(self, code, opening):
        if code not in d.ACTIONS or type(opening) is not int or not 0 <= opening < 16:
            raise ValueError("Choose two digits and one opening")
        index = d.ACTIONS.index(code)
        answer = dict(id=self.id, word=d.complete(self.drawing, code), opening=opening)
        for key in BASES:
            table = getattr(self, key)
            row = table[index]
            best = max(choice[opening] for choice in table)
            total = sum(row)
            answer[key] = dict(
                score=total / UNIT,
                credit=total,
                robust=getattr(self, key + "_passed")[index],
                rank=1 + sum(sum(v) > total for v in table),
                payoff=row[opening] / r.SCALE,
                regret=(best - row[opening]) / r.SCALE,
            )
        return answer


def game(row):
    return Game(
        row["id"],
        row["drawing"],
        *(tuple(tuple(v) for v in row[k]) for k in BASES),
        *(tuple(row[k + "_passed"]) for k in BASES),
    )


def games(db):
    """Yield the paired training games. The test table is incomplete by design."""
    for i, row in zip(range(r.N), joined.rows(db, "games", "train"), strict=True):
        if row["id"] != ident("train", i):
            raise ValueError("Mismatched training question")
        yield game(row)


def readout(split, scores_by_player):
    if split != "test":
        raise ValueError("Only the new decisions have readouts")
    n = SIZE[split]
    if set(scores_by_player) != set(ballot.PLAYERS) or any(
        v.shape != (n, 32)
        or v.dtype != np.float32
        or not np.isfinite(v).all()
        or np.max(np.abs(v)) > 1e4
        for v in scores_by_player.values()
    ):
        raise ValueError("Expected 16 digit pairs per model per drawing")
    for i in range(n):
        for k in ballot.PLAYERS:
            yield dict(id=ident(split, i), player=k, logits=scores_by_player[k][i].tolist())


def recover_readout(db, split):
    if split != "test":
        raise ValueError("No paired readouts on this split")
    out = {k: np.empty((SIZE[split], 32), np.float32) for k in ballot.PLAYERS}
    expected = ((ident(split, i), i, k) for i in range(SIZE[split]) for k in ballot.PLAYERS)
    for (key, i, k), row in zip(expected, joined.rows(db, "readouts", split), strict=True):
        data = row["logits"]
        if (
            row["player"] != k
            or row["id"] != key
            or type(data) is not list
            or len(data) != 32
            or any(type(v) is not float or not -1e4 <= v <= 1e4 for v in data)
        ):
            raise ValueError("Wrong model, digit order or number of scores")
        out[k][i] = data
        if data != out[k][i].tolist():
            raise ValueError("Readouts are not exact binary32")
    return out


def moves(doc):
    for i in range(r.M):
        for key in r.METHODS:
            code = doc["choices"][key][i]
            dist = doc["policies"][key][i] if key in ballot.MODEL else []
            if (
                code not in d.ACTIONS
                or key in ballot.MODEL
                and (
                    len(dist) != 16
                    or any(type(v) is not int or not 0 <= v <= p.SCALE for v in dist)
                    or abs(sum(dist) - p.SCALE) > 8
                    or d.ACTIONS[dist.index(max(dist))] != code
                )
            ):
                raise ValueError("Inconsistent policy")
            yield dict(id=ident("test", i), player=key, answer=code, probabilities=dist)


def replay(db):
    """Reconstruct both training tables and the held-out comparisons on the CPU."""
    from . import reward_replay

    return reward_replay.run(db)
