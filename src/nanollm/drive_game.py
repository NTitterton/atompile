"""A portable two-player moving gear environment using only the Python standard library.

Run from a checkout with python3 src/nanollm/drive_game.py. Source tables are
discrete measurements. The prompt and budget restrict what each player can see.
Never give the policy the entire record, which includes counterfactual outcomes.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import random
import statistics
from dataclasses import dataclass
from pathlib import Path

FORMAT = "atompile-drive-v1"
PREVIEW = Path("examples/drive/preview.json.gz")
POLICIES = PREVIEW.with_name("policies.json")
MODELS = ("pretrained", "supervised", "self_play", "editor", "self_play_revised")
ACTIONS = tuple(f"{i}{j}{k}" for i in range(5) for j in range(5) for k in range(3))
SPLITS = ("train", "play", "validation", "test")
STATES = ("completed", "slipped", "collision", "unseated", "blocked", "unresolved")


@dataclass(frozen=True)
class Attempt:
    code: str
    robust: float
    nominal: float
    passed: int
    spacing: float
    axial: float
    failure: str
    peak_nn: float | None
    min_ratio: float | None
    nominal_pass: bool
    line: str

    def __post_init__(self):
        if (
            self.code not in ACTIONS
            or self.failure not in STATES
            or type(self.passed) is not int
            or not 0 <= self.passed <= 36
            or type(self.nominal_pass) is not bool
            or self.passed == 36
            and not self.nominal_pass
            or self.passed == 0
            and self.nominal_pass
            or not all(
                math.isfinite(v) and abs(v) <= 1.0000001 for v in (self.robust, self.nominal)
            )
            or not all(math.isfinite(v) and abs(v) <= 2.0000001 for v in (self.spacing, self.axial))
            or any(
                v is not None and (not math.isfinite(v) or v < 0)
                for v in (self.peak_nn, self.min_ratio)
            )
            or not self.line.startswith(self.code + " ")
            or "\n" in self.line
        ):
            raise ValueError("Invalid precomputed gear measurement")


@dataclass(frozen=True)
class Observation:
    id: str
    prompt: str
    legal: tuple[str, ...]
    history: tuple[Attempt, ...]
    remaining: int

    @property
    def done(self):
        return self.remaining == 0

    @property
    def best(self):
        return max(self.history, key=lambda x: x.robust, default=None)

    def sample(self, rng):
        if self.done:
            raise RuntimeError("No more proposals")
        return rng.choice(self.legal)


@dataclass(frozen=True)
class Record:
    id: str
    role: str
    mesh: str
    prompt: str
    instructions: str
    finish: str
    table: tuple[Attempt, ...]


def parse(doc):
    """Validate even unselected rows. Disjointness is measured by mesh family."""
    if (
        doc["format"] != FORMAT
        or doc["menu"] != list(ACTIONS)
        or doc["columns"] != list(Attempt.__annotations__)[1:]
        or set(doc["rows"]) != set(SPLITS)
    ):
        raise ValueError("Invalid drive export")
    seen = set()
    families = {}
    result = {}
    for role in SPLITS:
        records = []
        split = "train" if role == "play" else role
        for row in doc["rows"][role]:
            fingerprint = hashlib.sha256(row["prompt"].encode()).hexdigest()
            if (
                fingerprint != row["id"]
                or fingerprint in seen
                or not row["prompt"].startswith("Drive " + row["mesh"] + ". ")
                or families.setdefault(row["mesh"], split) != split
                or len(row["table"]) != len(ACTIONS)
            ):
                raise ValueError("Changed drive request, duplicate or leaking split")
            seen.add(fingerprint)
            table = tuple(
                Attempt(code, *values) for code, values in zip(ACTIONS, row["table"], strict=True)
            )
            records.append(
                Record(
                    fingerprint,
                    role,
                    row["mesh"],
                    row["prompt"],
                    doc["instructions"],
                    doc["finish"],
                    table,
                )
            )
        if not records:
            raise ValueError("Empty split")
        result[role] = tuple(records)
    return result


def load(path=PREVIEW, *, sha256=None):
    if sha256:
        with Path(path).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != sha256:
                raise ValueError("Drive file does not match the expected hash")
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return parse(json.load(stream))


def reward(a, b):
    """The same signed-margin payoff as the placement league."""
    difference = a - b
    if difference == 0:
        return 0.0
    return math.copysign(0.5, difference) + 0.5 * math.tanh(3 * difference)


class DriveDuel:
    """Simultaneous proposals and final zero-sum reward for the best measured design.

    Set share_opening to a valid three-digit move to start after a common trial.
    That first trial counts for both players and consumes one of their five calls.
    """

    def __init__(self, budget=5):
        if type(budget) is not int or not 1 <= budget <= 5:
            raise ValueError("Select one through five trials")
        self.budget = budget
        self._record = None
        self._views = None

    def reset(self, record, *, share_opening=None):
        if not isinstance(record, Record):
            raise TypeError("Supply one measured drive record")
        if share_opening is not None and (share_opening not in ACTIONS or self.budget == 1):
            raise ValueError("Shared opening requires a legal move and at least two calls")
        self._record = record
        initial = () if share_opening is None else (record.table[ACTIONS.index(share_opening)],)
        self._views = (self._observe(initial), self._observe(initial))
        return self._views

    def _observe(self, history):
        row = self._record
        remaining = self.budget - len(history)
        tried = {entry.code for entry in history}
        prompt = row.prompt
        if history and remaining:
            prompt = "\n".join([prompt, row.instructions, *(r.line for r in history), row.finish])
        choices = tuple(a for a in ACTIONS if a not in tried) if remaining else ()
        return Observation(row.id, prompt if remaining else "", choices, history, remaining)

    def step(self, left, right):
        if self._views is None or self._views[0].done:
            raise RuntimeError("Call reset before proposing more designs")
        moves = (left, right)
        if any(move not in view.legal for move, view in zip(moves, self._views, strict=True)):
            raise ValueError("Both players must submit an unused legal code")
        self._views = tuple(
            self._observe((*view.history, self._record.table[ACTIONS.index(code)]))
            for code, view in zip(moves, self._views, strict=True)
        )
        a, b = self._views
        score = reward(a.best.robust, b.best.robust) if a.done else 0.0
        return self._views, (score, -score), a.done


def compare(rows, left, right, *, budget=5):
    """Give each callable its own immutable observations, never the simulator table."""
    game = DriveDuel(budget)
    results = []
    for record in rows:
        a, b = game.reset(record)
        while not a.done:
            (a, b), scores, _ = game.step(left(a), right(b))
        results.append(
            dict(id=record.id, mesh=record.mesh, left=a.best, right=b.best, reward=scores[0])
        )
    return results


def recorded(name, path=POLICIES):
    """A fixed opponent from the matched placement study, valid on the 72 test cases."""
    data = json.loads(Path(path).read_bytes())
    if name not in MODELS or data["format"] != FORMAT or len(data["proposals"]) != 72:
        raise ValueError("Unknown opponent or wrong test panel")

    def replay(view):
        if view.id not in data["proposals"]:
            raise ValueError("No recorded policy for that request")
        sequence = data["proposals"][view.id][name]
        n = len(view.history)
        if (
            view.done
            or sequence[:n] != [entry.code for entry in view.history]
            or len(sequence) != 5
            or len(set(sequence)) != 5
            or not set(sequence) <= set(ACTIONS)
        ):
            raise ValueError("This history does not match the recorded actions")
        return sequence[n]

    return replay


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("file", type=Path, nargs="?", default=PREVIEW)
    p.add_argument("--split", choices=SPLITS, default="train")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--budget", type=int, choices=range(1, 6), default=5)
    p.add_argument("--sha256")
    p.add_argument("--left", choices=("sweep", "random", *MODELS), default="sweep")
    p.add_argument("--right", choices=("sweep", "random", *MODELS), default="random")
    a = p.parse_args()
    if a.left in MODELS or a.right in MODELS:
        expected = json.loads(POLICIES.read_bytes())["preview"]
        if a.split != "test" or a.sha256 and a.sha256 != expected:
            p.error("Recorded policies require the preview dataset and --split test")
        a.sha256 = expected
    rows = load(a.file, sha256=a.sha256)[a.split]

    # A fixed axial and angular register, traversing the grid from center out.
    def fixed(obs):
        return ("220", "320", "120", "420", "020")[len(obs.history)]

    def policy(name, offset):
        if name == "sweep":
            return fixed
        if name == "random":
            rng = random.Random(a.seed + offset)
            return lambda obs: obs.sample(rng)
        return recorded(name)

    records = compare(
        rows, policy(a.left, int(a.left == a.right)), policy(a.right, 0), budget=a.budget
    )
    print(a.split, len(records), "requests,", a.budget, "calls each")
    for key, label in (("left", a.left), ("right", a.right)):
        chosen = [r[key] for r in records]
        print(
            label,
            "mean utility",
            round(statistics.fmean(v.robust for v in chosen), 5),
            "passed",
            sum(v.passed == 36 for v in chosen),
            "of",
            len(records),
        )
    print(
        "Mean signed reward for",
        a.left,
        round(statistics.fmean(r["reward"] for r in records), 5),
    )


if __name__ == "__main__":
    main()
