"""One-round games over 16 jointly editable, fully measured gear pairs per request."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

N = 16
SPLITS = ("train", "play", "validation", "test")


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def game_files(root, split, sha=None, *, powered=False):
    """Load just the requested split of an AtomPile snapshot or a standalone table export."""
    if split not in SPLITS:
        raise ValueError("Choose train, play, validation or test")
    root = Path(root)
    source = root / "manifest.json"
    if sha is not None and sha256(source) != sha:
        raise ValueError("Different dataset receipt")
    meta = json.loads(source.read_bytes())
    out = []
    prefix = "powered" if powered else "library"
    for kind in (prefix + "_prompts", prefix + "_scores"):
        name = f"{kind}-{split}.parquet"
        key = (
            name
            if meta.get("version") in ("whole-program-tables-v1", "powered-tables-v1")
            else f"data/{kind}/{split}/{name}"
        )
        path = root / key
        if key not in meta["files"]:
            raise ValueError(f"Snapshot is missing the {prefix} {split} tables")
        rec = meta["files"][key]
        if (
            (rec["config"], rec["split"]) != (kind, split)
            or sha256(path) != rec["sha256"]
            or path.stat().st_size != rec["bytes"]
            or rec["rows"] != meta["counts"][kind][split]
        ):
            raise ValueError("Modified game file")
        out.append((path, rec["rows"]))
    return out


@dataclass(frozen=True)
class Observation:
    request_id: str
    window_id: str
    pair: str
    span: float
    axial: float
    load: int
    pitch: int
    support: int
    goal: str
    prompt: str
    programs: tuple[tuple[str, ...], ...]

    @classmethod
    def read(cls, row):
        programs = tuple(tuple(p) for p in row["programs"])
        allowed = row["legal_codes"]
        if (
            len(allowed) != 5
            or len(programs) != N
            or len(set(programs)) != N
            or programs[0] != ("000", "100", "204", "303", "400")
            or any(
                len(p) != 5
                or any(
                    k not in allowed[j]
                    or len(k) != 3
                    or k[0] != str(j)
                    or not k.isascii()
                    or not k.isdigit()
                    for j, k in enumerate(p)
                )
                for p in programs
            )
        ):
            raise ValueError("Incomplete or illegal program list")
        result = cls(
            row["request_id"],
            row["window_id"],
            row["pair"],
            row["center_distance_angstrom"],
            row["center_axial_angstrom"],
            row["load_pn_nm"],
            row["pitch_ps"],
            row["support_nn"],
            row["goal"],
            row["prompt"],
            programs,
        )
        if (
            not result.prompt
            or not all(
                math.isfinite(v)
                for v in (result.span, result.axial, result.load, result.pitch, result.support)
            )
            or result.load == 0
        ):
            raise ValueError("Bad operating request")
        return result


@dataclass(frozen=True)
class Outcome:
    moves: tuple[int, int]
    utility: tuple[float, float]
    reward: tuple[float, float]


def reward(left, right):
    margin = left - right
    return 0.5 * ((margin > 0) - (margin < 0) + math.tanh(3 * margin))


class Arena:
    """Only expose the immutable observation to competitors. Reveal outcomes after both act."""

    def __init__(self, split, contexts: Iterable[dict], scores: Iterable[dict]):
        if split not in SPLITS:
            raise ValueError("Unknown game split")
        self.split = split
        self._lookup = {}
        self._answers = {}
        self._scores = {}
        for row in contexts:
            obs = Observation.read(row)
            key = obs.request_id
            if row["split"] != split or key in self._lookup:
                raise ValueError("Repeated or misplaced request")
            if split == "train":
                self._answers[key] = (row["target_index"], row["target"], row["target_utility"])
            elif any(row.get(k) is not None for k in ("target_index", "target", "target_utility")):
                raise ValueError("Targets are private outside training")
            self._lookup[key] = obs
            self._scores[key] = [None] * N
        if not self._lookup:
            raise ValueError("No games")
        extra = set()
        for s in scores:
            key = s["request_id"]
            i = s["candidate"]
            if key not in self._lookup or s["split"] != split or type(i) is not int or i < 0:
                raise ValueError("Unknown request or program")
            obs = self._lookup[key]
            if (obs.window_id, obs.pair) != (s["window_id"], s["pair"]) or s["in_library"] != (
                i < N
            ):
                raise ValueError("Wrong gear assembly")
            if i >= N:
                if split != "test" or i >= N + 2 or (key, i) in extra:
                    raise ValueError("Unexpected outside control")
                extra.add((key, i))
                continue
            u = s["utility"]
            values = self._scores[key]
            if (
                tuple(s["codes"]) != obs.programs[i]
                or values[i] is not None
                or not -1 <= u <= 1.000001
            ):
                raise ValueError("Duplicate, illegal or unscored action")
            values[i] = float(u)
        for key, values in self._scores.items():
            if None in values:
                raise ValueError("Partial utility table")
            if split == "train":
                j = max(range(N), key=values.__getitem__)
                if self._answers[key] != (j, list(self._lookup[key].programs[j]), values[j]):
                    raise ValueError("Teacher does not maximize robust utility")
        self.observations = tuple(self._lookup.values())

    @classmethod
    def open(cls, root, split="play", *, sha=None, powered=False):
        import pyarrow.parquet as pq

        def read(path, count):
            table = pq.ParquetFile(path)
            if table.metadata.num_rows != count:
                raise ValueError("Mismatched table size")
            for block in table.iter_batches(batch_size=1024):
                yield from block.to_pylist()

        a, b = game_files(root, split, sha, powered=powered)
        return cls(split, read(*a), read(*b))

    def teacher(self, obs):
        if self.split != "train" or self._lookup.get(obs.request_id) != obs:
            raise ValueError("Supervised labels are only available on train")
        return self._answers[obs.request_id][0]

    def utility(self, obs, index):
        if self._lookup.get(obs.request_id) != obs or type(index) is not int or not 0 <= index < N:
            raise ValueError("Unrecognized observation or out-of-range move")
        return self._scores[obs.request_id][index]

    def step(self, obs, left, right):
        a, b = self.utility(obs, left), self.utility(obs, right)
        payoff = reward(a, b)
        return Outcome((left, right), (a, b), (payoff, -payoff))

    def play(self, left, right):
        for obs in self.observations:
            yield self.step(obs, left(obs), right(obs))


if __name__ == "__main__":
    import random

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--sha256")
    p.add_argument(
        "--powered", action="store_true", help="Use the steady-torque motor and spring guide"
    )
    p.add_argument("--split", choices=SPLITS, default="play")
    p.add_argument("--seed", type=int, default=137)
    args = p.parse_args()
    env = Arena.open(args.root, args.split, sha=args.sha256, powered=args.powered)
    rng = random.Random(args.seed)
    panel = list(env.play(lambda obs: rng.randrange(N), lambda obs: 0))
    print(
        json.dumps(
            dict(
                split=args.split,
                requests=len(panel),
                players=["uniform", "uncut center"],
                wins=[sum(o.reward[i] > 0 for o in panel) for i in range(2)],
                ties=sum(o.reward[0] == 0 for o in panel),
                mean_utility=[
                    math.fsum(o.utility[i] for o in panel) / len(panel) for i in range(2)
                ],
                mean_reward=[math.fsum(o.reward[i] for o in panel) / len(panel) for i in range(2)],
            ),
            indent=2,
        )
    )
