"""Select moving tooth patterns from pass and safety-margin masks on the original 128 starts."""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass
from itertools import product

import numpy as np

from . import indexed_motion as pilot
from . import tooth_patterns as codes

N = pilot.N
SETTINGS = ("coarse", "medium", "short_step", "matched")
CRITERIA = ("joint", "weakest", "reverse", "reserve")
STATIC = {"equal": "0011100033101000", "mixed": "0000000000100000"}
BUDGET = (6656, 768, 192, 48)
SEED = 7319204
INITIAL = 512
BATCH = 256
ROUNDS = 24
LATE = (0.91, 1.09)
GAP = 0.685
SUPPORT = 7.8
ALL = (1 << N) - 1
TYPES = tuple(sum(1 << i for i in range(k, N, 8)) for k in range(8))
TORQUE = sum(TYPES[4:])
REVERSE = TYPES[7]
PERIOD_KEEP = (64, 24, 8)


def name(key):
    return "".join(map(str, codes.digits(key)))


def number(word):
    if not isinstance(word, str) or len(word) != 16 or set(word) - set("0123"):
        raise ValueError("Invalid sixteen-tooth drawing")
    return int(word, 4)


def mask(flags):
    if flags.shape != (N,) or flags.dtype != bool:
        raise ValueError("Expected 128 Boolean flags")
    return int.from_bytes(np.packbits(flags, bitorder="little").tobytes(), "little")


def flags(x):
    if type(x) is not int or not 0 <= x <= ALL:
        raise ValueError("Outside launch mask")
    return np.unpackbits(
        np.frombuffer(x.to_bytes(16, "little"), dtype=np.uint8), bitorder="little"
    ).astype(bool)


@dataclass(frozen=True)
class Outcome:
    passed: int
    reserve: int
    trace: str

    def __post_init__(self):
        if (
            type(self.passed) is not int
            or not 0 <= self.passed <= ALL
            or type(self.reserve) is not int
            or not 0 <= self.reserve <= ALL
            or self.reserve & ~self.passed
            or not isinstance(self.trace, str)
            or len(self.trace) != 64
            or set(self.trace) - set("0123456789abcdef")
        ):
            raise ValueError("Invalid motion screen record")

    def pack(self):
        return [f"{self.passed:032x}", f"{self.reserve:032x}", self.trace]

    @classmethod
    def unpack(cls, record):
        if (
            not isinstance(record, list)
            or len(record) != 3
            or any(not isinstance(x, str) for x in record)
        ):
            raise ValueError("Invalid candidate row")
        row = cls(int(record[0], 16), int(record[1], 16), record[2])
        if row.pack() != record:
            raise ValueError("Malformed saved predictions")
        return row


def tally(raw):
    good = pilot.admitted(raw)
    extra = (raw[:, 6] >= GAP) & (raw[:, 7] <= SUPPORT)
    speed = np.arange(N) % 8 < 4
    late = (raw[:, 4] >= LATE[0]) & (raw[:, 4] <= LATE[1])
    strict = good & extra & (speed | late)
    digest = hashlib.sha256(np.ascontiguousarray(raw, dtype="<f8").tobytes()).hexdigest()
    return Outcome(mask(good), mask(strict), digest)


def short(word):
    return word == word[:4] * 4


def summaries(seq):
    """The last two resolutions define the paired prediction at each reduction."""
    if not 1 <= len(seq) <= len(SETTINGS):
        raise ValueError("Invalid resolution count")
    a, b = seq[-1], seq[-2] if len(seq) > 1 else seq[-1]
    joint = a.passed & b.passed
    strict = a.reserve & b.reserve
    all_grids = ALL
    for item in seq:
        all_grids &= item.passed
    return dict(
        joint=joint.bit_count(),
        finest=a.passed.bit_count(),
        previous=b.passed.bit_count(),
        reverse=(joint & REVERSE).bit_count(),
        weakest=min((joint & t).bit_count() for t in TYPES),
        torque=(joint & TORQUE).bit_count(),
        reserve=strict.bit_count(),
        all=all_grids.bit_count(),
    )


def priorities(s):
    general = (
        s["joint"],
        s["finest"] + s["previous"],
        s["reserve"],
        s["all"],
        s["torque"],
        s["reverse"],
    )
    return {
        "joint": general,
        "weakest": (s["weakest"],) + general,
        "reverse": (s["reverse"],) + general,
        "reserve": (s["reserve"],) + general,
    }


def order(population):
    rows = {}
    for word, values in population.items():
        number(word)
        rows[word] = priorities(summaries(values))
    return {
        k: sorted(rows, key=lambda w, key=k: (tuple(-v for v in rows[w][key]), w)) for k in CRITERIA
    }


def initial(controls, blocked):
    seeds = set(controls) | set(STATIC.values())
    seeds.update("".join(row) * 4 for row in product("0123", repeat=4))
    for letter in "0123":
        for pos, digit in product(range(16), "0123"):
            seeds.add(letter * pos + digit + letter * (15 - pos))
    if any(number(w) in blocked for w in seeds):
        raise ValueError("Invalid initial drawing")
    source = random.Random(SEED)
    for _ in range(INITIAL * 4):
        if len(seeds) == INITIAL:
            return sorted(seeds)
        k = source.getrandbits(32)
        if k not in blocked:
            seeds.add(name(k))
    raise ValueError("Cannot assemble initial cohort")


def child(words, rng):
    """Cross one arc optionally, then force between one and six cut changes."""
    word = list(rng.choice(words))
    if rng.getrandbits(1):
        other = rng.choice(words)
        start = rng.randrange(16)
        for i in range(rng.randint(1, 8)):
            j = (start + i) % 16
            word[j] = other[j]
    for j in rng.sample(range(16), rng.choice((1, 1, 1, 2, 2, 3, 4, 6))):
        word[j] = str((int(word[j]) + rng.randint(1, 3)) % 4)
    return "".join(word)


def children(population, round_id, blocked):
    if (
        type(round_id) is not int
        or not 1 <= round_id <= ROUNDS
        or len(population) != INITIAL + BATCH * (round_id - 1)
    ):
        raise ValueError("Unmatched generation")
    lists = order(population)
    rng = random.Random(SEED + round_id)
    cohort = set()
    for i in range(BATCH):
        rank = lists[CRITERIA[i % len(CRITERIA)]]
        parents = rank[:48] if i % 8 < 4 else rank[:256]
        for _ in range(2048):
            w = child(parents, rng)
            if w not in population and w not in cohort and number(w) not in blocked:
                cohort.add(w)
                break
        else:
            raise ValueError("No unused balanced child")
    return sorted(cohort)


def reduce_pool(population, stage, controls):
    if (
        type(stage) is not int
        or not 1 <= stage <= 3
        or len(population) != BUDGET[stage - 1]
        or any(len(seq) != stage for seq in population.values())
    ):
        raise ValueError("Unmatched screening stage")
    used = set(controls) | set(STATIC.values())
    if not used.issubset(population):
        raise ValueError("Missing benchmark gear")
    ranks = order(population)
    # Reserve some new short-period options through every round, outside known designs.
    keep = [w for w in ranks["joint"] if short(w) and w not in used]
    if len(keep) < PERIOD_KEEP[stage - 1]:
        raise ValueError("Missing short-period challengers")
    used.update(keep[: PERIOD_KEEP[stage - 1]])
    count = BUDGET[stage]
    for row in zip(*(ranks[k] for k in CRITERIA), strict=True):
        for w in row:
            used.add(w)
            if len(used) == count:
                return sorted(used)
    raise ValueError("Not enough contenders")


def choose(population, controls):
    """Name four distinct new proposals and two prior stationary winners."""
    used = set(controls) | set(STATIC.values())
    if (
        not used.issubset(population)
        or len(population) != BUDGET[-1]
        or any(len(seq) != 4 for seq in population.values())
    ):
        raise ValueError("Incomplete matched panel")
    ranks = order(population)
    selected = {}
    for key, rank in (
        ("primary", "joint"),
        ("period-four", "joint"),
        ("reverse", "reverse"),
        ("reserve", "reserve"),
    ):
        for w in ranks[rank]:
            if w not in used and (key != "period-four" or short(w)):
                selected[key] = w
                used.add(w)
                break
        else:
            raise ValueError("No challenger")
    return dict(selected, **STATIC)


def replay(ledger, controls, blocked):
    if len(set(controls)) != 9 or set(controls) & set(STATIC.values()):
        raise ValueError("Need the nine original gears and two new controls")
    if not isinstance(ledger, list) or len(ledger) != ROUNDS + 4:
        raise ValueError("Incomplete selection history")
    population = {}
    history = []
    stage_totals = []
    for i, batch in enumerate(ledger):
        stage = max(0, i - ROUNDS)
        if not stage:
            words = initial(controls, blocked) if not i else children(population, i, blocked)
        else:
            words = reduce_pool(population, stage, controls)
        if [row[0] for row in batch] != words:
            raise ValueError("Changed candidate sequence")
        rows = {word: [*population.get(word, ()), Outcome.unpack(rec)] for word, rec in batch}
        if stage:
            population = rows
        else:
            population.update(rows)
        stats = [summaries(seq) for seq in rows.values()]
        best = max(s["joint"] for s in stats)
        history.append(
            dict(
                phase=SETTINGS[stage],
                entries=len(stats),
                best=best,
                total=sum(s["joint"] for s in stats),
            )
        )
        if i >= ROUNDS:
            stage_totals.append(len(population))
    if tuple(stage_totals) != BUDGET:
        raise ValueError("Changed search budget")
    roles = choose(population, controls)
    return population, roles, history
