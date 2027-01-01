"""Create a whole rim by making eight blind decisions on disjoint pairs of sites."""

from __future__ import annotations

import json
import random
from collections import Counter
from itertools import combinations, product
from pathlib import Path

from . import brake_players as p
from .fetch import digest

d = p.d
CFG = Path("configs/eight-moves.json")
PIN = "441e15faa8e47c70b5fc18de8f2fa156d4f6569ee6c37495c81f1d18bb17ee8d"
PLAN = Path("reports/eight-drawings.json")
ANSWERS = Path("reports/eight-moves.json")
TAPE = d.archive(ANSWERS)
COARSE = Path("reports/eight-coarse.json")
FINE = Path("reports/eight-fields.json")
RESULTS = Path("reports/eight-results.json")
N = 120
FACTORS = 15
MOVES = 8
SEED = 270101851
RESAMPLE = 270101852
DRAWS = 20000
ACTIONS = d.ACTIONS
NEURAL = ("base", "supervised", "fixed", "league", "simultaneous")
CONTROLS = ("local", "position", "constant")
PLAYERS = NEURAL + CONTROLS
INPUT = "initial"
JOINT = (INPUT, *PLAYERS)
GAMES = N * MOVES * len(PLAYERS)
GROUPS = 1 + len(NEURAL) * (MOVES - 1)


def settings():
    if CFG.is_symlink() or digest(CFG) != PIN:
        raise ValueError("Changed Eight Moves protocol")
    cfg = json.loads(CFG.read_bytes())
    for filename, stamp in cfg["sources"].items():
        file = Path(filename)
        if file.is_symlink() or not file.is_file() or digest(file) != stamp:
            raise ValueError("Changed study input " + filename)
    sampling = cfg["draw"]
    repeated = cfg["resampling"]
    if (
        cfg["version"] != "eight-moves-1"
        or tuple(cfg["players"]) != PLAYERS
        or tuple(cfg["seeds"]) != p.SEEDS
        or cfg["model"] != p.MODEL
        or sampling["seed"] != SEED
        or sampling["questions"] != N
        or sampling["moves"] != MOVES
        or sampling["digits"] != "0123"
        or sampling["sites"] != 16
        or sampling["factors"] != FACTORS
        or repeated["seed"] != RESAMPLE
        or repeated["draws"] != DRAWS
        or repeated["endpoints"] != [500, 19501]
        or cfg["settings"]
        != dict(
            mass_mDa=d.loads.MASS,
            span_A=81.5,
            axial_A=-5.75,
            loads_pN_nm=list(d.loads.LOADS),
            starts=128,
            fields_fs=[20, 5, 1.25],
            direct_fs=[5, 1.25],
            passes=2,
        )
    ):
        raise ValueError("Different protocol, settings or policies")
    return cfg


def order(index):
    """Rotate a perfect matching, then choose its starting pair."""
    if type(index) is not int or not 0 <= index < N:
        raise ValueError("Unknown starting wheel")
    f, start = divmod(index, MOVES)
    pairs = [(f, 15), *(tuple(sorted(((f - k) % 15, (f + k) % 15))) for k in range(1, 8))]
    return tuple(pairs[start:] + pairs[:start])


def verify_order(rows):
    if (
        len(rows) != N
        or tuple(rows) != tuple(order(i) for i in range(N))
        or any(sorted(v for pair in seq for v in pair) != list(range(16)) for seq in rows)
        or any(
            sorted(column) != list(combinations(range(16), 2)) for column in zip(*rows, strict=True)
        )
    ):
        raise ValueError("Every step uses every possible pair once")


def neighborhood(word, index):
    pool = {a for sites in order(index) for a in d.choices(d.pattern(word, sites))}
    if len(pool) != 121 or word not in pool:
        raise ValueError("Wrong two-site neighborhood")
    return pool


def cycle(word):
    d.s.number(word)
    return int(min(word[j:] + word[:j] for j in range(16)), 4)


def material(words):
    if len(words) != N:
        raise ValueError("Supply one starting wheel for each schedule")
    return [
        dict(
            index=i, factor=i // MOVES, offset=i % MOVES, initial=w, sites=list(map(list, order(i)))
        )
        for i, w in enumerate(words)
    ]


def verify(words, past, blocked):
    if len(words) != N or len(set(words)) != N:
        raise ValueError("Missing or duplicated starting wheels")
    verify_order([order(i) for i in range(N)])
    seen = set()
    for i, w in enumerate(words):
        d.s.number(w)
        for a, b in order(i):
            for x, y in product("0123", repeat=2):
                other = w[:a] + x + w[a + 1 : b] + y + w[b + 1 :]
                if other == w:
                    continue
                k = cycle(other)
                if k in seen or k in past or int(other, 4) in blocked or other.count("0") >= 14:
                    raise ValueError("Historical, unbalanced or repeated neighboring wheel")
                seen.add(k)
        key = cycle(w)
        if key in seen or key in past or int(w, 4) in blocked or w.count("0") >= 14:
            raise ValueError("Historical, unbalanced or repeated origin")
        seen.add(key)
    if len(seen) != N * 121:
        raise ValueError("Incomplete neighborhoods")
    return dict(rotations=len(seen), sha256=d.stamp(sorted(seen)))


def draw(past, blocked):
    rng = random.Random(SEED)
    origins = []
    rejected = Counter()
    used = set()
    for i in range(N):
        for _ in range(1000):
            value = rng.getrandbits(32)
            w = d.s.name(value)
            if d.s.number(w) != value:
                raise ValueError("Different base four ordering")
            family = neighborhood(w, i)
            signatures = {d.previous.cycle(x) for x in family}
            if any(x.count("0") >= 14 for x in family):
                rejected["regular"] += 1
            elif any(d.s.number(x) in blocked for x in family):
                rejected["balance"] += 1
            elif len(signatures) != len(family) or used & signatures:
                rejected["rotation"] += 1
            elif not signatures.isdisjoint(past):
                rejected["history"] += 1
            else:
                used.update(signatures)
                origins.append(w)
                break
        else:
            raise ValueError("Insufficient new wheels")
    checked = verify(origins, past, blocked)
    if checked["sha256"] != d.stamp(sorted(used)):
        raise ValueError("Cyclic keys disagree")
    return dict(
        version="eight-drawings-1",
        protocol=PIN,
        source=digest(Path(__file__)),
        excluded=d.stamp(sorted(past)),
        balance=d.stamp(sorted(blocked)),
        history=len(past),
        blocked=len(blocked),
        rejected=dict(rejected),
        inventory=checked,
        drawings=material(origins),
    )


def locked(pin):
    settings()
    doc = d.read(PLAN, pin)
    words = [v["initial"] for v in doc["drawings"]]
    if (
        doc["version"] != "eight-drawings-1"
        or doc["protocol"] != PIN
        or doc["source"] != digest(Path(__file__))
        or d.encode(material(words)) != d.encode(doc["drawings"])
        or len(set(words)) != N
        or verify(words, set(), set()) != doc["inventory"]
    ):
        raise ValueError("Unexpected drawings or protocol")
    return words


def queries(original, current, stage, player):
    if (
        type(stage) is not int
        or not 0 <= stage < MOVES
        or player not in PLAYERS
        or len(original) != N
        or len(current) != N
    ):
        raise ValueError("Wrong stage, player or batch length")
    result = []
    for i, (x, y) in enumerate(zip(original, current, strict=True)):
        d.s.number(x)
        d.s.number(y)
        pairs = order(i)
        if any(y[k] != x[k] for pair in pairs[stage:] for k in pair):
            raise ValueError("Future tooth was changed")
        result.append(d.pattern(x if player == "simultaneous" else y, pairs[stage]))
    if len(set(result)) != N:
        raise ValueError("Expected unique question contexts")
    return result


def apply(current, stage, codes):
    """Assign to the current wheel, even for the policy shown the original drawing."""
    if type(stage) is not int or not 0 <= stage < MOVES or len(current) != N or len(codes) != N:
        raise ValueError("One answer per drawing and stage required")
    return [
        d.complete(d.pattern(w, order(i)[stage]), code)
        for i, (w, code) in enumerate(zip(current, codes, strict=True))
    ]


def paths(original, actions):
    if set(actions) != set(PLAYERS):
        raise ValueError("Missing one or more designers")
    out = {}
    for k in PLAYERS:
        row = [list(original)]
        if len(actions[k]) != MOVES:
            raise ValueError("One choice list per stage required")
        for j, codes in enumerate(actions[k]):
            row.append(apply(row[-1], j, codes))
        out[k] = row
    return out
