"""Full-inventory game on five cuts and one fill. No completed eight-path examples."""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np

from . import support_policy as cpu
from . import two_bridges as tb
from .fetch import digest

PIN = "0739acef3f4c49894d9f046bfada2b78698a5bb709a8a7b97a348088466ab973"
CONFIG = Path("configs/bridge-game.json")
DATA = Path("reports/bridge-game.json")
TOKENS = Path("reports/bridge-tokens.json")
FIT = Path("reports/bridge-fit.json")
PLAYERS = Path("reports/bridge-players.json")
RAW = Path("reports/bridge-logits.json.gz")
SEEDS = (828031, 828032, 828033)
STAGES = cpu.p.STAGES
ROLES = cpu.p.ROLES
BATCH = 16
ACTIVE = 1686
CONTEXTS = 1696
EPOCHS = 20
WIDTH = 6
SALT = "bridge-game-1"
UNIT = tb.SCALE
WEIGHTS = 15
NEW = 27
TEMP = 0.25
MINIMUM = -10 * UNIT
LIMIT = 3_000_000
LOSS = cpu.LOSS


def settings():
    cfg = tb.read(CONFIG, PIN, 30000)
    opt = cfg["optimizer"]
    if (
        cfg["version"] != SALT
        or cfg["salt"] != SALT
        or cfg["protocol"] != tb.PIN
        or cfg["pairs"] != ACTIVE
        or cfg["contexts"] != CONTEXTS
        or tuple(cfg["seeds"]) != SEEDS
        or tuple(cfg["roles"]) != ROLES
        or tuple(cfg["phases"]) != STAGES
        or opt["batch"] != BATCH
        or opt["temperature_mdeg"] != TEMP
        or opt["supervised_epochs"] != EPOCHS
        or opt["game_epochs"] != EPOCHS
        or cfg["adapter"] != cpu.p.settings()["adapter"]
    ):
        raise ValueError("Changed bridge game")
    for k, sha in cfg["sources"].items():
        path = Path(k)
        if path.is_symlink() or not path.is_file() or digest(path) != sha:
            raise ValueError("Changed game input " + k)
    return cfg


def pack(x, kind):
    return hashlib.sha256(np.ascontiguousarray(x, dtype=kind).tobytes()).hexdigest()


def markers(f):
    keys = [(i, j) for i, j in tb.experiments(f)[tb.N :] if i < tb.SPLIT]
    if len(keys) != ACTIVE or keys != sorted(set(keys)):
        raise ValueError("Changed marker order")
    return keys


def pair_map(f):
    lookup = np.full((tb.N, tb.N), -1, np.int64)
    for k, (i, j) in enumerate(markers(f)):
        lookup[i, j] = k
    return lookup


def terms(lookup, a):
    """Programs use global path numbering. Omit the untrained fill-fill pair."""
    if (
        a.ndim != 2
        or len(a) == 0
        or a.shape[1] not in (6, 8)
        or a.dtype.kind not in "iu"
        or np.any(a[:, 1:] <= a[:, :-1])
        or np.min(a) < 0
        or np.max(a) >= tb.N
    ):
        raise ValueError("Expected complete programs in sorted order")
    n = 5 if a.shape[1] == 6 else 6
    if np.any(a[:, n - 1] >= tb.SPLIT) or np.any(a[:, n] < tb.SPLIT):
        raise ValueError("Mixed program types")
    out = np.column_stack(
        [lookup[a[:, i], a[:, j]] for i, j in combinations(range(a.shape[1]), 2) if i < n]
    )
    if out.shape[1] != (WEIGHTS if n == 5 else NEW) or np.min(out) < 0 or np.max(out) >= ACTIVE:
        raise ValueError("Missing or incompatible interactions")
    return out


@dataclass(frozen=True)
class Bank:
    terms: np.ndarray
    prior: np.ndarray
    margin: np.ndarray

    def __len__(self):
        return len(self.terms)


def lessons(note, records):
    """Use the complete earlier study. Missing estimates retain the registered floor."""
    f = note["features"]
    chosen = [r for r in records if r["status"] == "eligible"]
    if len(chosen) < 64 or any(len(v["paths"]) != 6 for v in records):
        raise ValueError("Expected single-restoration drawings")
    codes = np.array([v["paths"] for v in chosen], np.int64)
    codes[:, -1] += tb.SPLIT
    index = terms(pair_map(f), codes)
    m = np.array([cpu.p.targets(f, r) for r in chosen], np.int64)
    _, second = tb.factors(tb.arrays(note), f, codes)
    expected = second.clip(MINIMUM, -MINIMUM)
    return Bank(index, expected, m)


def order(bank, seed, e, phase):
    """Sort only on the physical estimate. Never use responses for grouping."""
    if (
        seed not in SEEDS
        or type(e) is not int
        or not 0 <= e < EPOCHS
        or phase not in STAGES
        or len(bank) < 4
        or bank.prior.shape != (len(bank), 4)
    ):
        raise ValueError("Invalid iteration")
    step = "teach" if phase == "supervised" else "play"
    rng = random.Random(int(tb.stamp([SALT, step, seed, e]), 16))
    if e % 2:
        ids = list(range(len(bank)))
        rng.shuffle(ids)
    else:
        ranked = np.argsort(bank.prior.min(1), kind="stable").tolist()
        ids = []
        for i in range(0, len(ranked), 64):
            group = ranked[i : i + 64]
            rng.shuffle(group)
            ids.extend(group)
    return np.asarray(ids[: len(ids) // 4 * 4], np.int64).reshape(-1, 4)


def document(pair_pin, draft_pin):
    settings()
    note = tb.locked(pair_pin)
    f, records = tb.rf.locked(draft_pin)
    if tb.stamp(f) != tb.stamp(note["features"]):
        raise ValueError("Different parent")
    bank = lessons(note, records)
    counts = np.bincount(bank.terms.ravel(), minlength=ACTIVE)
    receipt = dict(
        version="bridge-game-1",
        protocol=PIN,
        source=digest(Path(__file__)),
        interactions=pair_pin,
        training=draft_pin,
        eligible=len(bank),
        omitted_per_step=len(bank) % 4,
        groups=len(bank) // 4,
        missing=sum(r["k_A2"] is None for r in records if r["status"] == "eligible"),
        markers=tb.stamp(markers(f)),
        inactive=int((counts == 0).sum()),
        records=dict(
            pairs=pack(bank.terms, "<i4"),
            prior=pack(bank.prior, "<i8"),
            margin=pack(bank.margin, "<i8"),
        ),
        batches={
            str(seed): {
                phase: [pack(order(bank, seed, e, phase), "<i4") for e in range(EPOCHS)]
                for phase in STAGES
            }
            for seed in SEEDS
        },
    )
    return receipt, note, bank


def locked(pin):
    receipt = tb.read(DATA, pin, LIMIT)
    data, note, bank = document(receipt["interactions"], receipt["training"])
    if tb.encode(data) != DATA.read_bytes():
        raise ValueError("Different training group or target")
    return data, note, bank


def raw_values(scores, base):
    if (
        scores.shape != (CONTEXTS, WIDTH)
        or scores.dtype != np.float32
        or base.dtype != np.float32
        or base.shape != scores.shape
        or not np.isfinite(base).all()
        or not np.isfinite(scores).all()
    ):
        raise ValueError("Different paired readouts")
    delta = scores[:ACTIVE].astype(np.float64) - base[:ACTIVE].astype(np.float64)
    return np.column_stack((delta[:, 0] - delta[:, 1], delta[:, 2:]))


def adjustments(z, base):
    return 2.0 * np.tanh(raw_values(z, base) / 2.0)


def aggregation(index, table):
    if (
        index.ndim != 2
        or index.shape[1] not in (WEIGHTS, NEW)
        or index.dtype.kind != "i"
        or not index.size
        or np.min(index) < 0
        or np.max(index) >= ACTIVE
        or table.shape != (ACTIVE, 5)
    ):
        raise ValueError("Expected complete marker interactions")
    return table[index].mean(axis=1)


def contest(bank, groups, z, base):
    delta = aggregation(bank.terms, adjustments(z, base)).astype(np.float32)
    actions = delta[:, 0]
    pressure = delta[:, 1:] - (bank.prior / (TEMP * UNIT)).astype(np.float32)
    return np.column_stack((actions[groups], pressure[groups].reshape(len(groups), 16)))


def backward(index, groups, deriv, tanh):
    """Sum costs of every occurrence of each term, including repeated terms in a batch."""
    if (
        index.shape[1] != WEIGHTS
        or groups.shape[1] != 4
        or deriv.shape != (len(groups), 20)
        or tanh.shape != (ACTIVE, 5)
    ):
        raise ValueError("Expected one update of the bridge game")
    costs = np.column_stack((deriv[:, :4].reshape(-1), deriv[:, 4:].reshape(-1, 4)))
    key = index[groups.reshape(-1)].reshape(-1)
    sums = np.stack(
        [np.bincount(key, weights=np.repeat(c, WEIGHTS), minlength=ACTIVE) for c in costs.T], axis=1
    )
    g = sums * (1.0 - tanh * tanh) / WEIGHTS
    out = np.zeros((CONTEXTS, WIDTH), np.float64)
    out[:ACTIVE] = np.column_stack((g[:, 0], -g[:, 0], g[:, 1:]))
    return out


def replay(bank, groups, z, base, cfg, phase, *, anchors=None):
    if (
        groups.dtype != np.int64
        or groups.shape != (len(bank) // 4, 4)
        or np.min(groups) < 0
        or np.max(groups) >= len(bank)
        or np.unique(groups).size != groups.size
    ):
        raise ValueError("Incomplete or repeated grouping")
    values = contest(bank, groups, z, base)
    origin = np.zeros_like(values)
    anchor = None if anchors is None else (contest(bank, groups, anchors, base), origin)
    prior = bank.prior[groups].min(2) / (TEMP * UNIT)
    target = bank.margin[groups] / UNIT
    data = cpu.Bank(prior, target)
    metrics, grad = cpu.replay(
        data, np.arange(len(values)), values, origin, cfg, phase, anchors=anchor
    )
    costs = backward(bank.terms, groups, grad, adjustments(z, base) / 2.0)
    return metrics.mean(0), costs
