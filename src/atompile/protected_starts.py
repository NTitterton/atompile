"""Score a one-tooth repair by whether it preserves every working launch."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import repair_series as previous
from .fetch import digest

g, s, model = previous.g, previous.s, previous.model
old = previous.previous.study
N = 2048
SEED = 260106121
GROUP = 16
TRAIN = g.TRAIN
RULE = Path("configs/protected-starts.json")
PIN = "5b9267791954416b9b767df39e80db915818b0d2316f287ad5f5a0223723cbe1"
DEV = Path("reports/protected-training.json")
PLAN = Path("reports/protected-drawings.json")
FIT = Path("reports/protected-fit.json")
PICKS = Path("reports/protected-choices.json")
INIT = Path("reports/protected-initial.json")
ALTS = Path("reports/protected-alternatives.json")
REPORT = Path("reports/protected-starts.json")
SCALE = model.SCALE
ADD = 3
FLOOR = 0.001
MULT = 0.15
COST = 1.5
RULES = ("table", "neighbors", "turnover", "frequency", "hazard", "prior")
PLAYERS = ("base", "net", "supervised", "uniform", "league")
METHODS = (*RULES, *PLAYERS)
MODES = ("observed", "swap_model", "swap_rule", "swap_both")
RECHECK = ("neighbors", "net", "prior", "league")
DIRECT = (0, 1)
COMPARISONS = (
    ("league", "prior"),
    ("prior", "neighbors"),
    ("prior", "turnover"),
    ("league", "net"),
    ("league", "uniform"),
    ("league", "supervised"),
    ("league", "neighbors"),
)
SAMPLING = dict(draws=10000, seed=260106122, block=250, interval=[2.5, 97.5], method="inverted_cdf")


def settings():
    if RULE.is_symlink() or digest(RULE) != PIN:
        raise ValueError("Changed protected-start specification")
    cfg = json.loads(RULE.read_bytes())
    train = cfg["training_rule"]
    prior = cfg["prior"]
    if (
        cfg["version"] != "protected-starts-1"
        or cfg["population"] != N
        or cfg["group"] != GROUP
        or cfg["seed"] != SEED
        or cfg["training"] != TRAIN
        or cfg["folds"] != model.FOLDS
        or cfg["options"] != g.ACTIONS
        or cfg["starts"] != s.N
        or train["batch"] != GROUP
        or tuple(train["seeds"]) != tuple(previous.ctr.m.SEEDS)
        or [train[k] for k in ("rank", "near", "ideal", "credit", "challenge")] != [16, 2, 6, 8, 4]
        or train["epochs"] != [4, 6]
        or cfg["bootstrap"] != SAMPLING
        or tuple(cfg["controls"]) != METHODS
        or tuple(cfg["variants"]) != MODES
        or tuple(cfg["refine"]) != RECHECK
        or tuple(cfg["direct"]) != DIRECT
        or tuple(map(tuple, [cfg["primary"], *cfg["comparisons"]])) != COMPARISONS
        or [prior[k] for k in ("add", "minimum", "geometry", "precision", "turnover")]
        != [ADD, FLOOR, MULT, SCALE, COST]
        or cfg["setting"]
        != dict(brake_pN_nm=925, first_fs=g.STEP, grid=[2, 2], replay_fs=[5, 1.25], full=[1, 1])
    ):
        raise ValueError("Unexpected choices, study population or reward settings")
    for name, sha in cfg["sources"].items():
        f = Path(name)
        if f.is_symlink() or digest(f) != sha:
            raise ValueError("Changed protection input " + name)
    return cfg


def compare(before, after):
    """Strict success, including the identities of each recovered or broken launch."""
    for v in (before, after):
        if type(v) is not int or not 0 <= v <= s.ALL:
            raise ValueError("Expected 128 pass flags")
    gain = after & ~before
    loss = before & ~after
    return dict(
        wins=int(bool(gain) and not loss),
        recovered=gain.bit_count(),
        broken=loss.bit_count(),
        protected=gain.bit_count() if not loss else 0,
        net=gain.bit_count() - loss.bit_count(),
    )


def keys(words):
    """Number the 192 physical substitutions by (tooth, old digit, new digit)."""
    if not 1 <= len(words) <= N:
        raise ValueError("Invalid number of drawings")
    for w in words:
        s.number(w)
    cuts = (
        np.frombuffer("".join(words).encode("ascii"), dtype=np.uint8)
        .reshape(-1, 16)
        .astype(np.int64)
        - 48
    )
    tooth = np.arange(g.ACTIONS) // 3
    rank = np.arange(g.ACTIONS) % 3
    a = cuts[:, tooth]
    b = rank[None, :] + (rank[None, :] >= a)
    return tooth * 16 + 4 * a + b, tooth * 16 + 4 * b + a


def matrix(boards):
    if (
        boards.dtype != bool
        or boards.shape != (len(boards), g.G, s.N)
        or not 0 < len(boards) <= TRAIN
    ):
        raise ValueError("Require groups with every launch on the draft and all 48 edits")
    start = boards[:, :1]
    recovered = boards[:, 1:] & ~start
    broken = start & ~boards[:, 1:]
    return recovered, broken


def labels(boards):
    """Give credit only on an improvement without regressions, regardless of the challenger."""
    recovered, broken = matrix(boards)
    added = recovered.sum(2)
    lost = broken.sum(2)
    passed = (added > 0) & (lost == 0)
    near = (added > 1) & (lost == 1)
    loss_by_condition = broken.reshape(len(broken), g.ACTIONS, 16, 8).any(axis=2)
    soft = 6 * passed.astype(np.int64) + 2 * near
    raw = 8 * passed[:, :, None].astype(np.int64) - 4 * loss_by_condition
    return soft, raw


def train_masks():
    cfg = settings()
    old.settings()
    from . import neighbor_results as reference

    path = old.TRAINING.with_name(old.TRAINING.name + ".gz")
    data = reference.archive(path, cfg["sources"][str(path)], old.LIMIT)
    words = json.loads(old.OLD.read_bytes())["train"]
    readings = [item for batch in data[: TRAIN // old.SIZE] for item in batch]
    expected = [w for word in words for w in g.edits(word)]
    if len(words) != TRAIN or [row[0] for row in readings] != expected:
        raise ValueError("Different training groups")
    if any(len(grp) != old.SIZE * g.G for grp in data[: TRAIN // old.SIZE]):
        raise ValueError("Changed training layout")
    masks = np.stack([s.flags(s.Outcome.unpack(row[1]).passed) for row in readings])
    return words, masks.reshape(TRAIN, g.G, s.N)


@dataclass(frozen=True)
class Statistics:
    """Store conditional launch counts and directional empirical outcomes for each move."""

    count: np.ndarray
    successes: np.ndarray
    passes: np.ndarray
    lost: np.ndarray
    gains: np.ndarray

    def __post_init__(self):
        measures = (self.count, self.successes, self.passes, self.lost, self.gains)
        if any(
            a.dtype != np.int64
            or a.shape != ((256,) if i < 2 else (256, s.N))
            or np.any(a < 0)
            or np.any(a > TRAIN)
            for i, a in enumerate(measures)
        ):
            raise ValueError("Expected exact substitution counts")
        if (
            (self.successes > self.count).any()
            or (self.passes > self.count[:, None]).any()
            or (self.lost > self.passes).any()
            or (self.gains + self.passes > self.count[:, None]).any()
        ):
            raise ValueError("Invalid number of lost or recovered starts")

    def pack(self):
        return {k: v.tolist() for k, v in vars(self).items()}

    @classmethod
    def unpack(cls, record):
        if set(record) != {"count", "successes", "passes", "lost", "gains"}:
            raise ValueError("Incomplete transition table")
        out = cls(**{k: np.asarray(v) for k, v in record.items()})
        if g.stamp(out.pack()) != g.stamp(record):
            raise ValueError("Use integer counts")
        return out

    def rates(self, forward, reverse):
        # Reversing an observed B -> A exchange starts with the flags at A.
        total = self.count[forward] + self.count[reverse]
        before = (
            self.passes[forward] + self.passes[reverse] + self.gains[reverse] - self.lost[reverse]
        )
        loss = self.lost[forward] + self.gains[reverse]
        gain = self.gains[forward] + self.lost[reverse]
        failed = total[..., None] - before
        if (loss > before).any() or (gain > failed).any() or np.any(self.count[forward] < 1):
            raise ValueError("Impossible or unsupported change")
        return loss / (before + ADD), gain / (failed + ADD), (loss + gain).sum(-1) / total


def tabulate(words, boards):
    recovered, broken = matrix(boards)
    n = len(words)
    if n != len(boards) or n != len(set(words)):
        raise ValueError("Fit once on each distinct parent")
    pos = keys(words)[0].reshape(-1)
    count = np.bincount(pos, minlength=256)
    hit = (recovered.any(2) & ~broken.any(2)).ravel()

    def aggregate(flags):
        z = np.zeros((256, s.N), dtype=np.int64)
        np.add.at(z, pos, flags.reshape(-1, s.N))
        return z

    return Statistics(
        count,
        np.bincount(pos[hit], minlength=256),
        aggregate(np.broadcast_to(boards[:, :1], broken.shape)),
        aggregate(broken),
        aggregate(recovered),
    )


def score_rows(stats, words, masks, geometry):
    """Score every possible replacement without observing a candidate's result."""
    n = len(words)
    if (
        not n
        or n > N
        or masks.dtype != bool
        or masks.shape != (n, s.N)
        or geometry.shape != (n, g.ACTIONS)
        or geometry.dtype != np.int64
        or np.any(geometry > 128 * SCALE)
        or np.any(geometry < -128 * SCALE)
    ):
        raise ValueError("Need one pass mask and one row of signed priors per drawing")
    out = {k: np.empty((n, g.ACTIONS), dtype=np.int64) for k in RULES[1:]}
    for i in range(0, n, 64):
        sl = slice(i, i + 64)
        mask = masks[sl, None, :]
        forward, reverse = keys(words[sl])
        loss, gain, turn = stats.rates(forward, reverse)
        survive = np.where(mask, np.log(np.maximum(FLOOR, 1 - loss)), 0.0).sum(2)
        any_recovery = 1 - np.prod(np.where(mask, 1.0, 1.0 - gain), axis=2)
        hazard = survive + np.log(np.maximum(FLOOR, any_recovery))
        base = geometry[sl] / SCALE
        out["neighbors"][sl] = geometry[sl]
        for name, val in (
            ("turnover", base - COST * turn),
            ("frequency", stats.successes[forward] / stats.count[forward]),
            ("hazard", hazard),
            ("prior", hazard + MULT * base),
        ):
            out[name][sl] = np.rint(val * SCALE).astype(np.int64)
    return out


def out_of_fold(words, boards, geometry):
    """Generate training priors with the same grouped folds as the geometric fit."""
    if len(words) != TRAIN or len(boards) != TRAIN or len(set(words)) != TRAIN:
        raise ValueError("Need the full set of training groups")
    scores = {k: np.empty((TRAIN, g.ACTIONS), dtype=np.int64) for k in RULES[1:]}
    folds = np.arange(TRAIN) % model.FOLDS
    for j in range(model.FOLDS):
        held = folds == j
        train = [word for i, word in enumerate(words) if not held[i]]
        test = words[j :: model.FOLDS]
        stats = tabulate(train, boards[~held])
        rows = score_rows(stats, test, boards[held, 0], geometry[held])
        for k, a in rows.items():
            scores[k][held] = a
    return scores


def development():
    """Replay the 512 groups, directional labels, challenge payoffs and estimates."""
    words, boards = train_masks()
    names, delta, _, _, geometry = old.replay()
    added, broken = matrix(boards)
    change = (added.astype(np.int64) - broken).reshape(TRAIN, g.ACTIONS, 16, 8).sum(2)
    if names != words or not np.array_equal(change, delta):
        raise ValueError("Changed condition order or training targets")
    recovered = added.sum(2)
    loss = broken.sum(2)
    net = recovered - loss
    wins = (loss == 0) & (recovered > 0)
    protected = wins * recovered
    soft, raw = labels(boards)
    rows = out_of_fold(words, boards, geometry)
    choices = {"table": model.table(words, net)}
    choices.update({k: a.argmax(axis=1) for k, a in rows.items()})
    idx = np.arange(TRAIN)
    detail = {}
    for k, act in choices.items():
        hit = wins[idx, act]
        detail[k] = dict(
            wins=int(hit.sum()),
            protected=int(protected[idx, act].sum()),
            improved=int((net[idx, act] > 0).sum()),
            signed=int(net[idx, act].sum()),
            broken=int(loss[idx, act].sum()),
            by_fold=hit.reshape(-1, model.FOLDS).sum(0).tolist(),
        )
    full = tabulate(words, boards)
    payload = dict(
        scores={k: a.tolist() for k, a in rows.items()},
        actions={k: v.tolist() for k, v in choices.items()},
        estimates=full.pack(),
        teacher=soft.tolist(),
        reward=raw.tolist(),
    )
    report = dict(
        version="protected-training-1",
        study=PIN,
        reader=digest(Path(__file__)),
        drafts=g.stamp(words),
        training=digest(old.TRAINING),
        payload=g.stamp(payload),
        population=TRAIN,
        options=g.ACTIONS,
        brake_pN_nm=925,
        step_fs=g.STEP,
        wins=int(wins.sum()),
        single_loss=int((soft == 2).sum()),
        possible=int(wins.any(1).sum()),
        maximum_protected=int(protected.max(1).sum()),
        folds=model.FOLDS,
        details=detail,
    )
    return report, payload


LIMIT = 14_000_000


def audit(expected=None):
    """Train only on checksummed labels, after independently re-deriving the prior."""
    from . import neighbor_results as reference

    if DEV.is_symlink() or (expected is not None and digest(DEV) != expected):
        raise ValueError("Need the registered training groups")
    doc = json.loads(DEV.read_bytes())
    tape = DEV.with_name(DEV.name + ".gz")
    payload = reference.archive(tape, doc["archive"], LIMIT)
    report, rebuilt = development()
    if (
        g.stamp(payload) != report["payload"]
        or g.stamp(rebuilt) != report["payload"]
        or digest(DEV) != g.stamp(dict(**report, archive=digest(tape)))
    ):
        raise ValueError("Changed labels or training estimates")
    return doc, payload
