"""Cross inspectors and designers at fixed physical choices on the shuffled panel.

The inspector earns avoidable loss at its selected opening. Pair inspectors
within training family, retaining every crossing of the same drawing together.
"""

from __future__ import annotations

import hashlib
import json
from itertools import permutations
from pathlib import Path

import numpy as np

from . import separate_scores as study
from .fetch import digest

s, p, d = study.s, study.p, study.d
prior = study.prior
VERSION = "cross-inspection-1"
PIN = "0be2997769ac695f75f26a09b8df66bfb7dfbc94494a432e27dd833a245d7051"
CFG = Path("configs/cross-inspection.json")
RESULT = Path("reports/cross-inspection.json")
N, UNIT = s.M, p.DIVISOR
FAMILIES = (*s.original.ARMS, "separate")
CROSS = tuple(permutations(FAMILIES, 2))
OWN = tuple((a, a) for a in FAMILIES)
VIEWS = s.original.VIEWS
VIEW = "shuffled"
SEED = 270102701
RANKS = (500, 19501)
DRAWS = 20000


def settings():
    if CFG.is_symlink() or digest(CFG) != PIN:
        raise ValueError("Changed transfer question")
    doc = json.loads(CFG.read_bytes())
    test = doc["primary"]
    sources = doc["sources"]
    if (
        doc["version"] != VERSION
        or tuple(doc["families"]) != FAMILIES
        or tuple(doc["roles"]) != p.ROLES
        or tuple(doc["stages"]) != p.STAGES
        or tuple(doc["views"]) != VIEWS
        or doc["questions"] != N
        or doc["divisor"] != UNIT
        or doc["starts_per_opening"] * d.SCALE != UNIT
        or doc["brakes"] != len(d.loads.LOADS)
        or doc["actions"] != len(d.ACTIONS)
        or doc["openings"] != p.COLS
        or doc["step_fs"] != 20
        or tuple(tuple(v) for v in test["crossed"]) != CROSS
        or test["order"] != ["inspector", "designer"]
        or test["seed"] != SEED
        or test["draws"] != DRAWS
        or tuple(test["ranks"]) != RANKS
        or test["view"] != VIEW
        or (test["designer"], test["before"], test["after"]) != ("league", "fixed", "league")
        or set(sources) != {str(q) for q in (s.original.CFG, s.CFG, s.PLAN, s.original.PRED)}
        or any(Path(q).is_symlink() or digest(Path(q)) != v for q, v in sources.items())
    ):
        raise ValueError("Changed transfer inputs, cohorts or comparisons")
    s.settings()
    return doc


def validate(forms):
    if (
        len(forms) != N
        or len(set(forms)) != N
        or [d.holes(q) for q in forms] != [pair for pair in d.PAIRS for _ in range(4)]
    ):
        raise ValueError("Need four distinct questions for each pair, in order")


def measurements(forms, records):
    validate(forms)
    games = s.task.matrix(forms, records)
    hits = np.empty_like(games)
    for j, q in enumerate(forms):
        for i, word in enumerate(d.choices(q)):
            mask = records[word].robust
            hits[j, i] = [((mask >> (8 * k)) & 255).bit_count() for k in range(16)]
    return games, hits


def vectors(old, new, model, forms):
    """Read physical actions and openings after undoing all presentation shuffles."""
    if set(old) != set(VIEWS) or set(new) != set(s.VIEWS):
        raise ValueError("Missing presentations")
    controls = s.task.controls(forms, model)
    choices = {}
    for v in VIEWS:
        if any(set(z[v]) != set(p.ROLES) for z in (old, new)):
            raise ValueError("Missing policy role")
        choices[v] = {}
        for role in p.ROLES:
            a, b = old[v][role], new[v][role]
            if set(a) != set(prior.voting.TEAMS) or set(b) != set(study.voting.TEAMS):
                raise ValueError("Missing designer or inspector")
            group = dict(a)
            group.update({"separate-" + k: b[k] for k in p.STAGES})
            group["separate-base"] = b["base"]
            if role == "designer":
                for key in ("zero", "local"):
                    group[key] = [d.ACTIONS.index(x) for x in controls[key]]
            choices[v][role] = {k: prior.original.vector(row) for k, row in group.items()}
    return choices


def summary(values):
    result = int(values.sum())
    return dict(
        total=result, mean=result / (values.size * UNIT), positive=int(np.count_nonzero(values))
    )


def change(delta, scale=1):
    if delta.dtype != np.int64 or delta.shape != (N,) or np.any(np.abs(delta) > scale * UNIT):
        raise ValueError("Expected paired differences within the registered bounds")
    total = int(delta.sum())
    return dict(
        net=total,
        mean=total / (scale * N * UNIT),
        higher=int((delta > 0).sum()),
        equal=int((delta == 0).sum()),
        lower=int((delta < 0).sum()),
    )


def interval(forms, by_pair):
    """Resample drawings within a tooth pair. Retain the sum of all six differences."""
    validate(forms)
    if (
        by_pair.dtype != np.int64
        or by_pair.shape != (len(CROSS), N)
        or (by_pair > UNIT).any()
        or (by_pair < -UNIT).any()
    ):
        raise ValueError("Expected six signed differences per drawing")
    delta = by_pair.sum(0)
    total = change(delta, len(CROSS))
    rng = np.random.default_rng(SEED)
    data = np.empty(DRAWS, np.int64)
    offsets = np.arange(len(d.PAIRS)) * 4
    for start in range(0, len(data), 250):
        ids = rng.integers(4, size=(250, len(d.PAIRS), 4), dtype=np.int64)
        data[start : start + 250] = delta[ids + offsets[None, :, None]].sum((1, 2))
    sorted_data = np.sort(data)
    low, high = (int(sorted_data[r - 1]) for r in RANKS)
    divisor = len(CROSS) * N * UNIT
    return dict(
        **total,
        view=VIEW,
        crossed=[list(pair) for pair in CROSS],
        seed=SEED,
        draws=len(data),
        ranks=list(RANKS),
        limits=[low, high],
        divisor=divisor,
        sha256=hashlib.sha256(data.astype("<i8").tobytes()).hexdigest(),
        interval=[low / divisor, high / divisor],
        benefit=total["net"] > 0 and low > 0,
    )


def table(games, hits, decisions):
    """For one presentation, cross all policies and compute uniform and oracle references."""
    if (
        set(decisions) != set(p.ROLES)
        or games.shape != (N, 16, 16)
        or games.dtype != np.int64
        or hits.dtype != np.int64
        or hits.shape != games.shape
        or np.any(hits < 0)
        or np.any(hits > 8)
        or np.any(games < 0)
        or np.any(games > hits * d.SCALE)
    ):
        raise ValueError("Invalid credits, coverage or roles")
    for group in decisions.values():
        if any(
            x.dtype != np.int64 or x.shape != (N,) or (x < 0).any() or (x > 15).any()
            for x in group.values()
        ):
            raise ValueError("Choices must be physical actions or openings")
    proposals = decisions["designer"]
    openings = decisions["inspector"]
    top = games.max(1)
    impossible = hits.max(1) == 0
    row = np.arange(N)
    matrix = {}
    grid = {}
    for name, x in proposals.items():
        chosen = games[row, x]
        regret = top - chosen
        best = regret.max(1)
        grid[name] = {}
        inspectors = {}
        for rival, y in openings.items():
            loss = regret[row, y]
            grid[name][rival] = loss
            inspectors[rival] = dict(
                **summary(loss),
                challenged=int(chosen[row, y].sum()),
                impossible=int(impossible[row, y].sum()),
                optimal_positive=int(((loss == best) & (best > 0)).sum()),
            )
        matrix[name] = dict(
            uniform=summary(regret),
            best=summary(best),
            designer_credit=int(chosen.sum()),
            inspectors=inspectors,
        )

    def matchup(a, b):
        against = grid[b + "-league"]
        fixed = a + "-fixed"
        live = a + "-league"
        supervised = a + "-supervised"
        diff = against[live] - against[fixed]
        record = dict(
            inspector=a,
            designer=b,
            fixed=summary(against[fixed]),
            league=summary(against[live]),
            supervised=summary(against[supervised]),
            same=int((openings[live] == openings[fixed]).sum()),
            compared=change(diff),
            from_supervised=change(against[live] - against[supervised]),
        )
        return record, diff

    def group(pairs):
        rows, diffs = zip(*(matchup(a, b) for a, b in pairs), strict=True)
        changes = np.stack(diffs)
        m = len(pairs)
        pooled = {k: sum(r[k]["total"] for r in rows) / (m * N * UNIT) for k in p.STAGES}
        for key, num in (("best", 1), ("uniform", 16)):
            pooled[key] = sum(matrix[b + "-league"][key]["total"] for _, b in pairs) / (
                m * N * UNIT * num
            )
        pooled.update(same=sum(r["same"] for r in rows), compared=change(changes.sum(0), m))
        return dict(rows=list(rows), pooled=pooled), changes

    crossed, by_pair = group(CROSS)
    own, _ = group(OWN)
    return dict(
        matrix=matrix,
        crossed=crossed,
        same_family=own,
        impossible=int(impossible.sum()),
        openings=int(impossible.size),
    ), by_pair


def compare(forms, old, new, games, hits, model):
    validate(forms)
    decisions = vectors(old, new, model, forms)
    result = {}
    for view, picks in decisions.items():
        panel, by_pair = table(games, hits, picks)
        result[view] = panel
        if view == VIEW:
            primary = interval(forms, by_pair)
            paired = by_pair.tolist()
            estimate = panel["crossed"]["pooled"]["compared"]
            if any(primary[k] != v for k, v in estimate.items()):
                raise ValueError("Pooled regret mismatch")
    return dict(primary=primary, paired=paired, views=result)


def load(picks, simulation):
    cfg = settings()
    pins = cfg["sources"]
    reference = pins[str(s.original.PRED)]
    old = prior.voting.locked(reference)
    new = study.voting.locked(picks)
    if (
        old["plan"] != new["plan"]
        or old["plan"] != pins[str(s.PLAN)]
        or old["job"]["fit"] != s.settings()["sources"][str(s.original.FIT)]
    ):
        raise ValueError("Different test questions or underlying players")
    report, forms, records = prior.read(simulation, reference, old)
    practice, _, _ = s.task.locked(s.original.settings()["sources"][str(p.TASKS)])
    games, hits = measurements(forms, records)
    if (
        int(games.sum()) != report["summary"]["credit"]
        or int(hits.sum()) != report["summary"]["robust"]
    ):
        raise ValueError("Changed measurements")
    return forms, old["choices"], new["choices"], games, hits, practice["model"]


def grade(picks, simulation):
    data = load(picks, simulation)
    sources = settings()["sources"]
    return dict(
        version=VERSION,
        protocol=PIN,
        choices=picks,
        simulation=simulation,
        reference=sources[str(s.original.PRED)],
        plan=sources[str(s.PLAN)],
        source={**study.source(), __name__: digest(Path(__file__))},
        **compare(*data),
    )
