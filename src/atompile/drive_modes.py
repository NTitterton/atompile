"""Account for useful work on common, gained and lost starts in Two Cuts."""

from __future__ import annotations

import json
from itertools import product
from pathlib import Path

import numpy as np

from . import brake_results as game
from . import fine_cuts as fine
from .fetch import digest

d, p, t = game.d, game.p, game.t
PIN = "3fedc1a52075a5818545ff5397d31f842f850618e3dcad6b1d92483a83f57308"
RULES = Path("configs/drive-modes.json")
PRACTICE = Path("reports/drive-training.json")
RESULT = Path("reports/drive-modes.json")
MOTORS = ("speed", "torque")
STARTS = ("moving_forward", "moving_reverse", "cold_forward", "cold_reverse")
PLAYERS = fine.PLAYERS
FIELDS = ("20fs", "joint")
BINS = {f"{a}.{b}": (i,) for i, (a, b) in enumerate(product(MOTORS, STARTS))}
BINS.update(speed=tuple(range(4)), torque=tuple(range(4, 8)), all=tuple(range(8)))


def settings():
    if RULES.is_symlink() or digest(RULES) != PIN:
        raise ValueError("Changed drive comparison")
    cfg = json.loads(RULES.read_bytes())
    if (
        cfg["version"] != "drive-modes-1"
        or cfg["drawings"] != p.TEST
        or cfg["panel"] != "test"
        or tuple(cfg["fields"]) != FIELDS
        or tuple(cfg["players"]) != PLAYERS
        or tuple(cfg["motors"]) != MOTORS
        or tuple(cfg["starts"]) != STARTS
        or cfg["scale"] != d.SCALE
        or tuple(cfg["settings_pN_nm"]) != d.loads.LOADS
        or cfg["openings"] != 16
        or tuple(product(range(16), MOTORS, STARTS)) != d.loads.CODE
    ):
        raise ValueError("Expected the original start order and arms")
    for name, pin in cfg["sources"].items():
        path = Path(name)
        if path.is_symlink() or digest(path) != pin:
            raise ValueError("Changed source " + name)
    return cfg["sources"]


def evidence(first, second=None):
    """Use the masks even for a surviving start with zero work."""
    mask = first.robust
    credit = first.rewards()
    if second is not None:
        mask &= second.robust
        credit += second.rewards()
    passed = d.s.flags(mask)
    credit[~passed] = 0
    return passed, credit


def arrays(examples, scale):
    data = list(examples)
    if not data or scale not in (d.SCALE, 2 * d.SCALE):
        raise ValueError("Missing examples or wrong units")
    flags, work = (np.stack(v) for v in zip(*data, strict=True))
    if (
        flags.shape != (len(data), 128)
        or work.shape != flags.shape
        or flags.dtype != np.bool_
        or work.dtype != np.int64
        or work.min() < 0
        or work.max() > scale
        or work[~flags].any()
    ):
        raise ValueError("Wrong start dimensions, work or masks")
    return flags.reshape(-1, 16, 8), work.reshape(-1, 16, 8)


def actor(valid, work, scale):
    credit = int(work.sum())
    return dict(robust=int(valid.sum()), credit=credit, mean=credit / (scale * valid.size))


def opportunity(valid, work):
    """Which starts differ between answers to the very same drawing?"""
    n = len(valid)
    if n % 16 or valid.ndim != 3 or valid.shape[1] != 16 or not n or valid.shape != work.shape:
        raise ValueError("Need all sixteen cuts and all openings")
    group = valid.reshape(n // 16, 16, 16, -1)
    any_pass = group.any(1)
    every = group.all(1)
    changes = (any_pass & ~every).sum((1, 2))
    return dict(
        cases=valid.size,
        **actor(valid, work, d.SCALE),
        always=int(valid.all(0).sum()),
        never=int((~valid.any(0)).sum()),
        always_within=int(every.sum()),
        never_within=int((~any_pass).sum()),
        variable_within=int(changes.sum()),
        variable_range=[int(changes.min()), int(changes.max())],
    )


def training():
    src = settings()
    doc, drawings, table = t.locked(src[str(p.TASKS)])
    rows = t.load_rows("train", doc["design"], src[str(d.FIT)], drawings["train"])
    valid, work = arrays((evidence(v) for v in rows.values()), d.SCALE)
    if not np.array_equal(work.sum(2).reshape(table.shape), table):
        raise ValueError("Practice credits disagree")
    groups = {name: opportunity(valid[..., idx], work[..., idx]) for name, idx in BINS.items()}
    return dict(version="drive-training-1", rules=PIN, source=digest(Path(__file__)), groups=groups)


def partition(left, right):
    """Count matched start identities. Credit lost is a positive cost to subtract."""
    a, x = left
    b, y = right
    if not a.shape == x.shape == b.shape == y.shape or not a.size:
        raise ValueError("Incomplete set of paired starts")
    shared = a & b
    gained = a & ~b
    lost = b & ~a
    common = int((x[shared] - y[shared]).sum())
    extra = int(x[gained].sum())
    cost = int(y[lost].sum())
    change = int(x.sum() - y.sum())
    if change != common + extra - cost:
        raise ValueError("Credit on a failed start")
    return dict(
        shared=int(shared.sum()),
        gained=int(gained.sum()),
        lost=int(lost.sum()),
        neither=int((~a & ~b).sum()),
        shared_change=common,
        gained_credit=extra,
        lost_credit=cost,
        change=change,
    )


def summaries(assignments, lookup, field):
    if field not in FIELDS or set(assignments) != set(PLAYERS):
        raise ValueError("Wrong field or arms")
    size = len(assignments["league"])
    if not size or any(len(v) != size for v in assignments.values()):
        raise ValueError("One answer per drawing per arm required")
    scale = d.SCALE * (2 if field == "joint" else 1)
    matrices = {
        name: arrays((lookup(w) for w in words), scale) for name, words in assignments.items()
    }
    groups = {}
    for key, idx in BINS.items():
        selected = {
            name: (valid[..., idx], work[..., idx]) for name, (valid, work) in matrices.items()
        }
        count = size * 16 * len(idx)
        groups[key] = dict(
            cases=count,
            divisor=count * scale,
            actors={k: actor(*v, scale) for k, v in selected.items()},
            against={k: partition(selected["league"], selected[k]) for k in PLAYERS[1:]},
        )
    return groups


def check(groups, reference, changes):
    totals = groups["all"]
    if set(groups) != set(BINS):
        raise ValueError("Missing a drive condition")
    for name in PLAYERS:
        for quantity in ("credit", "robust", "mean"):
            if reference[name][quantity] != totals["actors"][name][quantity]:
                raise ValueError("Changed player totals")
    for name in PLAYERS[1:]:
        actual = totals["against"][name]
        for parts in (MOTORS, tuple(f"{m}.{k}" for m, k in product(MOTORS, STARTS))):
            for q, value in actual.items():
                if sum(groups[g]["against"][name][q] for g in parts) != value:
                    raise ValueError("Incomplete decomposition")
        if "starts" in changes[name]:
            for q in ("shared", "gained", "lost", "neither"):
                if actual[q] != changes[name]["starts"][q]:
                    raise ValueError("Changed paired start count")
        elif (
            actual["change"] != changes[name]["credit"]
            or actual["gained"] - actual["lost"] != changes[name]["robust_change"]
        ):
            raise ValueError("Changed paired credit or coverage")


def describe(results, refinement):
    src = settings()
    first = d.read(p.RESULTS, results)
    later = d.read(fine.RESULT, refinement)
    plan = fine.locked(later["choices"], deep=True)
    if (
        first["version"] != "brake-results-1"
        or later["version"] != "fine-cuts-1"
        or first["votes"] != plan["ballot"]
        or first["test"] != later["test"]
        or first["challenges"] != plan["tasks"]
        or plan["tasks"] != src[str(p.TASKS)]
        or first["design"] != plan["design"]
        or later["protocol"] != fine.PIN
    ):
        raise ValueError("Different five-brake comparison")
    assignments = {
        k: [d.complete(q["draft"], q["choices"][k]) for q in plan["drawings"]] for k in PLAYERS
    }
    coarse = t.load_rows(
        "test",
        plan["design"],
        first["test"],
        [q["draft"] for q in plan["drawings"]],
        plan["ballot"],
    )
    fine_rows = d.read(fine.TAPE, later["archive"], fine.MAX, packed=True)
    if set(fine_rows) != set(plan["measure"]) or any(
        set(v) != set(fine.transfer.PANELS) for v in fine_rows.values()
    ):
        raise ValueError("Wrong fine screen inventory")

    def refined(word):
        return evidence(*(t.score.Result.unpack(fine_rows[word][k]) for k in fine.transfer.PANELS))

    fields = {
        "20fs": summaries(assignments, lambda w: evidence(coarse[w]), "20fs"),
        "joint": summaries(assignments, refined, "joint"),
    }
    test = first["panels"]["test"]
    check(fields["20fs"], test["actors"], test["deltas"])
    for name, groups in fields.items():
        data = later["scores"][name]
        check(groups, data["players"], data["against"])
    return dict(
        version="drive-modes-1",
        rules=PIN,
        source=digest(Path(__file__)),
        results=results,
        refinement=refinement,
        ballot=plan["ballot"],
        questions=len(plan["drawings"]),
        fields=fields,
    )
