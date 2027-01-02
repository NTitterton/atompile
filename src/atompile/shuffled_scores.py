"""Inspect shuffled policies on a common 20 fs launch record for every action."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from . import eight_fields as grid
from . import marker_scores as original
from . import shuffled_choices as voting
from .fetch import digest

s, d, p = voting.study, voting.d, voting.p
N, UNIT = s.M, s.SCALE
MODE = "coarse"
FIELD = "shuffled-gears-1"
VERSION = "shuffled-scores-1"
WIDTH = 16
LEAGUES = ("original-league", "mixed-league")
LIM = 23_000_000


def source():
    modules = (voting, s, s.task, grid, grid.score, p, d, original)
    return {
        **{m.__name__: digest(Path(m.__file__)) for m in modules},
        __name__: digest(Path(__file__)),
    }


def roster(forms):
    all_words = s.r.words(forms, N)
    wheels = sorted({*all_words, d.REFERENCE})
    if (
        len(wheels) != 7681
        or len({s.r.e.cycle(w) for w in wheels}) != 7681
        or [d.holes(q) for q in forms] != [pair for pair in d.PAIRS for _ in range(4)]
        or any(w.count("0") >= 14 for w in all_words)
    ):
        raise ValueError("Repeated wheel, site pair or calibration")
    return wheels


def panel(data, forms):
    decoded = grid.decode(MODE, data, roster(forms))
    control = grid.quality(MODE, decoded[d.REFERENCE])
    summary = grid.totals(MODE, decoded)
    trial = {w: v["20fs"] for w, v in decoded.items() if w != d.REFERENCE}
    launches = summary["launches"] - 640
    if launches != 4_915_200:
        raise ValueError("Expected all five brakes and all starts")
    return dict(
        all_wheels=summary,
        control=d.REFERENCE,
        launches=launches,
        repeat=launches,
        starts=len(trial) * 128,
        robust=summary["robust"] - control["robust"],
        credit=summary["credit"] - control["credit"],
        wheels=len(trial),
    ), trial


def read(pin, choices, answers):
    report = d.read(s.GEARS, pin)
    job = report["job"]
    questions = answers["plan"]
    forms = s.fresh(questions)
    old = d.read(d.PLAN, s.settings()["sources"][str(d.PLAN)])
    calibration = d.read(d.CONTROL, old["calibration"])
    if (
        report["version"] != FIELD
        or job["mode"] != MODE
        or job["protocol"] != s.PIN
        or job["plan"] != questions
        or job["choices"] != choices
        or job["source"] != source()
        or digest(s.PRED) != choices
        or job["roster"] != d.stamp(roster(forms))
        or job["size"] != 128
        or calibration["code"] != job["solver"]
    ):
        raise ValueError("Changed trial, answers or wheel inventory")
    data = d.read(s.HISTORY, report["archive"], LIM, packed=True)
    stats, drawings = panel(data, forms)
    if data[d.REFERENCE]["20fs"][2] != calibration["wheels"][d.REFERENCE]["traces"]["20fs"]:
        raise ValueError("Control contact trajectory changed")
    if d.stamp(data) != report["payload"] or d.encode(stats) != d.encode(report["summary"]):
        raise ValueError("Changed launch summaries")
    return report, forms, drawings


def stability(x, y, role):
    """Compare the list and its mirror using the two physical mappings."""
    r = p.ROLES.index(role)
    inverse = np.argsort(s.indices("test", "shuffled")[:, r, :], axis=1)
    row = np.arange(N)
    left, right = original.vector(x), original.vector(y)
    keep = left == right
    before = inverse[row, left]
    after = inverse[row, right]
    match = before == (15 - after) if role == "designer" else before == after
    same = int(keep.sum())
    pos = int(match.sum())
    other = int((~(keep | match)).sum())
    if (r == 0 and (keep & match).any()) or (r == 1 and (keep != match).any()):
        raise ValueError("Permutation and positions disagree")
    report = dict(answer=same, position=pos, neither=other, changed=N - same)
    if r == 0:
        report.update(net=same - pos, mean=(same - pos) / N)
    return report


def interval(questions, delta, cfg):
    if (
        delta.dtype != np.int64
        or delta.shape != (N,)
        or (delta > UNIT).any()
        or (delta < -UNIT).any()
        or len(set(questions)) != N
        or [d.holes(q) for q in questions] != [k for k in d.PAIRS for _ in range(4)]
        or cfg["seed"] != 270102504
        or cfg["draws"] != 20000
        or cfg["ranks"] != [500, 19501]
    ):
        raise ValueError("Use bounded paired credits and complete question groups")
    gen = np.random.default_rng(cfg["seed"])
    data = np.empty(cfg["draws"], np.int64)
    locations = np.arange(120) * 4
    for first in range(0, len(data), 250):
        batch = data[first : first + 250]
        ids = gen.integers(4, size=(len(batch), 120, 4), dtype=np.int64)
        batch[:] = delta[locations[None, :, None] + ids].sum((1, 2))
    ordered = np.sort(data)
    a, b = [int(ordered[i - 1]) for i in cfg["ranks"]]
    divisor = UNIT * N
    total = int(delta.sum())
    return dict(
        seed=cfg["seed"],
        draws=len(data),
        ranks=cfg["ranks"],
        divisor=divisor,
        sha256=hashlib.sha256(data.astype("<i8").tobytes()).hexdigest(),
        limits=[a, b],
        interval=[a / divisor, b / divisor],
        net=total,
        mean=total / divisor,
        higher=int((delta > 0).sum()),
        equal=int((delta == 0).sum()),
        lower=int((delta < 0).sum()),
        benefit=total > 0 and a > 0,
    )


def selected(indices, credits, counts):
    row = np.arange(N)
    x = original.vector(indices)
    score = credits[row, x]
    return dict(
        credit=int(score.sum()),
        mean=int(score.sum()) / (N * UNIT),
        robust=int(counts[row, x].sum()),
        optimal=int((score == credits.max(1)).sum()),
    )


def compare(forms, choices, games, counts, model):
    spec = s.settings()["primary"]
    if (
        set(choices) != set(s.VIEWS)
        or spec["role"] != "designer"
        or spec["view"] != "shuffled"
        or spec["phase"] != "league"
    ):
        raise ValueError("Unexpected comparisons")
    results = {}
    for view in s.VIEWS:
        records = choices[view]
        if set(records) != set(p.ROLES) or any(
            set(g) != set(voting.TEAMS) for g in records.values()
        ):
            raise ValueError("Required all seven policies in both roles")
        results[view] = {
            k: original.performance(records["designer"][k], records["inspector"][k], games, counts)
            for k in voting.TEAMS
        }
    credit = games.sum(2)
    control = s.task.controls(forms, model)
    indices = {k: [d.ACTIONS.index(v) for v in control[k]] for k in ("zero", "local")}
    indices["oracle"] = credit.argmax(1).tolist()
    reference = {k: selected(z, credit, counts) for k, z in indices.items()}
    reference["uniform"] = dict(
        mean=int(credit.sum()) / (N * 16 * UNIT), expected_robust=int(counts.sum()) / 16
    )
    stay = {
        role: {
            k: stability(choices["shuffled"][role][k], choices["mirrored"][role][k], role)
            for k in voting.TEAMS
        }
        for role in p.ROLES
    }
    x = choices["shuffled"]["designer"]
    a, b = LEAGUES
    order = np.arange(N)
    delta = credit[order, x[b]] - credit[order, x[a]]
    before, after = results["shuffled"][a], results["shuffled"][b]
    primary = interval(forms, delta, spec)
    if primary["net"] != after["credit"] - before["credit"]:
        raise ValueError("Disagreement on primary effect")
    primary.update(
        robust=after["robust"] - before["robust"], same=int((np.asarray(x[a]) == x[b]).sum())
    )
    return dict(
        primary=primary,
        paired=delta.tolist(),
        controls=reference,
        indices=indices,
        views=results,
        retention=stay,
    )


def grade(pin, simulation):
    answers = voting.locked(pin)
    report, forms, records = read(simulation, pin, answers)
    cfg = s.settings()["sources"]
    practice, _, _ = s.task.locked(cfg[str(p.TASKS)])
    games = s.task.matrix(forms, records)
    counts = np.asarray(
        [[records[w].robust.bit_count() for w in d.choices(q)] for q in forms], np.int64
    )
    if (
        int(games.sum()) != report["summary"]["credit"]
        or int(counts.sum()) != report["summary"]["robust"]
    ):
        raise ValueError("Different all-question credits")
    result = compare(forms, answers["choices"], games, counts, practice["model"])
    return dict(
        version=VERSION,
        protocol=s.PIN,
        source=source(),
        plan=answers["plan"],
        simulation=simulation,
        choices=pin,
        **result,
    )
