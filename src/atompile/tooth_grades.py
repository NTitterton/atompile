"""Ask frozen designers to forecast measured pass or fail outcomes for new gear starts."""

from __future__ import annotations

import json
from itertools import product
from pathlib import Path

import numpy as np

from . import paired_queries as paired
from . import three_neighbors as experiment
from .fetch import digest

d, p, old = paired.d, paired.p, experiment.old
PIN = "3a99b73b99883386752ed3c61611ee6a836951724d9e578d97dce62f941acbac"
CFG = Path("configs/tooth-grades.json")
TOKEN = Path("reports/tooth-prompts.json")
READOUT = Path("reports/tooth-forecasts.json")
RAW = d.archive(READOUT)
RESULT = Path("reports/tooth-grades.json")
MODES = ("examples", "rule")
SUPPORT = ("000", "011", "101", "112", "201", "210", "303", "313")
DESIGNERS = tuple(k for k in p.names() if k == "base" or k.startswith("designer-"))
VOTES = ("base", *p.STAGES)
N = 192
GROUPS = 4
SCALE = 1_000_000
TRIPLES = experiment.CODES
LOADS = tuple(old.LOADS[i] for i in experiment.RATINGS)
FORMS = tuple(product(MODES, range(16), range(3), "01", (1, 0), ("forward", "backward")))
COUNT = 16 * 32 * 3


def settings():
    if CFG.is_symlink() or digest(CFG) != PIN:
        raise ValueError("Changed forecast convention")
    cfg = json.loads(CFG.read_text())
    if (
        cfg["version"] != "tooth-grades-1"
        or tuple(cfg["seeds"]) != p.SEEDS
        or tuple(cfg["brakes"]) != LOADS
        or tuple(cfg["models"]) != VOTES
        or tuple(cfg["support"]) != SUPPORT
        or cfg["scale"] != SCALE
        or cfg["group_size"] != N
        or cfg["context_count"] != len(FORMS)
        or len(FORMS) != N * GROUPS
        or cfg["questions"] != COUNT
        or any(
            Path(name).is_symlink() or digest(Path(name)) != pin
            for name, pin in cfg["sources"].items()
        )
    ):
        raise ValueError("Different players, prompts or procedures")
    return cfg


def examples():
    """Every item must have a consistent recorded outcome on all earlier occurrences."""
    tags = experiment.settings()["sources"]
    plan = d.read(old.PLAN, tags[str(old.PLAN)])
    known = d.read(old.RAW, tags[str(old.RAW)], 36_000_000, packed=True)
    prior = {(k, i): [] for k in SUPPORT for i in experiment.RATINGS}
    for group in plan["assignments"]:
        for w in group:
            triple = w[8:11]
            if triple not in SUPPORT:
                continue
            rows = {tuple(row["key"]): row["ok"] for row in known[w]}
            for i, _, h in experiment.JOBS:
                prior[triple, i].append(rows[i, 0, h])
    if any(
        not values or any(type(b) is not bool for b in values) or len(set(values)) != 1
        for values in prior.values()
    ):
        raise ValueError("Missing or inconsistent earlier example")
    return {k: [prior[k, i][0] for i in experiment.RATINGS] for k in SUPPORT}


def question(form, template, history):
    mode, _, load, b, yes, order = form
    if form not in FORMS or set(history) != set(SUPPORT):
        raise ValueError("Unknown intervention")
    experiment.variants(template)
    wheel = template[:8] + "X" + b + "Y" + template[11:]
    examples = " ".join(w + "=" + str(yes if history[w][load] else 1 - yes) for w in SUPPORT)
    extra = ""
    if mode == "rule":
        extra = (
            " The proposed rule predicts a pass if C is 2 or 3. Also pass when C is 1 and B is 0 "
            "and either the brake is 925 or the brake is 925.925 and A is 2. Otherwise fail."
        )
    prompt = (
        f"Predict a reverse start from rest for a 16-tooth carbon gear. Fixed speed drive, opening 0, brake rating {LOADS[load]} pN nm."
        " A pass requires both 5 and 1.25 fs tests to pass."
        f" Wheel {wheel}. Each option ABC gives the cuts at sites 8, 9, 10 in order, numbered from zero."
        f" X takes A, site 9 keeps {b}, Y takes C."
        f" Use {yes} for pass and {1 - yes} for fail. Earlier wheels at this brake gave {examples}."
        f"{extra} Predict the digit immediately after each equals sign."
    )
    options = [a + b + c for a, c in product("0123", repeat=2)]
    if order == "backward":
        options.reverse()
    return prompt, [" " + w + "=" for w in options]


def questions(templates):
    if len(templates) != 16 or len(set(templates)) != 16:
        raise ValueError("All backgrounds required")
    known = examples()
    prompts = [question(f, templates[f[1]], known) for f in FORMS]
    if len(set(d.stamp(v) for v in prompts)) != len(FORMS):
        raise ValueError("Repeated test prompt")
    return prompts


def load(pin):
    settings()
    doc = d.read(experiment.PLAN, pin)
    experiment.names(doc)
    return doc["templates"]


def keys(group):
    return [group] if group == "base" else [f"designer-{group}-{seed}" for seed in p.SEEDS]


def margins(z):
    """Positive score favors the digit 1. Convert each binary32 input before subtraction."""
    if (
        z.shape != (len(FORMS), 32)
        or z.dtype != np.float32
        or not np.isfinite(z).all()
        or np.abs(z).max() > 1e4
    ):
        raise ValueError("Unexpected logits")
    score = z[:, 1::2].astype(np.float64) - z[:, ::2].astype(np.float64)
    return np.rint(score * SCALE).astype(np.int64)


def forecast(scores):
    if set(scores) != set(DESIGNERS):
        raise ValueError("Need all 10 sets of scores")
    values = {k: margins(v) for k, v in scores.items()}
    panels = {}
    for group in VOTES:
        votes = sum(values[key] for key in keys(group))
        result = {name: np.zeros((16, 32, 3, 2, 2), np.int64) for name in MODES}
        for i, (mode, j, load, b, yes, ordering) in enumerate(FORMS):
            rev = int(ordering == "backward")
            options = [k for k, triple in enumerate(TRIPLES) if triple[1] == b]
            result[mode][j, options, load, yes, rev] = votes[i, :: -1 if rev else 1] * (2 * yes - 1)
        row = {}
        for name, grid in result.items():
            full = grid.sum(axis=(3, 4))
            row[name] = dict(
                totals=full.reshape(-1).tolist(),
                answers="".join("1" if x > 0 else "0" for x in full.reshape(-1)),
                by_label=[int((z > 0).sum()) for z in np.moveaxis(grid.sum(4), 3, 0)],
                by_order=[int((z > 0).sum()) for z in np.moveaxis(grid.sum(3), 3, 0)],
                label_changes=int(
                    ((grid[:, :, :, 1, :].sum(3) > 0) != (grid[:, :, :, 0, :].sum(3) > 0)).sum()
                ),
                order_changes=int(
                    ((grid[:, :, :, :, 1].sum(3) > 0) != (grid[:, :, :, :, 0].sum(3) > 0)).sum()
                ),
                ties=int((full == 0).sum()),
                passes=int((full > 0).sum()),
            )
        panels[group] = row
    return panels


def receipt(job, groups, raw, checks, pin):
    cfg = settings()
    prompts = questions(load(job["plan"]))
    tokens = d.read(TOKEN, job["tokens"])
    if (
        job["protocol"] != PIN
        or job["fit"] != cfg["sources"][str(p.FIT)]
        or len(groups) != GROUPS
        or tokens["groups"] != groups
        or tokens["plan"] != job["plan"]
        or tokens["prompts"] != d.stamp(prompts)
        or tokens["protocol"] != PIN
        or job["source"] != digest(Path(__file__))
        or not d.fingerprint(pin)
    ):
        raise ValueError("Unregistered questions or players")
    training = d.read(p.FIT, job["fit"])["run"]["seeds"]
    expected = {
        f"designer-{phase}-{seed}": training[str(seed)][phase]["adapters"]["designer"]
        for seed in p.SEEDS
        for phase in p.STAGES
    }
    if job["weights"] != expected:
        raise ValueError("Wrong player files")
    scores = paired.verify(job, groups, DESIGNERS, raw, checks)
    return dict(
        version="tooth-forecasts-1",
        job=job,
        checks=checks,
        raw=pin,
        readouts=len(FORMS) * 32 * len(DESIGNERS),
        decisions=COUNT * len(MODES) * len(VOTES),
        panels=forecast(scores),
    )


def locked(pin):
    report = d.read(READOUT, pin)
    raw = d.read(RAW, report["raw"], paired.LIMIT, packed=True)
    job = report["job"]
    groups = d.read(TOKEN, job["tokens"])["groups"]
    expected = receipt(job, groups, raw, report["checks"], report["raw"])
    if d.encode(report) != d.encode(expected):
        raise ValueError("Different forecasts")
    return report
