"""Reproduce the 35 schedules on the three repair ballots, then join by carbon identity."""

from __future__ import annotations

import base64
from pathlib import Path

import numpy as np

from . import miss_inputs as q
from . import miss_results as results
from .fetch import digest
from .torque_bids import fingerprint, stamp, write

m, p = q.m, q.p
c = m.c
CHOICES = Path("reports/miss-transfer.json")
RESULT = Path("reports/miss-checks.json")
LIMIT = 1_000_000
TOTAL = len(c.order(False)) * q.N * p.COLS * 2


def source():
    paths = (
        Path(__file__),
        Path(q.__file__),
        Path(results.__file__),
        Path("src/nanollm/workshop/miss_players.py"),
        Path("scripts/workshop/miss_transfer.py"),
    )
    if any(f.is_symlink() or not f.is_file() for f in paths):
        raise ValueError("Need original source")
    return {**m.source(), **{f.parent.name + "/" + f.name: digest(f) for f in paths}}


def board(pin):
    doc = m.checked(q.BOARD, pin, 140_000)
    inputs, _ = q.inputs(doc["panel"]["screen"])
    tokens = m.checked(p.TOKENS, q.TOKENS)["groups"]["train"]["0"]
    job = doc["training"]
    if (
        doc["version"] != "miss-questions-1"
        or doc["protocol"] != m.PIN
        or doc["reader"] != source()
        or p.encode(doc["panel"]) != p.encode(inputs)
        or doc["labels"] != list(p.LABELS)
        or doc["shifts"] != list(p.SHIFTS)
        or doc["tokenizer"] != tokens["tokenizer"]
        or doc["revision"] != tokens["revision"]
        or doc["microbatch"] != tokens["microbatch"]
        or doc["final_batch"] != p.GROUP
        or job["protocol"] != p.PIN
        or job["plan"] != m.settings()["sources"][str(p.PLAN)]
        or job["training"] != q.FIT
        or digest(p.FIT) != q.FIT
        or any(job["code"][k] != v for k, v in c.source().items())
    ):
        raise ValueError("Changed repair questions")
    item = doc["tokens"]
    if (
        item["vocabulary"] != tokens["tokens"]["vocabulary"]
        or item["used"] != 255
        or item["width"] != 384
        or item["queries"] != 8
        or item["tokens"] != q.N * 255
        or item["rows"] != q.N
        or item["bytes"] != q.N * 384 * 2880 * 2
        or not all(fingerprint(item[k]) for k in ("inputs", "positions", "prompts"))
    ):
        raise ValueError("Different signed contexts")
    return doc


def context(pin, doc):
    return dict(
        protocol=m.PIN,
        board=pin,
        mode="repair",
        part=0,
        **{k: doc[k] for k in ("revision", "tokenizer", "microbatch", "final_batch", "tokens")},
    )


def pack(values):
    if set(values) != set(c.order(False)):
        raise ValueError("Need all 19 players")
    tape = {}
    for k, a in values.items():
        if (
            not isinstance(a, np.ndarray)
            or a.dtype != np.float32
            or a.shape != (q.N, 2 * p.COLS)
            or not np.isfinite(a).all()
        ):
            raise ValueError("Missing or nonfinite logits")
        tape[k] = base64.b64encode(np.ascontiguousarray(a, dtype="<f4").tobytes()).decode("ascii")
    return tape


def unpack(tape):
    if set(tape) != set(c.order(False)) or any(
        not isinstance(s, str) or len(s) > 24000 for s in tape.values()
    ):
        raise ValueError("Different model roster or scores")
    data = {
        k: np.frombuffer(base64.b64decode(v, validate=True), "<f4").reshape(-1, 2 * p.COLS)
        for k, v in tape.items()
    }
    if pack(data) != tape:
        raise ValueError("Noncanonical logits")
    return data


def inspect(note, pin, doc, reverse, tape):
    prefix = note["prefix"]
    if (
        not fingerprint(prefix["sha256"])
        or prefix["plan"] != context(pin, doc)
        or note["order"] != c.order(reverse)
        or note["raw"] != stamp(tape)
        or not 0 < prefix["seconds"] <= note["seconds"] < float("inf")
    ):
        raise ValueError("Different model order, prefix receipt or logits")


def decide(rows, raw, training):
    """Same four views, seed averaging and rounding as the original archive."""
    coef, rate = c.rules.fit(training)
    estimates = c.rules.predict(rows, coef, rate)
    angles = c.rules.views(rows)
    base = np.tile(raw["base"], (1, 2))
    forecast = {"base": c.rules.bernoulli(c.game.split(base)[0])}
    inspect_weight = {}
    for stage in p.STAGES:
        for seed in p.SEEDS:
            name = f"{stage}-{seed}"
            pair = np.concatenate([raw[role + "-" + name] for role in c.ROLES], axis=1)
            f, i = c.game.policies(pair, base, angles)
            forecast[name] = c.rules.bernoulli(f)
            inspect_weight[name] = np.exp(i)
        for table in (forecast, inspect_weight):
            table[stage] = np.mean([table[f"{stage}-{k}"] for k in p.SEEDS], axis=0)

    def fold(scores):
        return {k: c.rules.physical(a).mean(axis=1) for k, a in scores.items()}

    def encode(scores):
        return {k: v.round(11).tolist() for k, v in scores.items()}

    return dict(
        names=[row["name"] for row in rows],
        signs=list(p.LABELS),
        probabilities=encode(estimates | fold(forecast)),
        inspection=encode(fold(inspect_weight)),
    )


def restore(rows, prior, values, ids, control, original):
    _, indices, known = q.deck(rows, prior["evaluation"])
    if ids != indices or control != known:
        raise ValueError("Reordered control or transfer case")
    start = len(set(indices))
    use = np.asarray(indices)
    back = np.asarray(known)
    cols = len(p.SHIFTS)
    width = 2 * p.COLS
    panel = {}
    for method in c.order(False):
        out = values[method].reshape(q.ROWS, cols, width)
        ref = original[method].reshape(p.TEST, cols, width)[back]
        if out[start:].tobytes() != ref.tobytes():
            raise ValueError("Different archived control logits")
        panel[method] = out[use].reshape(len(use) * cols, width)
    return panel


def receipt(pin, doc, tape, runs):
    if len(runs) != 2 or runs[0]["prefix"]["sha256"] != runs[1]["prefix"]["sha256"]:
        raise ValueError("Need matching prefix traversals")
    for note, reverse in zip(runs, (False, True), strict=True):
        inspect(note, pin, doc, reverse, tape)
    values = unpack(tape)
    data = doc["panel"]
    rows = data["cases"]
    prior, schedules = m.locked(q.SCHEDULE)
    pred = m.checked(p.PRED, schedules["inputs"][str(p.PRED)])
    original = c.unpack(c.read_archive(pred["archive"]))
    panel = restore(rows, prior, values, data["index"], data["control"], original)
    decisions = decide(rows, panel, prior["training"])
    orders = m.schedules(rows, decisions, schedules["history"])
    return dict(
        version="miss-transfer-1",
        protocol=m.PIN,
        questions=pin,
        reader=source(),
        scores=TOTAL,
        checked=len(data["control"]) * TOTAL // q.ROWS,
        cases=len(rows),
        unique=len(set(data["index"])),
        sources=data["sources"],
        forecasts=decisions,
        schedule=m.describe(rows, orders),
        runs=runs,
        readouts=tape,
    )


def recover(plan, picks):
    doc = board(plan)
    vote = m.checked(CHOICES, picks, LIMIT)
    if p.encode(receipt(plan, doc, vote["readouts"], vote["runs"])) != CHOICES.read_bytes():
        raise ValueError("Different repair schedules")
    return doc["panel"], vote


def identify(rows, key, source, report):
    subset = {r["membership"][key]["name"]: r for r in rows if key in r["membership"]}
    if (
        report["version"] != key + "-1"
        or any(report[k] != v for k, v in source.items())
        or any(set(report[k]) != set(subset) for k in ("drawings", "jobs", "results"))
        or report["nominal_pN_nm"] != 1070
        or not 0 < report["states"] == report["repeated"]
    ):
        raise ValueError("Different or incomplete repair results")
    truth = {}
    for name, row in subset.items():
        carbon = row["carbon_sha256"]
        paths = row["membership"][key]["paths"]
        drawing = report["drawings"][name]
        job = report["jobs"][name]
        body = report["results"][name]
        angles = {k: t["estimate_mdeg"] for k, t in body["directions"].items()}
        if (
            any(d["carbon_sha256"] != carbon or d["paths"] != paths for d in (drawing, job))
            or drawing["mass_mDa"] != body["mass_mDa"]
            or body["fallback"] is not row["fallback"]
            or p.features(body["mass_mDa"], body["nominal_pN_nm"], angles) != row["inputs"]
        ):
            raise ValueError("Different carbon, mass or spring calculation")
        truth[carbon] = results.labels(body)
    return truth


def scores(panel, vote, docs):
    rows = panel["cases"]
    if set(docs) != set(q.STUDIES) or vote["schedule"]["names"] != [r["name"] for r in rows]:
        raise ValueError("Missing group or changed schedule order")
    labels = {}
    groups = {}
    for key in q.STUDIES:
        found = identify(rows, key, panel["sources"][key], docs[key])
        for carbon, why in found.items():
            if labels.setdefault(carbon, why) != why:
                raise ValueError("Contradictory shared load outcomes")
        groups[key] = [i for i, r in enumerate(rows) if key in r["membership"]]
    truth = [labels[r["carbon_sha256"]] for r in rows]
    data = results.evaluate(vote["schedule"]["orders"], truth, groups)
    y = np.asarray([[int(v == "pass") for v in case] for case in truth])
    data["brier"] = {
        k: {
            a: round(float(np.mean((np.asarray(v)[idx] - y[idx]) ** 2)), 11)
            for a, v in vote["forecasts"]["probabilities"].items()
        }
        for k, idx in ({"all": list(range(len(y)))} | groups).items()
    }
    return data


def grade(plan, picks, pins):
    # Check all decisions before opening any of the three force reports.
    panel, vote = recover(plan, picks)
    if set(pins) != set(q.STUDIES):
        raise ValueError("Require all three force reports")
    docs = {k: m.checked(Path("reports") / (k + ".json"), pins[k]) for k in q.STUDIES}
    outcome = scores(panel, vote, docs)
    return dict(
        version="miss-checks-1",
        protocol=m.PIN,
        questions=plan,
        schedules=picks,
        reader=source(),
        loads=pins,
        names=vote["schedule"]["names"],
        **outcome,
    )


def record(path, doc, verify):
    if not verify:
        write(path, doc, LIMIT)
    if path.is_symlink() or path.read_bytes() != p.encode(doc):
        raise ValueError("Different reader output")
    print(path.name, digest(path))
