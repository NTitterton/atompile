"""Score every registered eight-path program without its solved response."""

from __future__ import annotations

import hashlib
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import bridge_choices as readouts
from .fetch import digest

p = readouts.p
b = p.tb
PICKS = Path("reports/bridge-choices.json")
CLAIMS = Path("reports/bridge-rankings.json.gz")
FORCE = ("gain", "single", "pair", "ridge", "native", *p.STAGES)
REFINE = ("pair", "league")
SEPARATE = tuple(f"{phase}-{i}" for phase in p.STAGES for i in p.SEEDS)
METHODS = FORCE + SEPARATE
CHALLENGE = METHODS[1:]
RIDGE = 32
KEEP = 8
DRAW = 1024
CHUNK = 8192
RECHECK = 3119
LIMIT = 24_000_000
VOTE_BYTES = 1_200_000


def settings():
    cfg = p.settings()
    if (
        tuple(cfg["force_methods"]) != FORCE
        or tuple(cfg["refine_methods"]) != REFINE
        or cfg["ridge"] != RIDGE
        or cfg["sample_count"] != DRAW
        or cfg["shortlist"] != KEEP
        or cfg["salt"] != p.SALT
    ):
        raise ValueError("Changed bridge search")
    return cfg


def source():
    return {**readouts.source(), __name__: digest(Path(__file__))}


def normal(bank, width=p.ACTIVE):
    """Form exact integer normal equations without a drawings-by-terms dense matrix."""
    j = bank.terms
    if (
        j.shape != (len(bank), p.WEIGHTS)
        or j.dtype.kind != "i"
        or j.min() < 0
        or j.max() >= width
        or len(bank) > 100000
        or np.any(np.diff(np.sort(j, axis=1), axis=1) == 0)
        or any(
            v.dtype.kind != "i"
            or v.shape != (len(bank), 4)
            or v.min() < p.MINIMUM
            or v.max() > -p.MINIMUM
            for v in (bank.prior, bank.margin)
        )
    ):
        raise ValueError("Invalid training indicators or margins")
    xx = np.eye(width, dtype=np.int64) * RIDGE
    xy = np.zeros((width, 4), np.int64)
    residual = bank.margin - bank.prior
    for column in j.T:
        np.add.at(xx, (column[:, None], j), 1)
        np.add.at(xy, column, residual)
    return xx, xy


def fit_ridge(bank, coefficients=None, *, width=p.ACTIVE):
    """Coefficients use the same 1e-8 millidegree units as the margins."""
    xx, xy = normal(bank, width)
    gram = xx.astype(np.float64)
    fit = (
        np.linalg.solve(gram, xy) if coefficients is None else np.asarray(coefficients, np.float64)
    )
    if (
        fit.shape != (width, 4)
        or not np.isfinite(fit).all()
        or np.max(np.abs(fit)) > 1e12
        or np.abs(gram @ fit - xy).max() > 1
    ):
        raise ValueError("Ridge solution does not satisfy the normal equations")
    return fit


def correction(tables):
    """The neutral model has a direct score. Trained models adjust a physics estimate."""
    if set(tables) != {"base", *SEPARATE}:
        raise ValueError("Missing paired player")
    base = tables["base"]
    scores = {k: p.adjustments(tables[k], base) for k in SEPARATE}
    z = base[: p.ACTIVE].astype(np.float64)
    scores["native"] = np.column_stack((z[:, 0] - z[:, 1], z[:, 2:]))
    for phase in p.STAGES:
        scores[phase] = np.mean([scores[f"{phase}-{s}"] for s in p.SEEDS], axis=0)
    if not all(np.isfinite(a).all() for a in scores.values()):
        raise ValueError("Nonfinite correction")
    return scores


@dataclass(frozen=True)
class Model:
    features: dict
    network: tuple
    markers: np.ndarray
    gain: np.ndarray
    ridge: np.ndarray
    weights: dict


def model(note, bank, tables, coefficients=None):
    f = note["features"]
    return Model(
        f,
        b.arrays(note),
        p.pair_map(f),
        np.array([side * energy for side, *_, energy in f["chains"]], np.int64),
        fit_ridge(bank, coefficients),
        correction(tables),
    )


def rounded(x):
    if not np.isfinite(x).all() or np.max(np.abs(x)) > 8.0e18:
        raise ValueError("Invalid program scores")
    return np.rint(x).astype(np.int64)


def policy(model, codes, *, attacks=False):
    """Compute signed integer rankings, and optionally the 0-based challenger axes."""
    if codes.ndim != 2 or codes.shape[1] != 8:
        raise ValueError("Expected eight edits")
    index = p.terms(model.markers, codes)
    one, two = b.factors(model.network, model.features, codes)
    prior = two.clip(p.MINIMUM, -p.MINIMUM)
    ridge = rounded(prior + model.ridge[index].sum(1) * (p.WEIGHTS / p.NEW))
    scores = {"gain": model.gain[codes].sum(1)}
    axes = {}
    for k, v in (("single", one), ("pair", two), ("ridge", ridge)):
        scores[k] = v.min(1)
        if attacks:
            axes[k] = v.argmin(1)
    baseline = prior.min(1) / (p.UNIT * p.TEMP)
    if attacks:
        adversary = -prior / (p.UNIT * p.TEMP)
    for k, flag in model.weights.items():
        if attacks:
            mean = p.aggregation(index, flag)
            d = mean[:, 0]
            c = mean[:, 1:]
            axes[k] = (c if k == "native" else adversary + c).argmax(1)
        else:
            # Match the reduction order of the full table, including at exact ties.
            d = np.zeros(len(index), np.float64)
            for term in index.T:
                d += flag[term, 0]
            d /= p.NEW
        scores[k] = rounded((d if k == "native" else baseline + d) * p.UNIT)
    if set(scores) != set(METHODS) or (attacks and set(axes) != set(CHALLENGE)):
        raise ValueError("Missing method")
    return scores, axes


def evaluate(model, codes, chunk):
    if type(chunk) is not int or not 0 < chunk <= 2 * CHUNK or not len(codes):
        raise ValueError("Bad ranking chunk size")
    ranked = np.empty((len(METHODS), len(codes)), np.int64)
    for pos in range(0, len(codes), chunk):
        section = slice(pos, pos + chunk)
        scores, _ = policy(model, codes[section])
        for j, k in enumerate(METHODS):
            ranked[j, section] = scores[k]
    return ranked


def rank(scores):
    if (
        scores.ndim != 1
        or scores.dtype != np.int64
        or not len(scores)
        or scores.min() == np.iinfo(np.int64).min
    ):
        raise ValueError("Bad score vector")
    return np.argsort(-scores, kind="stable")


def shuffled(level, n):
    """Order by an independent uniform key. The digest input has no zero padding."""
    salt = f"{p.SALT}/sample/{level}/".encode("ascii")
    keys = np.fromiter(
        (hashlib.sha256(salt + str(i).encode("ascii")).digest() for i in range(n)),
        dtype="V32",
        count=n,
    )
    return np.argsort(keys, kind="stable")


def visit(order, check, count):
    """Charge each policy separately even if other policies ask about the same drawing."""
    accepted = []
    failed = Counter()
    attempts = []
    for k in order:
        i = int(k)
        outcome = check(i)
        attempts.append(i)
        if outcome == "eligible":
            accepted.append((i, len(attempts)))
            if len(accepted) == count:
                break
        elif outcome in b.rf.REJECTED:
            failed[outcome] += 1
        else:
            raise ValueError("Unknown geometry verdict")
    if len(accepted) != count or len(set(attempts)) != len(attempts):
        raise ValueError("Incomplete or repeated trial")
    return dict(
        ranking=p.pack(order, "<i4"),
        attempts=len(attempts),
        failed=dict(failed),
        accepted=[i for i, _ in accepted],
        ranks=[r for _, r in accepted],
    )


def ok(data):
    if not isinstance(data, dict) or data.get("status") not in ("eligible", *b.rf.REJECTED):
        raise ValueError("Unknown geometry")
    if data["status"] != "eligible":
        if set(data) != {"status"}:
            raise ValueError("Invalid drawing")
        return False
    if (
        set(data) != {"status", "carbon_sha256", "caps", "drift_A"}
        or not isinstance(data["carbon_sha256"], str)
        or len(data["carbon_sha256"]) != 64
        or any(c not in "0123456789abcdef" for c in data["carbon_sha256"])
        or type(data["caps"]) is not int
        or data["caps"] <= 0
        or not 0 <= data["drift_A"] <= 0.05
    ):
        raise ValueError("Incomplete geometry")
    return True


def accepted(choices):
    return sorted(set().union(*(v["accepted"] for v in choices.values())))


def ballots(model, codes, ids, full):
    answer = {}
    for start in range(0, len(ids), KEEP * 13):
        block = ids[start : start + KEEP * 13]
        scores, axes = policy(model, codes[block], attacks=True)
        if not np.array_equal(full[:, block], np.stack([scores[k] for k in METHODS])):
            raise ValueError("Ranking depends on batch or challenger readout")
        for j, i in enumerate(block):
            answer[str(i)] = dict(
                paths=b.action(codes[i].tolist()),
                scores=[int(scores[k][j]) for k in METHODS],
                axes=[int(axes[k][j]) for k in CHALLENGE],
            )
    return answer


def report(level, codes, choices, geometry, forecasts, scores):
    sample = choices["sample"]
    used = set(sample["accepted"])
    picks = {k: v for k, v in choices.items() if k != "sample"}
    proposals = accepted(picks)
    top = {}
    for method, seq in picks.items():
        i = seq["accepted"][0]
        card = forecasts[str(i)]
        top[method] = dict(
            id=i,
            paths=card["paths"],
            rank=seq["ranks"][0],
            score=card["scores"][METHODS.index(method)],
            axis=None if method == "gain" else b.AXES[card["axes"][CHALLENGE.index(method)]],
            carbon_sha256=geometry[str(i)]["carbon_sha256"],
            attempts=seq["attempts"],
            failed=seq["failed"],
            sample_overlap=len(used.intersection(seq["accepted"])),
            ranking=seq["ranking"],
        )
    return dict(
        mass_mDa=b.MASSES[level],
        programs=len(codes),
        inventory=p.pack(codes, "u1"),
        score_digests={key: p.pack(row, "<i8") for key, row in zip(METHODS, scores, strict=True)},
        geometry_checked=len(geometry),
        verdicts=dict(Counter(r["status"] for r in geometry.values())),
        distinct_shortlist=len(proposals),
        unique_first=len({v["id"] for v in top.values()}),
        sample_overlap=len(used.intersection(proposals)),
        to_solve=len(forecasts),
        sample_order=sample["ranking"],
        sample_attempts=sample["attempts"],
        sample_failed=sample["failed"],
        first=top,
    )


def search(level, model, inspect, chunk, catalog):
    codes = b.matrix(model.features, level)
    if p.pack(codes, "u1") != catalog["sha256"] or len(codes) != catalog["count"]:
        raise ValueError("Different registered programs")
    scores = evaluate(model, codes, chunk)
    geometry = {}

    def check(i):
        k = str(i)
        if k not in geometry:
            g = inspect(level, i, b.action(codes[i].tolist()))
            ok(g)
            geometry[k] = g
        return geometry[k]["status"]

    choices = {"sample": visit(shuffled(level, len(codes)), check, DRAW)}
    for method, row in zip(METHODS, scores, strict=True):
        choices[method] = visit(rank(row), check, KEEP)
    ids = accepted(choices)
    if len({geometry[str(i)]["carbon_sha256"] for i in ids}) != len(ids):
        raise ValueError("Different programs give the same changes")
    forecasts = ballots(model, codes, ids, scores)
    results = report(level, codes, choices, geometry, forecasts, scores)
    full = dict(choices=choices, geometry=geometry, forecasts=forecasts)
    return results, full


def run(study, players, inspect, *, chunk=CHUNK, replay=None):
    settings()
    note, bank, tables = readouts.verify(study, players)
    cfg = model(note, bank, tables, None if replay is None else replay["coefficients"])
    results = {}
    data = {}
    for level in b.LEVELS:
        key = str(level)
        results[key], data[key] = search(level, cfg, inspect, chunk, note["catalog"][key])
    guesses = dict(
        coefficients=cfg.ridge.tolist(),
        by_carbon=data,
    )
    if replay is not None and b.encode(guesses) != b.encode(replay):
        raise ValueError("Changed bridge forecasts, ranking or geometry")
    return dict(
        version="bridge-choices-1",
        protocol=p.PIN,
        study=study,
        players=players,
        methods=list(METHODS),
        challengers=list(CHALLENGE),
        axes=list(b.AXES),
        shortlist=KEEP,
        sample=DRAW,
        by_carbon=results,
        source=source(),
        programs=sum(d["programs"] for d in results.values()),
        to_solve=sum(d["to_solve"] for d in results.values()),
        claims=b.stamp(guesses),
    ), guesses


def load(pin):
    """Check published identifiers. Full ranking replay is a separate, slower step."""
    doc = b.read(PICKS, pin, VOTE_BYTES)
    data = b.read(CLAIMS, doc["archive"], LIMIT, archive=True)
    if (
        doc["version"] != "bridge-choices-1"
        or doc["protocol"] != p.PIN
        or doc["source"] != source()
        or doc["study"] != digest(p.DATA)
        or doc["players"] != digest(p.PLAYERS)
        or doc["claims"] != b.stamp(data)
        or doc["methods"] != list(METHODS)
        or doc["challengers"] != list(CHALLENGE)
        or doc["axes"] != list(b.AXES)
        or doc["programs"] != sum(b.SIZES.values())
        or doc["shortlist"] != KEEP
        or doc["sample"] != DRAW
        or set(doc["by_carbon"]) != {str(i) for i in b.LEVELS}
        or set(data["by_carbon"]) != set(doc["by_carbon"])
    ):
        raise ValueError("Unknown bridge shortlist")
    for level in b.LEVELS:
        info = doc["by_carbon"][str(level)]
        v = data["by_carbon"][str(level)]
        choices = v["choices"]
        if (
            info["programs"] != b.SIZES[level]
            or info["mass_mDa"] != b.MASSES[level]
            or set(choices) != {"sample", *METHODS}
            or len(choices["sample"]["accepted"]) != DRAW
            or any(len(choices[k]["accepted"]) != KEEP for k in METHODS)
            or set(v["forecasts"]) != {str(i) for i in accepted(choices)}
            or info["to_solve"] != len(v["forecasts"])
            or not all(ok(v["geometry"][i]) for i in v["forecasts"])
        ):
            raise ValueError("Broken ballot")
    if doc["to_solve"] != sum(len(v["forecasts"]) for v in data["by_carbon"].values()):
        raise ValueError("Wrong screening budget")
    return doc, data


def verify(pin):
    """Pure NumPy ranking replay using the geometry decisions in the signed archive."""
    doc, data = load(pin)

    def inspect(level, i, paths):
        return data["by_carbon"][str(level)]["geometry"][str(i)]

    result, _ = run(doc["study"], doc["players"], inspect, chunk=RECHECK, replay=data)
    if b.encode(dict(result, archive=doc["archive"])) != PICKS.read_bytes():
        raise ValueError("Different bridge choices")
    return doc
