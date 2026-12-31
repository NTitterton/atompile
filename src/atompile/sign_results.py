"""Score the signed predictions only after both archives are fixed."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import sign_choices as c
from .fetch import digest

p = c.p
MEASURED = Path("reports/all-cuts.json")


def targets(cases, record):
    known = p.read("four-cuts")["results"]
    ranks = p.read("all-cuts-ranks")["jobs"]
    names = [r["name"] for r in cases]
    if (
        len(cases) != p.TEST
        or len(set(names)) != p.TEST
        or names != record["new"]
        or record["reused"] != sorted(known)
        or any(k in known for k in names)
        or set(record["results"]) != set(ranks)
    ):
        raise ValueError("Wrong set of fresh wheels")
    labels = []
    peak = []
    for row in cases:
        name = row["name"]
        origin = ranks[name]
        x = row["inputs"]
        body = record["results"][name]
        angle = {t: q["estimate_mdeg"] for t, q in body["directions"].items()}
        if (
            origin["nominated"]
            or origin["carbon_sha256"] != row["carbon_sha256"]
            or origin["group"] != row["group"]
            or p.features(body["mass_mDa"], body["nominal_pN_nm"], angle) != x
            or any(
                q["load"] != (1070 if t[-1] == "+" else -1070)
                for t, q in body["directions"].items()
            )
        ):
            raise ValueError("Forecast and test do not describe the same wheel and signed loads")
        labels.append(p.outcome(body))
        peak.append(max(angle.values()))
    return np.array(labels, dtype=np.int8), np.array(peak)


def metrics(y, f):
    if (
        y.shape != f.shape
        or not y.size
        or not np.isin(y, (0, 1)).all()
        or not np.isfinite(f).all()
        or f.min() < 0
        or f.max() > 1
    ):
        raise ValueError("Every forecast and outcome is required")
    return dict(
        n=y.size,
        passes=int(y.sum()),
        mean=float(f.mean()),
        brier=float(np.mean((f - y) ** 2)),
        class_errors=int(((f >= 0.5) != y).sum()),
    )


def bins(y, f):
    index = np.minimum(9, (10 * f).astype(int))
    return {str(i): metrics(y[index == i], f[index == i]) for i in range(10) if np.any(index == i)}


def opening(cases, scope, score, hits):
    # One best count and the whole four-name shortlist, with the registered tie rule.
    keys = sorted(scope, key=lambda i: (-float(score[i]), cases[i]["name"]))
    top = keys[:4]
    return dict(
        names=[cases[i]["name"] for i in top],
        counts=[int(hits[i]) for i in top],
        one=int(hits[top[0]]),
        four=int(hits[top].max()),
        complete=int((hits[top] == p.COLS).sum()),
    )


def groups(cases, y, orders):
    results = {}
    hits = y.sum(axis=1)
    for name, n in p.FRESH.items():
        ids = [i for i, k in enumerate(cases) if k["group"] == name]
        if len(ids) != n:
            raise ValueError("Wrong number of gears in a mass class")
        table = {q: opening(cases, ids, score, hits) for q, score in orders.items()}
        table["oracle"] = opening(cases, ids, hits, hits)
        results[name] = dict(wheels=n, complete=int((hits[ids] == p.COLS).sum()), shortlists=table)
    return results


def scores(cases, y, f, views):
    outcome = metrics(y, f)
    if views is not None:
        if views.shape != (len(y), 4, p.COLS) or not np.allclose(
            views.mean(1), f, rtol=0, atol=1e-14
        ):
            raise ValueError("Votes no longer average to the forecast")
        outcome["view_brier"] = [metrics(y, fv)["brier"] for fv in views.transpose(1, 0, 2)]
        outcome["mean_range"] = float(np.ptp(views, axis=1).mean())
    outcome["bins"] = bins(y, f)
    outcome["signs"] = {k: metrics(y[:, i], f[:, i]) for i, k in enumerate(p.LABELS)}
    outcome["groups"] = {}
    for group in p.FRESH:
        mask = [v["group"] == group for v in cases]
        outcome["groups"][group] = metrics(y[mask], f[mask])
    return outcome


def payoff(y, fore, probes):
    loss = (fore - y) ** 2
    even = float(loss.mean())

    def score(q):
        if (
            q.shape != loss.shape
            or not np.isfinite(q).all()
            or q.min() < 0
            or abs(q.sum(1) - 1).max() > 1e-10
        ):
            raise ValueError("Each inspector must give eight weights per drawing")
        inspected = float((q * loss).sum(1).mean())
        chosen = loss[np.arange(len(y)), np.argmax(q, axis=1)]
        return dict(
            focused=inspected, mixture=0.5 * (even + inspected), largest_weight=float(chosen.mean())
        )

    return dict(
        uniform=even,
        oracle=float(np.max(loss, axis=1).mean()),
        players={k: score(q) for k, q in probes.items()},
    )


def evaluate(board, raw, y, peak):
    predictions, probes, views, _, _ = c.forecasts(board, raw)
    cases = board["evaluation"]
    if y.shape != (p.TEST, p.COLS) or peak.shape != (len(y),) or not np.isfinite(peak).all():
        raise ValueError("Expected all 196 signed tests")
    table = {k: scores(cases, y, f, views.get(k)) for k, f in predictions.items()}
    # Compute over whole wheels. These 196 drawings are the population of
    # interest. Repeated carbon paths would not be independent replicates.
    ref = predictions["logistic"]
    trial = predictions["league"]
    difference = (((trial - y) ** 2) - ((ref - y) ** 2)).mean(axis=1)
    change = float(difference.mean())
    if abs(change - (table["league"]["brier"] - table["logistic"]["brier"])) > 1e-13:
        raise ValueError("Inconsistent paired result")
    ordering = {k: q.sum(axis=1) for k, q in predictions.items()}
    ordering["smallest-peak"] = -peak
    return dict(
        primary=change,
        lower=bool(change < 0),
        improved=int((difference < 0).sum()),
        worse=int((difference > 0).sum()),
        observed=y.tolist(),
        difference=difference.tolist(),
        names=[r["name"] for r in cases],
        players=table,
        inspectors=payoff(y, trial, probes),
        mass=groups(cases, y, ordering),
    )


def report(plan, picks, result):
    # Keep the force file closed until after prompt, weight and forecast replay.
    board, raw = c.verify(plan, picks)
    if not result or MEASURED.is_symlink() or digest(MEASURED) != result:
        raise ValueError("Pin the force results")
    doc = json.loads(MEASURED.read_bytes())
    sources = p.settings()["sources"]
    if (
        doc["version"] != "all-cuts-1"
        or doc["protocol"] != p.rank.PIN
        or doc["ranks"] != sources["reports/all-cuts-ranks.json"]
        or doc["original"] != sources["reports/four-cuts.json"]
        or doc["catalog"] != sources["reports/four-cuts-list.json"]
        or doc["states"] != doc["repeated"]
    ):
        raise ValueError("Measurements describe another experiment")
    y, peak = targets(board["evaluation"], doc)
    return dict(
        version="eight-signs-results-1",
        protocol=p.PIN,
        inputs=plan,
        predictions=picks,
        forces=result,
        reader=c.source(),
        scorer=digest(Path(__file__)),
        decision=evaluate(board, raw, y, peak),
    )
