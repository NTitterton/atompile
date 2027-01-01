"""Score locked eight-path designs against simultaneous spring solves and select the force ballot."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from . import bridge_search as s
from .fetch import digest

b, p = s.b, s.p
REPORT = Path("reports/bridge-screen.json")
RAW = Path("reports/bridge-sample.json.gz")
UNIT = b.SCALE
CUTS = b.rf.cut
LIMIT = 5_000_000
BLOCK = 64


def source():
    scoring = (
        "scripts/workshop/bridge_screen.py",
        "src/nanollm/workshop/bridge_measure.py",
        "src/nanollm/workshop/bridge_search.py",
    )
    return {**s.source(), __name__: digest(Path(__file__)), **{k: digest(Path(k)) for k in scoring}}


def identifier(level, i):
    if (
        type(level) is not int
        or type(i) is not int
        or level not in b.LEVELS
        or not 0 <= i < b.SIZES[level]
    ):
        raise ValueError("Unknown two-bridge program")
    return f"b{level}-{i:07d}"


def tasks(data, f):
    result = []
    keys = set()
    for level in b.LEVELS:
        plans = data["by_carbon"][str(level)]
        for i in s.accepted(plans["choices"]):
            z = plans["forecasts"][str(i)]
            g = plans["geometry"][str(i)]
            b.ids(f, level, z["paths"])
            if (
                not s.ok(g)
                or len(z["scores"]) != len(s.METHODS)
                or len(z["axes"]) != len(s.CHALLENGE)
                or any(type(v) is not int for v in z["scores"])
                or any(type(v) is not int or not 0 <= v < 4 for v in z["axes"])
                or g["carbon_sha256"] in keys
            ):
                raise ValueError("Changed or repeated proposal")
            keys.add(g["carbon_sha256"])
            result.append(
                dict(name=identifier(level, i), level=level, index=i, paths=z["paths"], **g)
            )
    return result


def inputs(pin):
    s.settings()
    doc, data = s.load(pin)
    study = b.read(p.DATA, doc["study"], p.LIMIT)
    f = b.read(b.INTERACTIONS, study["interactions"], b.LIMIT)["features"]
    if b.stamp(f) != b.SOURCE:
        raise ValueError("Different parent wheel")
    jobs = tasks(data, f)
    if len(jobs) != doc["to_solve"]:
        raise ValueError("Unknown measurement budget")
    return data, f, jobs


def record(f, job, k):
    margin = CUTS.minimum_margin(f["angles_mdeg"], f["k_A2"], k)
    axes = p.cpu.p.targets(f, dict(status="eligible", k_A2=k, margin=margin))
    return dict(
        name=job["name"], carbon_sha256=job["carbon_sha256"], k_A2=k, margin=margin, axes=axes
    )


def average(values):
    return int(np.sum(values)) / (values.size * UNIT)


def selected(z, idx):
    return z[np.arange(len(z)), idx]


def sample(ids, labels, rankings, axes, resolved):
    """Groups have four designs and each challenger must choose an axis for each design."""
    n = len(ids)
    if (
        not n
        or n % 4
        or ids.shape != (n,)
        or ids.dtype.kind != "i"
        or len(np.unique(ids)) != n
        or labels.shape != (n, 4)
        or labels.dtype.kind != "i"
        or labels.min() < p.MINIMUM
        or labels.max() > -p.MINIMUM
        or rankings.shape != (n, len(s.METHODS))
        or rankings.dtype.kind != "i"
        or axes.shape != (n, len(s.CHALLENGE))
        or axes.dtype.kind != "i"
        or axes.min() < 0
        or axes.max() >= 4
        or resolved.shape != (n,)
        or resolved.dtype.kind != "b"
        or np.any(labels[~resolved] != p.MINIMUM)
    ):
        raise ValueError("Incomplete bridge assessment")
    worst = labels.min(1)
    table = worst.reshape(-1, 4)
    order = ids.reshape(-1, 4)
    best = table.max(1)
    chosen = {}
    players = {}
    for method, scores in zip(s.METHODS, rankings.T, strict=True):
        if scores.min() == np.iinfo(np.int64).min:
            raise ValueError("Overflow in comparison")
        choice = np.lexsort((order, -scores.reshape(-1, 4)), axis=1)[:, 0]
        value = selected(table, choice)
        chosen[method] = value
        players[method] = dict(
            ids=p.pack(selected(order, choice), "<i4"),
            mean_mdeg=average(value),
            regret_mdeg=average(best - value),
            optimal=int((best == value).sum()),
            in_band=int((value >= 0).sum()),
            unresolved=int((~selected(resolved.reshape(-1, 4), choice)).sum()),
        )
    for method, values in chosen.items():
        delta = chosen["league"] - values
        players[method]["league_comparison"] = dict(
            better=int((delta > 0).sum()),
            equal=int((delta == 0).sum()),
            worse=int((delta < 0).sum()),
            difference_mdeg=average(delta),
        )
    weak = {}
    for method, action in zip(s.CHALLENGE, axes.T, strict=True):
        value = selected(labels, action)
        weak[method] = dict(
            hit=int((value == worst).sum()),
            hit_resolved=int(((value == worst) & resolved).sum()),
            extra_mdeg=average(value - worst),
            missed_failure=int(((worst < 0) & (value >= 0)).sum()),
        )
    return dict(
        groups=n // 4,
        drawings=n,
        unresolved=int((~resolved).sum()),
        eligible_in_band=int((worst >= 0).sum()),
        available=int((best >= 0).sum()),
        mean_random_mdeg=average(worst),
        best_mean_mdeg=average(best),
        mean_random_optimal=float((table == best[:, None]).sum() / 4),
        mean_random_in_band=float((worst >= 0).sum() / 4),
        mean_random_hit=float((labels == worst[:, None]).sum() / 4),
        designers=players,
        challengers=weak,
    )


def screen(ids, data, truth):
    return sample(
        np.array(ids, np.int64),
        np.array([truth[i]["axes"] for i in ids], np.int64),
        np.array([data[str(i)]["scores"] for i in ids], np.int64),
        np.array([data[str(i)]["axes"] for i in ids], np.int64),
        np.array([truth[i]["k_A2"] is not None for i in ids]),
    )


def refine(ids, truth):
    """Use physical margin at published precision. Break ties by earlier proposal."""
    if len(ids) != s.KEEP or len(set(ids)) != s.KEEP:
        raise ValueError("Expected eight distinct proposals")
    vals = [truth[i]["margin"] for i in ids]

    def priority(j):
        m = vals[j]
        return (m is not None, 0 if m is None else m)

    j = max(range(s.KEEP), key=priority)
    return dict(
        first=ids[0],
        best=ids[j],
        rank=j + 1,
        first_margin=vals[0],
        best_margin=vals[j],
        resolved=sum(v is not None for v in vals),
        in_band=sum(v is not None and v >= 0 for v in vals),
        scores=vals,
    )


def nominate(level, shortlists):
    out = {k: identifier(level, shortlists[k]["first"]) for k in s.FORCE}
    for method in s.REFINE:
        out[method + "-eight"] = identifier(level, shortlists[method]["best"])
    return out


def level_grade(level, plans, truth):
    ballots = plans["choices"]
    draws = ballots["sample"]["accepted"]
    required = s.accepted(ballots)
    if (
        len(set(draws)) != s.DRAW
        or len(draws) != s.DRAW
        or sorted(truth) != required
        or set(ballots) != {"sample", *s.METHODS}
    ):
        raise ValueError("Changed selection or missing outcomes")
    ranked = {k: refine(ballots[k]["accepted"], truth) for k in s.METHODS}
    return dict(
        carbon=level,
        mass_mDa=b.MASSES[level],
        solves=len(truth),
        unresolved=sum(r["margin"] is None for r in truth.values()),
        selection=screen(draws, plans["forecasts"], truth),
        shortlists=ranked,
        force=nominate(level, ranked),
    )


def grade(pin, data, f, jobs, rows, raw):
    results = {}
    bins = {k: {} for k in b.LEVELS}
    for job, row in zip(jobs, rows, strict=True):
        if b.encode(record(f, job, row["k_A2"])) != b.encode(row) or job["name"] in results:
            raise ValueError("Different drawing or spring forecast")
        results[job["name"]] = row
        bins[job["level"]][job["index"]] = row
    by_level = {str(k): level_grade(k, data["by_carbon"][str(k)], bins[k]) for k in b.LEVELS}
    chosen = {key for v in by_level.values() for key in v["force"].values()}
    requests = {
        job["name"]: dict(
            job, k_A2=results[job["name"]]["k_A2"], margin=results[job["name"]]["margin"]
        )
        for job in jobs
        if job["name"] in chosen
    }
    if set(requests) != chosen or not 3 <= len(chosen) <= 30:
        raise ValueError("Different force nominations")
    return dict(
        version="bridge-screen-1",
        protocol=p.PIN,
        picks=pin,
        archive=raw,
        source=source(),
        by_carbon=by_level,
        total=len(rows),
        repeats=2,
        unresolved=sum(v["unresolved"] for v in by_level.values()),
        force_jobs=requests,
        primary=by_level["24"]["force"]["league"],
    )


def locked(pin):
    doc = b.read(REPORT, pin, LIMIT)
    data, f, jobs = inputs(doc["picks"])
    raw = b.read(RAW, doc["archive"], LIMIT, archive=True)
    result = grade(doc["picks"], data, f, jobs, raw, doc["archive"])
    if b.encode(result) != REPORT.read_bytes():
        raise ValueError("Different spring assessment or force nominations")
    return result, f
