"""Score frozen hydrogen responses, counting every site including failures and extreme forces."""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
from collections import defaultdict
from pathlib import Path

import hydrogen_basis as basis
import hydrogen_fit as fit
import numpy as np
import pyarrow as pa

from atompile.fetch import atomic_json, digest

NAME = "hydrogen-evaluation"
RANGES = ("[0,0.05]", "(0.05,1]", "(1,5]", "(5,30]", "(30,inf)")
CUTS = (0.05, 1.0, 5.0, 30.0)


def compare(primary, replica):
    models, ref = fit.locked(*primary)
    others, second = fit.locked(*replica)
    if any(ref[k] != second[k] for k in ("cfg", "train", "validation", "code")):
        raise ValueError("Different study population")
    first, other = (json.loads(j[0].read_bytes())["arms"] for j in (primary, replica))
    stats = {}
    for arm, model in models.items():
        if any(
            a["penalty"] != b["penalty"]
            for a, b in zip(ref["search"][arm], second["search"][arm], strict=True)
        ):
            raise ValueError("Different penalty grids")
        values_a, values_b = first[arm], other[arm]
        if any(values_a[k] != values_b[k] for k in ("penalty", "sites")):
            raise ValueError("Unstable choice on validation")
        x, y = np.asarray(model.coefficients), np.asarray(others[arm].coefficients)
        delta = float(np.max(abs(x - y)))
        error = max(
            abs(a[k] - b[k])
            for a, b in zip(ref["search"][arm], second["search"][arm], strict=True)
            for k in ("train", "validation")
        )
        if not np.allclose(x, y, rtol=1e-7, atol=1e-7) or error > 1e-8:
            raise ValueError(f"Unstable coefficients for {arm}: {delta} loss {error}")
        stats[arm] = dict(
            penalty=values_a["penalty"],
            sites=values_a["sites"],
            max_coefficient_difference=delta,
            max_loss_difference=error,
        )
    return dict(model=ref["model"], replica=second["model"], arms=stats)


def accumulate(target, y, x, t):
    if not len(y):
        return
    distance = np.linalg.norm(y, axis=1)
    delta = x - y[:, None, :]
    err = np.linalg.norm(delta, axis=2)
    measure = distance > 0.05
    norms = np.linalg.norm(x, axis=2)
    mask = measure[:, None] & (norms > 1e-12)
    cosine = np.divide(
        (x * y[:, None, :]).sum(2),
        np.maximum(distance[:, None] * norms, 1.0e-30),
        out=np.zeros_like(norms),
        where=mask,
    )
    mean = err.sum(0)
    target["sites"] += int(len(y))
    target["directions"] += int(measure.sum())
    target["nonzero"] += mask.sum(0)
    target["norm"] += mean
    target["square"] += np.square(err).sum(0)
    target["components"] += np.abs(delta).sum(axis=(0, 2))
    target["positive"] += (cosine > 0).sum(0)
    target["cos"] += cosine.sum(0)
    target["loss"] += (np.square(err) / (1 + (distance[:, None] / t) ** 2)).sum(0)
    target["force_min"] = min(target.get("force_min", math.inf), float(distance.min()))
    target["force_max"] = max(target["force_max"], float(distance.max()))


def finish(total, arms):
    n, k = total["sites"], total["directions"]
    out = {}
    for i, arm in enumerate(arms):
        out[arm] = dict(
            mean_error=float(total["norm"][i] / n),
            rms_error=math.sqrt(total["square"][i] / n),
            component_mae=float(total["components"][i] / (3 * n)),
            cosine=float(total["cos"][i] / k) if k else None,
            positive=int(total["positive"][i]),
            direction_given=int(total["nonzero"][i]),
            weighted_error2=float(total["loss"][i] / n),
        )
        if arm == "zero" and out[arm]["positive"]:
            raise ValueError("Zero direction achieved positive projection")
    return dict(
        sites=n,
        directions=k,
        min_force=total["force_min"],
        max_force=total["force_max"],
        difference=out["angular"]["mean_error"] - out["pair"]["mean_error"],
        arms=out,
    )


def evaluate(data, split, fn, models, cfg, batch):
    arms = [*models, "zero"]
    mat = np.array([v.coefficients for v in models.values()] + [[0.0] * basis.h.WIDTH]).T
    groups = defaultdict(lambda: defaultdict(int))
    done = 0
    for raw, nh, x, y in basis.records(data, split, fn, batch=batch):
        pred = (x.reshape(-1, basis.h.WIDTH) @ mat).reshape(len(y), 3, len(arms)).transpose(0, 2, 1)
        if not np.isfinite(pred).all():
            raise ValueError("Invalid prediction")
        source = np.repeat(np.array(raw["source"].to_pylist()), nh)
        band = np.searchsorted(CUTS, np.linalg.norm(y, axis=1))

        def update(key, sub, y=y, pred=pred):
            accumulate(groups[key], y[sub], pred[sub], cfg["scale"])

        update(("all", "all"), slice(None))
        for s in np.unique(source).tolist():
            update(("source", s), source == s)
        for i in np.unique(band):
            update(("range", RANGES[i]), band == i)
        if (done + len(y)) // 1000000 > done // 1000000:
            print(split, done + len(y), "of", cfg["sites"][split], flush=True)
        done += len(y)
    if done != cfg["sites"][split]:
        raise ValueError("Incomplete split")
    result = {g: {} for g in ("all", "source", "range")}
    for (name, level), total in sorted(groups.items()):
        result[name][level] = finish(total, arms)
    ref = result.pop("all")["all"]
    for group in result.values():
        if sum(t["sites"] for t in group.values()) != done:
            raise ValueError("Coverage disagreement")
        for key in arms:
            total = math.fsum(t["sites"] * t["arms"][key]["mean_error"] for t in group.values())
            if not math.isclose(total / done, ref["arms"][key]["mean_error"], rel_tol=1.0e-10):
                raise ValueError("Unbalanced groups")
    return dict(overall=ref, **result)


def table(scores):
    stream = io.StringIO()
    rows = []
    for split, r in scores.items():
        for axis, records in (
            ("all", {"all": r["overall"]}),
            ("source", r["source"]),
            ("range", r["range"]),
        ):
            for key, val in records.items():
                for name, metrics in val["arms"].items():
                    rows.append(
                        dict(
                            split=split,
                            group=axis,
                            key=key,
                            model=name,
                            sites=val["sites"],
                            directions=val["directions"],
                            **metrics,
                        )
                    )
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def run(a):
    models, ref = fit.locked(a.model, a.fit)
    if a.replica:
        proof = compare((a.model, a.fit), tuple(a.replica))
        atomic_json(a.out / "hydrogen-replication.json", proof)
        print(proof)
        return
    cfg = ref["cfg"]
    data = basis.Snapshot(a.carbon, sha256=cfg["carbon"])
    scores = {}
    with basis.kernel() as fn:
        for split in ("validation", "test", "audit"):
            result = evaluate(data, split, fn, models, cfg, a.batch)
            scores[split] = result
            if split == "validation":
                for arm in models:
                    value = result["overall"]["arms"][arm]["weighted_error2"]
                    want = min(row["validation"] for row in ref["search"][arm])
                    if not math.isclose(value, want, rel_tol=1.0e-7, abs_tol=1.0e-10):
                        raise ValueError("Validation disagreement")
            print(split, result["overall"]["sites"], result["overall"]["difference"], flush=True)
    path = a.out / (NAME + ".csv")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as f:
        f.write(table(scores))
    receipt = dict(model=digest(a.model), fit=digest(a.fit), csv=digest(path), scores=scores)
    atomic_json(a.out / (NAME + ".json"), receipt)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--carbon", type=Path, default=basis.CARBON)
    p.add_argument("--model", type=Path, default=fit.MODEL)
    p.add_argument("--fit", type=Path, default=fit.FIT)
    p.add_argument("--replica", type=Path, nargs=2, metavar=("WEIGHTS", "REPORT"))
    p.add_argument("--batch", type=int, choices=range(1, 2049), default=192, metavar="ROWS")
    p.add_argument("--out", type=Path, default=Path("reports"))
    a = p.parse_args()
    if a.out.resolve().is_relative_to(a.carbon.resolve()):
        p.error("Keep reports separate from the archive")
    pa.set_cpu_count(1)
    run(a)
