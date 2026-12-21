"""Fit the Carbon controls by streamed weighted least squares, using only train and validation."""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import hydrogen_basis as basis
import numpy as np
import pyarrow as pa

from atompile.fetch import atomic_json, digest
from nanollm import hydrogen as h

MODEL = Path("weights/hydrogen.json")
FIT = Path("reports/hydrogen-fit.json")


def stats(x, y, scale):
    """A (basis, target) Gram matrix. Weight the whole vector by its Euclidean norm."""
    data = np.empty((*x.shape[:2], x.shape[2] + 1))
    data[:, :, :-1] = x
    data[:, :, -1] = y
    data *= np.reciprocal(np.sqrt(1.0 + np.square(y).sum(1) / scale**2))[:, None, None]
    return data


def gram(data):
    z = data.reshape(-1, data.shape[-1])
    return z.T @ z


def batches(snapshot, split, fn, removed, cfg, batch):
    if split not in ("train", "validation"):
        raise ValueError("Only training and validation splits for fitting")
    full, small, omit = (np.zeros((h.WIDTH + 1, h.WIDTH + 1)) for _ in range(3))
    counts = Counter()
    sources = Counter()
    excluded = set()
    start = time.monotonic()
    checkpoint = 0
    for raw, nh, x, y in basis.records(snapshot, split, fn, batch=batch):
        keep = nh > 0
        counts["observations"] += len(x)
        counts["frames"] += int(keep.sum())
        for k, size in zip(raw["source"].to_pylist(), nh, strict=True):
            if size:
                sources[k] += int(size)
        values = stats(x, y, cfg["scale"])
        full += gram(values)
        ids = raw["geometry_sha256"].to_pylist()
        drop = np.array([k in removed for k in ids])
        if drop.any():
            excluded.update(k for k in ids if k in removed)
            if split != "train":
                raise ValueError("Compressed controls crossed splits")
            sel = np.repeat(drop, nh.astype(np.int64))
            counts["drop_sites"] += int(sel.sum())
            counts["drop_frames"] += int(drop.sum())
            omit += gram(values[sel])
        if split == "train":
            use = np.array([int(k[:2], 16) < 4 for k in ids]) & keep
            idx = np.repeat(use, nh.astype(np.int64))
            counts["small_sites"] += int(idx.sum())
            counts["small_frames"] += int(use.sum())
            small += gram(values[idx])
        if counts["observations"] >= checkpoint + 500000:
            checkpoint = counts["observations"]
            print(
                split,
                checkpoint,
                "of",
                cfg["sites"][split],
                round(time.monotonic() - start, 1),
                "s",
                flush=True,
            )
    n = counts["observations"]
    if (
        n != cfg["sites"][split]
        or n != sum(sources.values())
        or split == "train"
        and (excluded != removed or counts["drop_frames"] < 56 or not 0 < counts["small_sites"] < n)
    ):
        raise ValueError("Missing data, scope error or wrong ablation")
    grids = {"angular": (full, n), "pair": (full, n)}
    if split == "train":
        grids.update(
            small=(small, counts["small_sites"]), omit=(full - omit, n - counts["drop_sites"])
        )
    for matrix, _ in grids.values():
        if (
            not np.isfinite(matrix).all()
            or not np.allclose(matrix, matrix.T, rtol=1e-10, atol=1e-10)
            or matrix.diagonal().min() < -1e-6
        ):
            raise ValueError("Corrupt sufficient statistics")
    return grids, dict(sites=dict(sorted(sources.items())), **counts)


def error(matrix, n, coef):
    residual = np.r_[coef, -1.0]
    return float(residual @ matrix @ residual / n)


def estimate(data, validation, width, penalties):
    g, n = data
    basis = g[:width, :width] / n
    diag = np.diag(np.maximum(1.0, basis.diagonal()))
    target = g[:width, -1] / n
    solutions = {}
    report = []
    for p in penalties:
        coeff = np.zeros(g.shape[0] - 1)
        coeff[:width] = np.linalg.solve(basis + p * diag, target)
        train = error(*data, coeff)
        loss = error(*validation, coeff)
        if (
            not np.isfinite(coeff).all()
            or not np.isfinite([loss, train]).all()
            or min(loss, train) < 0
        ):
            raise ValueError("Invalid least-squares result")
        report.append(dict(penalty=p, train=train, validation=loss))
        solutions[p] = coeff
    best = min(report, key=lambda row: (row["validation"], -row["penalty"]))
    return dict(
        penalty=best["penalty"], sites=n, coefficients=solutions[best["penalty"]].tolist()
    ), report


def fit(a):
    cfg = basis.settings()
    snapshot = basis.Snapshot(a.carbon, sha256=cfg["carbon"])
    dropped = basis.omitted(a.contacts, cfg)
    with basis.kernel() as fn:
        train, info = batches(snapshot, "train", fn, dropped, cfg, a.batch)
        validation, check = batches(snapshot, "validation", fn, dropped, cfg, a.batch)
    report = dict(
        cfg=cfg,
        code={**basis.identity(), Path(__file__).name: digest(Path(__file__))},
        train=info,
        validation=check,
        zero={},
        search={},
    )
    for split, stats in (("train", train), ("validation", validation)):
        m, n = stats["angular"]
        report["zero"][split] = float(m[-1, -1] / n)
    weights = dict(version=cfg["version"], carbon=cfg["carbon"], config=digest(basis.CFG), arms={})
    for arm in cfg["arms"]:
        width = h.PAIRS if arm == "pair" else h.WIDTH
        params, tuning = estimate(train[arm], validation["angular"], width, cfg["penalties"])
        report["search"][arm] = tuning
        weights["arms"][arm] = params
        print(arm, params["sites"], params["penalty"], min(t["validation"] for t in tuning))
    if a.model.exists() or a.out.exists():
        raise FileExistsError("Use new paths for fit and model")
    atomic_json(a.model, weights)
    report["model"] = digest(a.model)
    atomic_json(a.out, report)
    print("Frozen", report["model"])


def locked(path=MODEL, report=FIT):
    cfg = basis.settings()
    meta = json.loads(report.read_bytes())
    weights = json.loads(path.read_bytes())
    if (
        meta["cfg"] != cfg
        or weights["config"] != digest(basis.CFG)
        or meta["model"] != digest(path)
        or meta["code"] != {**basis.identity(), Path(__file__).name: digest(Path(__file__))}
        or weights["carbon"] != cfg["carbon"]
        or list(weights["arms"]) != list(cfg["arms"])
    ):
        raise ValueError("Other model, inputs or protocol")
    result = {}
    for arm, params in weights["arms"].items():
        scores = meta["search"][arm]
        if [r["penalty"] for r in scores] != cfg["penalties"] or min(
            scores, key=lambda r: (r["validation"], -r["penalty"])
        )["penalty"] != params["penalty"]:
            raise ValueError("Wrong validation choice")
        result[arm] = h.Hydrogen.load(path, arm)
    return result, meta


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--carbon", type=Path, default=basis.CARBON)
    p.add_argument("--contacts", type=Path, default=basis.CONTACTS)
    p.add_argument("--batch", type=int, choices=range(1, 2049), default=384, metavar="ROWS")
    p.add_argument("--model", type=Path, default=MODEL)
    p.add_argument("--out", type=Path, default=FIT)
    a = p.parse_args()
    if a.model.resolve() == a.out.resolve() or any(
        o.resolve().is_relative_to(d.resolve()) or o.exists()
        for o in (a.model, a.out)
        for d in (a.carbon, a.contacts)
    ):
        p.error("Choose fresh, separate outputs")
    pa.set_cpu_count(1)
    fit(a)
    locked(a.model, a.out)
