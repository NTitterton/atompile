"""Retain all measured launches, run the zero-sum bearing game and freeze one build."""

from __future__ import annotations

import argparse
import gzip
import json
from itertools import combinations
from pathlib import Path

import bevel_measure as sim
import numpy as np

from atompile.fetch import atomic_json, digest
from nanollm.bevel import service, study
from nanollm.gears.tournament import fingerprint


def records(stage, cfg, *, verify=True):
    prior = sim.previous(stage)
    jobs, meta = sim.plan(cfg, stage, prior)
    proof = sim.REPORTS / f"bevel-{stage}.json"
    ref = sim.read(proof)
    if ref["context"] != fingerprint(ref["plan"]) or ref["plan"] != dict(
        meta, build=ref["plan"]["build"]
    ):
        raise ValueError("Unexpected bevel schedule or build")
    archive = proof.with_suffix(".json.gz")
    if not verify and not archive.exists():
        rows = list(sim.stream(cfg, jobs, sim.RUNS / stage / ref["context"], ref["context"]))
        if fingerprint(rows) != ref["results"]:
            raise ValueError("Different measurements")
        sim.put(archive, dict(source=digest(proof), rows=rows))
    with gzip.open(archive, "rb") as f:
        raw = json.loads(f.read())
    rows = raw["rows"]
    if (
        raw["source"] != digest(proof)
        or fingerprint(rows) != ref["results"]
        or len(rows) != meta["scores"]
    ):
        raise ValueError("Different archive")
    start = 0
    for job in jobs:
        end = start + len(job.indices)
        study.reviewed(job, rows[start:end], cfg)
        start = end
    return rows, meta["roles"], dict(source=digest(proof), archive=digest(archive))


def panel(rows):
    table = {}
    for r in rows:
        key = (r["index"], r["case"], r["trial"]["load"] > 0)
        if key in table:
            raise ValueError("Expected one measurement per direction")
        table[key] = r["credit"]
    indices = sorted({i for i, _, _ in table})
    cases = sorted({j for _, j, _ in table})
    if (
        not indices
        or cases != list(range(len(cases)))
        or len(rows) != 2 * len(indices) * len(cases)
    ):
        raise ValueError("Incomplete panels")

    def grid(sign):
        return np.array([[table[i, j, sign] for j in cases] for i in indices])

    return indices, service.utility(grid(True), grid(False))


def prior_matrix(cfg, n):
    m = cfg["play"]
    k = m["pair_size"]
    w = m["adversary_weight"]
    pairs = list(combinations(range(n), k))
    attacks = np.full((len(pairs), n), (1 - w) / n)
    for row, idx in zip(attacks, pairs, strict=True):
        row[list(idx)] += w / k
    return pairs, attacks


def policy(z):
    p = np.exp(z - z.max())
    return p / p.sum()


def solve(game, rounds, rate):
    """No projection onto one action during learning. Report both sides' best replies."""
    if (
        game.ndim != 2
        or min(game.shape) < 1
        or not np.isfinite(game).all()
        or np.min(game) < 0
        or np.max(game) > 1.01
        or rounds < 1
        or not 0 < rate <= 1
    ):
        raise ValueError("Wrong payoff matrix or schedule")
    a, b = map(np.zeros, game.shape)
    total_a, total_b = a.copy(), b.copy()
    log = []
    for r in range(1, rounds + 1):
        pa, pb = policy(a), policy(b)
        total_a += pa
        total_b += pb
        # Each player uses the same two pre-update distributions.
        a += rate * (game @ pb)
        b -= rate * (pa @ game)
        if r & (r - 1) == 0 or r == rounds:
            lower = (total_a / r) @ game
            upper = game @ (total_b / r)
            log.append(
                dict(
                    round=r,
                    lower=float(lower.min()),
                    upper=float(upper.max()),
                    gap=float(upper.max() - lower.min()),
                )
            )
    return total_a / rounds, total_b / rounds, log


def shortlist(cfg, indices, values):
    if indices != list(range(len(study.designs(cfg)))) or values.shape != (
        len(indices),
        len(cfg["training"]["conditions"]),
    ):
        raise ValueError("Incomplete design table")
    q = cfg["play"]
    pairs, prior = prior_matrix(cfg, values.shape[1])
    game = values @ prior.T
    mean = values.mean(1)
    worst = game.min(1)
    average, tester, curve = solve(game, q["rounds"], q["rate"])
    a = int(mean.round(12).argmax())
    b = int(worst.round(12).argmax())
    order = [int(i) for i in np.argsort(-average.round(12), kind="stable") if i not in (a, b)]
    ref = study.designs(cfg).index(tuple(cfg["reference"]))
    chosen = sorted(set([a, b, ref, *order[:4]]))
    return dict(
        shortlist=chosen,
        mean=a,
        pure=b,
        reference=ref,
        curve=curve,
        pairs=[list(p) for p in pairs],
        testers=tester.tolist(),
        exposure=(tester @ prior).tolist(),
        training_mean=mean.tolist(),
        security=worst.tolist(),
        probability=average.tolist(),
    )


def select(indices, values, prior):
    if indices != prior["shortlist"] or values.shape != (len(indices), 12):
        raise ValueError("Unexpected validation options")
    mean = values.mean(1)
    tail = np.sort(values, axis=1)[:, :4].mean(1)
    score = 0.5 * (mean + tail)
    order = np.lexsort((indices, -mean.round(12), -score.round(12)))
    return dict(
        winner=indices[order[0]],
        mean=prior["mean"],
        shortlist=indices,
        ranking=[
            dict(
                index=indices[i],
                score=float(score[i]),
                mean=float(mean[i]),
                worst_four=float(tail[i]),
            )
            for i in order
        ],
    )


def fit(cfg, stage, rows, proof):
    if stage not in ("training", "validation"):
        raise ValueError("Only development and validation may select an assembly")
    indices, values = panel(rows)
    prior = sim.previous(stage)
    result = (
        shortlist(cfg, indices, values) if stage == "training" else select(indices, values, prior)
    )
    return dict(
        stage=stage,
        protocol=study.PIN,
        script=digest(Path(__file__)),
        previous=fingerprint(prior),
        inputs=proof,
        **result,
    )


def same(a, b):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same(v, b[k]) for k, v in a.items())
    if isinstance(a, list):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b, strict=True))
    if isinstance(a, float):
        return abs(a - b) < 1.0e-10
    return a == b


def run(stage, verify):
    cfg = study.settings()
    rows, _, proof = records(stage, cfg, verify=verify)
    print(stage, len(rows), proof["archive"])
    if stage not in ("training", "validation"):
        return
    record = fit(cfg, stage, rows, proof)
    key = "shortlist" if stage == "training" else "selection"
    path = sim.REPORTS / f"bevel-{key}.json"
    if not verify and not path.exists():
        atomic_json(path, record)
    if not same(record, sim.read(path)):
        raise ValueError("Different selection or learning dynamics")
    print(key, record.get("winner", record["shortlist"]), digest(path))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=study.STAGES)
    p.add_argument("--verify", action="store_true", help="Use only the public measurements")
    a = p.parse_args()
    run(a.stage, a.verify)
