"""Freeze all five-probe histories, recommendations and short controls without test scores."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
from dataclasses import replace
from pathlib import Path

import numpy as np
import probe_inputs as work

from atompile.fetch import digest
from nanollm.gears import probe_game as pg
from nanollm.gears import probe_picker as cpu
from nanollm.gears import turn_arrays as ta

ROLES = ("validation", "test")
SEEDS = (None, *pg.SEEDS)
STYLES = ("adaptive", "fixed")
FIELDS = ["id", "role", "mode", "stage", "seed"] + [
    f"{kind}_{key}"
    for kind in STYLES
    for key in [*range(1, pg.CALLS + 1), "selected", "short", "league_score"]
]


def batches(data, size=96):
    for start in range(0, len(data), size):
        ix = slice(start, start + size)
        yield replace(
            data,
            questions=data.questions[ix],
            request=data.request[ix],
            moves=data.moves[ix],
            signals=data.signals[ix],
            hidden=None if data.hidden is None else data.hidden[ix],
        )


def summarize(x, result):
    a = result.attempts
    selected = result.submitted
    if (
        a.shape != (len(x), pg.CALLS)
        or (a < 0).any()
        or (a >= ta.N).any()
        or (np.diff(np.sort(a), axis=1) <= 0).any()
    ):
        raise ValueError("Duplicate or invalid attempts")
    signals = x.signals[np.arange(len(x))[:, None], a]

    def best(key):
        # Stored signals are float32. Promote before rounding to avoid new ties.
        values = signals[..., key].astype(np.float64)
        return a[np.arange(len(x)), values.round(8).argmax(1)]

    return np.column_stack((a, selected, best(-1), best(-3)))


def pair(x, agent, seed):
    proposals = [agent.search(x, fixed=kind == "fixed", seed=seed) for kind in STYLES]
    left, right = (summarize(x, r) for r in proposals)
    if not np.array_equal(left[:, 0], right[:, 0]) or not np.array_equal(
        proposals[0].probabilities[0], proposals[1].probabilities[0]
    ):
        raise ValueError("Openings differ")
    return np.asarray(ta.CODES)[np.column_stack((left, right))]


def choices(x, agents, role):
    if role not in ROLES:
        raise ValueError("Only validation and test requests")
    for (mode, stage), agent in agents.items():
        for seed in SEEDS:
            for batch in batches(x):
                rows = pair(batch, agent, seed)
                for q, answers in zip(batch.questions, rows, strict=True):
                    yield (q["id"], role, mode, stage, seed or "ensemble", *answers)


def agents(base):
    path = base / "reports/probe-fits.json"
    fits = work.read(path)
    if fits["protocol"] != work.PIN or len(fits["weights"]) != len(pg.MODES) * len(pg.STAGES):
        raise ValueError("Different five-probe experiment")
    result = {}
    for mode in pg.MODES:
        for stage in pg.STAGES:
            key = work.weight(mode, stage)
            result[mode, stage] = cpu.Searcher.open(
                base / "weights" / key, mode=mode, sha256=fits["weights"][key]
            )
    return result


def record(base, out, source):
    players = agents(base)
    stream = io.StringIO()
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(FIELDS)
    identities = {}
    n = 0
    for role in ROLES:
        x = source.inputs(role)
        identities[role] = work.proof(x)
        for row in choices(x, players, role):
            writer.writerow(row)
            n += 1
        print(role, n, flush=True)
    raw = stream.getvalue().encode()
    path = out / "probe-choices.csv.gz"
    zipped = work.store(path, gzip.compress(raw, compresslevel=6, mtime=0))
    result = dict(
        protocol=work.PIN,
        fits=digest(base / "reports/probe-fits.json"),
        inputs=identities,
        decisions=n,
        searches=n * len(STYLES),
        probes=n * len(STYLES) * pg.CALLS,
        trials=n * len(STYLES) * pg.CALLS * pg.TRIALS,
        raw=hashlib.sha256(raw).hexdigest(),
        sha256=zipped,
    )
    work.save(out / "probe-choices.json", result)
    print(n, result["raw"])
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    work.options(p)
    p.add_argument(
        "--base", type=Path, default=work.ROOT, help="Directory with weights and reports"
    )
    p.add_argument("--out", type=Path, default=work.REPORTS)
    a = p.parse_args()
    record(a.base, a.out, work.reader(a))
