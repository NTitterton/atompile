"""Measure the value of feedback in the five-probe experiment from fixed histories."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
from pathlib import Path

import numpy as np
import probe_choices as archive
import probe_inputs as work
import pyarrow.parquet as pq

from atompile.fetch import digest
from nanollm.gears import probe_game as pg
from nanollm.gears import probe_picker as cpu
from nanollm.gears import turn_arrays as ta
from nanollm.gears import turn_metrics as tm

TARGET = "joint.league"
STAGES = tuple(f"{mode}.{stage}" for mode in pg.MODES for stage in pg.STAGES)
PLAYERS = tuple(name + (f".{seed}" if seed else "") for name in STAGES for seed in archive.SEEDS)
WIDTH = pg.CALLS + 3


def load(folder, source):
    """Check ordering, budgets, legality and both short selectors before opening any labels."""
    report = work.read(folder / "probe-choices.json")
    file = folder / "probe-choices.csv.gz"
    n = sum(ta.SIZES[k] for k in archive.ROLES) * len(PLAYERS)
    if (
        report["protocol"] != work.PIN
        or report["fits"] != digest(folder / "probe-fits.json")
        or report["sha256"] != digest(file)
        or report["decisions"] != n
        or report["searches"] != 2 * n
        or report["probes"] != 2 * n * pg.CALLS
        or report["trials"] != 2 * n * pg.CALLS * pg.TRIALS
    ):
        raise ValueError("Different decision archive")
    raw = gzip.decompress(file.read_bytes())
    if hashlib.sha256(raw).hexdigest() != report["raw"]:
        raise ValueError("Changed histories")
    reader = csv.reader(io.StringIO(raw.decode()))
    if next(reader, None) != archive.FIELDS:
        raise ValueError("Different choice fields")
    output = {}
    for role in archive.ROLES:
        x = source.inputs(role)
        if report["inputs"][role] != work.proof(x):
            raise ValueError("Different observations")
        decisions = {}
        for player in PLAYERS:
            rows = []
            name = player.split(".")
            if len(name) == 2:
                name.append("ensemble")
            for q in x.questions:
                row = next(reader, [])
                if len(row) != len(archive.FIELDS) or row[:5] != [q["id"], role, *name]:
                    raise ValueError("Different player, order or request")
                rows.append([ta.CODES.index(code) for code in row[5:]])
            a, b = np.split(np.array(rows), 2, axis=1)
            validate(x, a, b)
            decisions[player] = (a, b)
        output[role] = (x.questions, decisions)
    if next(reader, None) is not None:
        raise ValueError("Unexpected decisions")
    return output["test"]


def validate(x, left, right):
    if not np.array_equal(left[:, 0], right[:, 0]):
        raise ValueError("Mismatched opener")
    for matrix in (left, right):
        if matrix.shape != (len(x), WIDTH):
            raise ValueError("Incomplete experiment")
        attempts = matrix[:, : pg.CALLS]
        keep = (attempts == matrix[:, pg.CALLS, None]).argmax(-1)
        measured = archive.summarize(x, cpu.Search(attempts, keep, ()))
        if not np.array_equal(matrix, measured):
            raise ValueError("Wrong short selector or illegal commitment")


def game_for(rows, source):
    info = work.read(source.reports / "full-test.json")
    name = "cycles"
    if info["protocol"] != source.cfg["parent"]:
        raise ValueError("Wrong test labels")
    ref = info["roles"]["test"][name]
    if source.snapshot is not None:
        table = ta.read(source.snapshot, "test", name)
    else:
        path = source.cache / name / "test.parquet"
        if digest(path) != ref["sha256"]:
            raise ValueError("Changed full-turn archive")
        table = pq.ParquetFile(path).read(use_threads=False)
    scores = ta.unpack(name, table, [q["id"] for q in rows])
    if {k: ta.array_key(v) for k, v in scores.items()} != ref["columns"]:
        raise ValueError("Test columns differ from the frozen evidence")
    return ta.Game(rows, scores["delivery"], scores["passed"])


def list_values(game, matrix):
    a = matrix[:, : pg.CALLS]
    take = np.arange(len(game))[:, None], a
    y = game.delivery[take].mean(-1)
    p = game.passed[take].all(-1)
    top = y.argmax(-1)
    chosen = matrix[:, pg.CALLS]
    best = a[np.arange(len(game)), top]
    left = game.delivery[tm.choices(game, chosen)].mean(-1)
    peak = y.max(-1)
    if np.any(left > peak):
        raise ValueError("Selected score exceeds all available scores")
    return dict(
        first=a[:, 0], selected=chosen, short=matrix[:, -2], league_score=matrix[:, -1], best=best
    ), dict(
        best_curve=np.maximum.accumulate(y, axis=1).mean(0).tolist(),
        possible_curve=np.logical_or.accumulate(p, axis=1).sum(0).tolist(),
        accepted_by_attempt=(a == chosen[:, None]).sum(0).tolist(),
        opportunity_missed=float((peak - left).mean()),
        possible_perfect=int(p.any(-1).sum()),
        best_used=int((left == peak).sum()),
    )


def comparison(panel, lhs, rhs, *, interval):
    result = panel.compare(lhs, rhs, interval=interval)
    a, x = panel.outcome(lhs)
    b, y = panel.outcome(rhs)
    result["cases"]["by_condition"] = {
        key: dict(
            passed_left=int(a[:, i].sum()),
            passed_right=int(b[:, i].sum()),
            left=float(x[:, i].mean()),
            right=float(y[:, i].mean()),
            delivery=panel.metric(x[:, i] - y[:, i], interval=interval),
        )
        for i, key in enumerate(ta.CASES)
    }
    return result


def measure(game, moves, cfg):
    panel = tm.Panel.create(game, cfg["bootstrap"])
    outcomes = {}
    histories = {}
    for player, (a, b) in moves.items():
        a_picks, ax = list_values(game, a)
        b_picks, bx = list_values(game, b)
        overlap = (a[:, :5, None] == b[:, None, :5]).any(-1).sum(-1)
        same = np.logical_and.accumulate(a[:, :5] == b[:, :5], axis=1)
        left, right = a_picks["selected"], b_picks["selected"]
        histories[player] = dict(
            adaptive=ax,
            fixed=bx,
            shared_prefix=same.sum(0).tolist(),
            overlap_histogram=np.bincount(overlap, minlength=6).tolist(),
            adaptive_minus_fixed=comparison(panel, left, right, interval=player in STAGES),
        )
        outcomes[player] = left
        outcomes[player + ".fixed"] = right
        if player in STAGES:
            for prefix, options in (("", a_picks), (".fixed", b_picks)):
                for label in ("best", "short", "league_score", "first"):
                    if prefix and label == "first":
                        continue
                    outcomes[player + prefix + "." + label] = options[label]
    main = outcomes[TARGET]
    pairs = [*cfg["secondary"], TARGET + ".best"]
    conditions = {}
    for mesh in sorted({q["mesh"] for q in game.questions}):
        ii = np.array([q["mesh"] == mesh for q in game.questions])
        conditions[mesh] = {}
        for k in [TARGET, TARGET + ".fixed", *pairs]:
            p, y = panel.outcome(outcomes[k])
            conditions[mesh][k] = dict(
                n=int(ii.sum()),
                delivery=float(y[ii].mean()),
                perfect=int(p[ii].all(-1).sum()),
                passed=int(p[ii].sum()),
            )
    return dict(
        requests=len(game),
        strata=[[*k, len(v)] for k, v in panel.groups.items()],
        baselines=tm.baseline(game),
        players=histories,
        summaries={name: panel.summary(pick) for name, pick in outcomes.items()},
        joint_league_minus={k: comparison(panel, main, outcomes[k], interval=True) for k in pairs},
        by_mesh=conditions,
    )


def study(folder, source):
    rows, archive_picks = load(folder, source)
    game = game_for(rows, source)
    reserved = np.array([q["position"] > 26 for q in rows])
    if (
        len(rows) != 960
        or reserved.sum() != 336
        or any(
            r["cohort"] != ("reserved" if keep else "earlier")
            for r, keep in zip(rows, reserved, strict=True)
        )
        or len(tm.cells(rows)) != 24
    ):
        raise ValueError("Wrong test partition")
    out = {}
    for group, idx in (("reserved", np.flatnonzero(reserved)), ("all", np.arange(len(game)))):
        part = ta.Game(tuple(rows[i] for i in idx), game.delivery[idx], game.passed[idx])
        chosen = {k: (a[idx], b[idx]) for k, (a, b) in archive_picks.items()}
        result = measure(part, chosen, source.cfg["compare"])
        print(group, result["players"][TARGET]["adaptive_minus_fixed"]["delivery"])
        out[group] = result
    return dict(
        protocol=work.PIN,
        decisions=digest(folder / "probe-choices.json"),
        evidence=digest(source.reports / "full-test.json"),
        code=digest(Path(__file__)),
        metrics=digest(Path(tm.__file__)),
        panels=out,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    work.options(p)
    p.add_argument("--choices", type=Path, help="Directory with the local fits and choices reports")
    p.add_argument("--dest", type=Path, default=work.REPORTS / "probe-results.json")
    args = p.parse_args()
    value = study(args.choices or args.reports, work.reader(args))
    work.save(args.dest, value)
    print(digest(args.dest))
