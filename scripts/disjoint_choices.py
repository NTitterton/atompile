"""Freeze model proposals on the seven-option menu before loading any test returns."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import disjoint_menu as design
import numpy as np
import probe_choices as probes
import turn_choices as policy

from atompile.fetch import digest
from nanollm.gears import disjoint as dj
from nanollm.gears import probe_game as pg
from nanollm.gears import turn_arrays as ta

work = probes.work
fit = policy.fit
OUTPUT = "disjoint-choices.json"
CODES = np.array(ta.CODES)


def names(cfg, short=False):
    single = cfg["single"]
    controls = [*single["primary"], *single["controls"]]
    if short:
        controls = [k for k in controls if "full" not in k and k != "short.transfer"]
    search = cfg["search"]
    adaptive = (
        []
        if short
        else [
            f"{mode}.{stage}.{style}"
            for mode in search["inputs"]
            for stage in search["stages"]
            for style in probes.STYLES
        ]
    )
    return sorted(controls), sorted(adaptive)


def reserved(rows, panel):
    idx = np.flatnonzero([r["cohort"] == "reserved" for r in rows])
    if [rows[i] for i in idx] != [{k: v for k, v in r.items() if k != "codes"} for r in panel]:
        raise ValueError("Disjoint requests do not match the Full Turns menu")
    return idx


def single_actions(a, panel, stage):
    cfg = policy.store.settings()
    records = fit.verify(a, stage)
    rows, x, short = policy.read(a, "test")
    take = reserved(rows, panel)
    allowed = dj.mask(panel)

    def restrict(p):
        return CODES[dj.select(p[take], allowed)].tolist()

    answers = dict(
        short_delivery=restrict(short["delivery"].mean(-1)),
        short_league=restrict(short["league"]),
        base=restrict(policy.tp.forecast(None, x)[0]),
    )
    for arm in dict.fromkeys(r["arm"] for r in records.values()):
        scores = []
        for seed in cfg["seeds"]:
            net = fit.restore(a.out, records[f"{arm}.{seed}"], cfg)
            p, _ = policy.tp.forecast(net, x)
            scores.append(p.astype(np.float64))
        answers[arm] = restrict(np.mean(scores, axis=0))
    weights = {}
    for source in fit.STAGES[: fit.STAGES.index(stage) + 1]:
        for method in ("sft", "league"):
            label = f"{source}-{method}"
            weights[label] = dj.models.POLICIES[label]
            answers["geometry." + label] = list(dj.decisions(panel, label).values())
    return answers, weights


def simulate(agent, batch, allowed, fixed):
    """Mask only after averaging over seeds. Send just the queried reading to the player."""
    if (
        allowed.shape != (len(batch), ta.N)
        or allowed.dtype != bool
        or (allowed.sum(-1) < pg.CALLS).any()
    ):
        raise ValueError("Insufficient options for five distinct measurements")
    hidden = batch.hidden if agent.mode == "joint" else None
    state = agent.start(batch.request, batch.moves, hidden)
    ii = np.arange(len(batch))
    available = allowed.copy()
    opening = state.query()
    queries = []
    for step in range(pg.CALLS):
        p = opening if fixed or step == 0 else state.query()
        action = np.where(available, p.round(8), -np.inf).argmax(-1)
        if not np.isfinite(p).all() or not available[ii, action].all():
            raise ValueError("Invalid proposal")
        available[ii, action] = False
        state.add(action, batch.signals[ii, action])
        queries.append(action)
    acceptance = state.keep()
    if acceptance.shape != (len(batch), pg.CALLS) or not np.isfinite(acceptance).all():
        raise ValueError("Invalid final scores")
    order = np.stack(queries, axis=1)
    chosen = order[ii, acceptance.round(8).argmax(-1)]
    return np.column_stack((order, chosen))


def search(a, panel):
    source = work.Source(cache=a.cache, reports=a.reports)
    data = source.inputs("test")
    idx = reserved(data.questions, panel)
    x = replace(
        data,
        questions=tuple(data.questions[i] for i in idx),
        request=data.request[idx],
        moves=data.moves[idx],
        hidden=data.hidden[idx],
        signals=data.signals[idx],
    )
    allowed = dj.mask(panel)
    active = probes.agents(a.base)
    results = {}
    for (mode, stage), agent in active.items():
        pair = []
        for kind in probes.STYLES:
            parts = []
            at = 0
            for part in probes.batches(x):
                flags = allowed[at : at + len(part)]
                parts.append(simulate(agent, part, flags, kind == "fixed"))
                at += len(part)
            codes = np.concatenate(parts)
            pair.append(codes)
            results[f"{mode}.{stage}.{kind}"] = CODES[codes].tolist()
        if not np.array_equal(pair[0][:, 0], pair[1][:, 0]):
            raise ValueError("Different opening moves")
    return results


def validate(panel, cfg, record, short=False):
    ids = [row["id"] for row in panel]
    single = record["single"]
    search = record["search"]
    if (
        record["ids"] != ids
        or (sorted(single), sorted(search)) != names(cfg, short)
        or record["menu"] != dj.PIN
        or record["plan"] != design.PIN
        or record["short_only"] is not short
    ):
        raise ValueError("Inconsistent submissions")
    openings = {}
    answers = {}
    for key, col in [*single.items(), *search.items()]:
        if len(col) != len(panel):
            raise ValueError("Missing decisions")
        if key in search:
            starts = []
            for hist, row in zip(col, panel, strict=True):
                moves = hist[:-1]
                if (
                    len(moves) != pg.CALLS
                    or len(set(moves)) != len(moves)
                    or not set(moves) <= set(row["codes"])
                    or hist[-1] not in moves
                ):
                    raise ValueError("Invalid history or submitted an unmeasured proposal")
                starts.append(hist[0])
            if openings.setdefault(key.rsplit(".", 1)[0], starts) != starts:
                raise ValueError("Different openings")
            selected = [v[-1] for v in col]
        else:
            selected = col
        if any(c not in r["codes"] for c, r in zip(selected, panel, strict=True)):
            raise ValueError("Invalid single proposal")
        answers[key] = np.array([ta.CODES.index(c) for c in selected])
    return answers


def build(a):
    cfg = design.settings()
    panel = dj.questions()
    stage = "short" if a.short_only else "full"
    single, weights = single_actions(a, panel, stage)
    fits = [fit.FITS["short"]]
    if not a.short_only:
        fits.extend([fit.FITS["full"], "probe-fits.json"])
    result = dict(
        plan=design.PIN,
        menu=dj.PIN,
        script=digest(Path(__file__)),
        selection=digest(Path(dj.__file__)),
        fits={k: digest(a.reports / k) for k in fits},
        weights=weights,
        short_only=a.short_only,
        ids=[q["id"] for q in panel],
        single=single,
        search={} if a.short_only else search(a, panel),
    )
    answers = validate(panel, cfg, result, a.short_only)
    out = a.dest or a.reports / OUTPUT
    if a.short_only and out.name == OUTPUT:
        raise ValueError("Keep demonstration output separate")
    work.save(out, result)
    print(len(panel), len(answers), sum(map(len, answers.values())), digest(out))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    fit.options(p)
    p.add_argument("--base", type=Path, default=work.ROOT, help="Root with probe weights")
    p.add_argument("--dest", type=Path)
    p.add_argument("--short-only", action="store_true")
    args = p.parse_args()
    fit.prepare()
    build(args)
