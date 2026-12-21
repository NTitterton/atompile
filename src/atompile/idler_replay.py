"""Replay the player directly from the shared-idler tables on another CPU."""

from __future__ import annotations

import math

import numpy as np

from nanollm.transmission import dynamics as dyn
from nanollm.transmission import play
from nanollm.transmission.export import record_hash


def close(a, b):
    # Rounding of tanh and of sums over a few encounters depends on libm and Python.
    return a == b or (
        isinstance(a, float)
        and isinstance(b, float)
        and math.isclose(a, b, rel_tol=0, abs_tol=2e-15)
    )


def prior(policies, predictions):
    if len(policies) != 2:
        raise ValueError("Need both pair distributions")
    raw = []
    for i, policy in enumerate(policies):
        req = play.space.Request(
            play.space.Window(("S8-S16", "S16-S16")[i], dyn.CENTERS[i], 0, (900, -900)[i], 50),
            8,
            "delivery",
        )
        if policy.data["request"] != req.record():
            raise ValueError("Different pair observation")
        if i == 0:
            codes = policy.data["fields"][0]["codes"]
            cuts = tuple(int(code[1:]) for code in codes)
            if len(cuts) != 44 or tuple(sorted(set(cuts))) != cuts or cuts[0] != 0:
                raise ValueError("Changed cut menu")
            mounts = tuple(tuple(range(n)) for n in (9, 7, 16))
            pair = (cuts, cuts, *mounts)
        fields = policy.validate(policy.data["prompt"], play.replay.groups(pair))
        raw.append([f["logp"] for f in fields])
    scores = play.combine(*raw)
    options = (cuts,) * 3 + mounts * 2
    best = [menu[np.argmax(s)] for menu, s in zip(options, scores, strict=True)]
    if best != predictions["greedy"]:
        raise ValueError("Different greedy train")
    return options, scores


def take(stream, label, stage, programs, cases, epoch=None):
    # Preserve row order. A candidate can have an identical geometry to another move.
    batch = []
    for i, program in enumerate(programs):
        moves = []
        for j, duty in enumerate(cases):
            r = next(stream, None)
            if not r or (
                r["label"],
                r["stage"],
                r["epoch"],
                r["candidate"],
                r["case"],
                r["program"],
            ) != (label, stage, epoch, i, j, list(program)):
                raise ValueError("Different move or order in shared-idler replay")
            if f"{r['arm']}-{r['seed']}" != label:
                raise ValueError("Changed training arm or seed")
            if stage == "game":
                spans = [
                    base + dyn.SPACING[x] + dx
                    for base, x, dx in zip(
                        dyn.CENTERS, program[3::3], (duty.dx1, duty.dx2), strict=True
                    )
                ]
                heights = [dyn.AXIAL[program[4]] + duty.dz1, dyn.AXIAL[program[7]] + duty.dz2]
                if (
                    r["start"],
                    r["load_pn_nm"],
                    r["pitch_ps"],
                    r["cold"],
                    r["scale"],
                    r["span_angstrom"],
                    r["axial_angstrom"],
                ) != (duty.start, duty.load, duty.pitch, duty.cold, duty.scale, spans, heights):
                    raise ValueError("Changed training condition")
            moves.append(r)
        batch.append(moves)
    return batch


def restore(cfg, arm, seed, prior, options, train, validation):
    p = cfg["search"]
    label = f"{arm}-{seed}"
    rng = np.random.default_rng(seed)
    player = play.Player(options, prior, p)
    archive = {}
    for epoch in range(p["rounds"]):
        cases = play.train_panel(p, rng)
        moves, opponents = player.sample(rng)
        entries = take(train, label, "game", moves, cases, epoch)
        payoffs = []
        for left, right, opponent in zip(entries[::2], entries[1::2], opponents, strict=True):
            value = float(play.duel(left, right))
            recorded = left[0]["payoff"]
            if (
                not close(value, recorded)
                or any(r["opponent_epoch"] != opponent for r in left + right)
                or any(r["payoff"] != recorded for r in left)
                or any(r["payoff"] != -recorded for r in right)
            ):
                raise ValueError("Changed opponent or duel outcome")
            payoffs.append(value)
        if arm.endswith("_play"):
            player.update(moves[::2], payoffs)
        for move, batch in zip(moves, entries, strict=True):
            archive.setdefault(tuple(move), []).extend(batch)
    p = cfg["selection"]
    for stage, n in (("qualify", p["shortlist"]), ("cycle", p["finalists"])):
        selected = sorted(archive, key=lambda c: play.ranking(c, archive[c]))[:n]
        results = take(validation, label, stage, selected, play.panel(p, stage))
        archive = dict(zip(selected, results, strict=True))
    return min((play.grade(cmd, rows) for cmd, rows in archive.items()), key=play.rank_result)


def verify(cfg, report, policies, training, qualification):
    receipt = report["selection"]
    if (
        record_hash(receipt) != report["locked"]
        or record_hash(report["predictions"]) != receipt["predictions"]
    ):
        raise ValueError("Changed idler lock or predictions")
    options, model = prior(policies, report["predictions"])
    train = iter(training)
    validation = iter(qualification)
    programs = {}
    representatives = {}
    for arm in cfg["arms"]:
        start = model if arm.startswith("model") else [np.zeros(len(m)) for m in options]
        champions = []
        for seed, stored in zip(cfg["search"]["seeds"], receipt["validation"][arm], strict=True):
            best = restore(cfg, arm, seed, start, options, train, validation)
            if best.keys() != stored.keys() or any(
                not close(v, stored[k]) for k, v in best.items()
            ):
                raise ValueError("Changed qualification decision")
            name = f"{arm}-{seed}"
            champions.append((name, best))
            programs[name] = best["program"]
        representatives[arm] = min(champions, key=lambda x: play.rank_result(x[1]))[0]
    m = programs[representatives["model_play"]]
    controls = dict(
        center=cfg["reference"],
        manual=cfg["manual"],
        model_greedy=report["predictions"]["greedy"],
        intact=[0, 0, 0] + m[3:],
    )
    programs.update(controls)
    if (
        next(train, None) is not None
        or next(validation, None) is not None
        or receipt["representatives"] != representatives
        or programs != receipt["programs"]
        or receipt["subset"] != [*representatives.values(), *controls]
    ):
        raise ValueError("Different test programs")
