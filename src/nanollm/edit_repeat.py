"""One program per request with each frozen checkpoint and tooth sampling rule."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from . import edit_exposure
from .gears.tournament import fingerprint
from .library import analysis, physical
from .synthesis import space

PLAN = Path("configs/edit-repeat.json")
ROOT = Path("runs/edit-repeat")
REPORT = Path("reports/edit-repeat.json")
EXPERIMENTAL = Path("artifacts/alternatives/nanollm-assembly-rl")
ARMS = tuple(
    f"{policy}_{label}" for policy in edit_exposure.MODELS for label in edit_exposure.VARIANTS
)
SFT, ADJUSTED, UNIFORM, RL, ADJUSTED_RL, UNIFORM_RL = ARMS


def requests():
    return physical.operating_tests(physical.read(physical.PLAN), physical.read(physical.PREVIOUS))


def targets(domain, reqs, values, *, fresh):
    """The third arm at each mount changes just the two cuts with identical random draws."""
    result = []
    for i, (req, fields) in enumerate(zip(reqs, values, strict=True)):
        if fields["request"] != req.record() or set(fields) != {"request", *edit_exposure.MODELS}:
            raise ValueError("Changed edit response or question")
        menus = domain.choices(req.window.pair)
        spec = {}
        for model in edit_exposure.MODELS:
            alternatives = edit_exposure.choices(
                menus, fields[model], ("repeat/" if fresh else "") + str(i)
            )
            for variant in edit_exposure.VARIANTS:
                spec[model + "_" + variant] = alternatives[variant]
        if spec[UNIFORM][:2] != spec[UNIFORM_RL][:2]:
            raise ValueError("Independent controls would change the comparison")
        result.append([spec[name] for name in ARMS])
    return result


def check_window(cfg, domain, index, req, choice, row):
    """Return the 24 typed rows after validation, including duplicate program outcomes."""
    from atompile import assemblies

    cases = space.stresses(cfg, req, "test", index)
    if (
        row["index"] != index
        or row["request"] != req.record()
        or row["conditions"] != cases
        or len(cases) != 4
        or [a["program"] for a in row["attempts"]] != choice
    ):
        raise ValueError("Different programs, question or stress panel")
    seen = {}
    for j, (method, attempt) in enumerate(zip(ARMS, row["attempts"], strict=True)):
        key = tuple(attempt["program"])
        if seen.setdefault(key, attempt) != attempt:
            raise ValueError("Duplicate program changed its measurements")
        yield from assemblies.runs(cfg, domain, "test", req, j, attempt, method, cases)


def common(rows, a, b):
    """Conditional diagnostic. The main comparison includes every failure."""
    seq = []
    for r in rows:
        pair = [r["attempts"][ARMS.index(k)]["outcomes"] for k in (a, b)]
        seq.extend(
            (x, y) for x, y in zip(*pair, strict=True) if x["admissible"] and y["admissible"]
        )
    return dict(
        passes=len(seq),
        delivery=[math.fsum(v[i]["delivery_fraction"] for v in seq) / len(seq) for i in range(2)]
        if seq
        else None,
        load_work_ev=[math.fsum(v[i]["load_work_ev"] for v in seq) for i in range(2)],
    )


def stats(domain, cfg, reqs, rows):
    """Evaluate all arms on paired windows. The same resample indices apply to all metrics."""
    plan = physical.read(PLAN)
    if (
        tuple(plan["arms"]) != ARMS
        or len(reqs) != 128
        or len(rows) != len(reqs)
        or len(set(r.window for r in reqs)) != 128
    ):
        raise ValueError("Incomplete edit comparison")
    groups = {}
    data = {}
    for name, j in zip(ARMS, range(len(ARMS)), strict=True):
        samples = []
        for i, (q, row) in enumerate(zip(reqs, rows, strict=True)):
            if row["request"] != q.record() or row["index"] != i:
                raise ValueError("Unexpected question sequence")
            a = row["attempts"][j]
            metrics = analysis.metrics(a)
            pair, _ = domain.build(q.window, a["program"])
            metrics["atoms"] = len(pair.driver.atoms) + len(pair.follower.atoms)
            samples.append(metrics)
            groups.setdefault(q.window.pair, set()).add(i)
        data[name] = {k: np.asarray([v[k] for v in samples], dtype=float) for k in samples[0]}
    if len(groups) != 4 or any(len(x) != 32 for x in groups.values()):
        raise ValueError("Expect 32 cases per mesh")
    sample = analysis.samples(dict(cfg, bootstrap=plan["bootstrap"]), reqs)
    ci = plan["bootstrap"]["interval"]

    def summary(ids):
        n = len(ids)
        out = {}
        for arm in ARMS:
            v = data[arm]
            averages = {
                k: float(v[k][ids].mean())
                for k in ("score", "delivered_credit", "pass_rate", "atoms")
            }
            sums = {k: int(v[k][ids].sum()) for k in v if k not in averages}
            out[arm] = dict(requests=n, attempts=4 * n, **averages, **sums)
        return out

    metrics = ("score", "delivered_credit", "pass_rate", "all_pass", "atoms")
    contrasts = {}
    for a, b in plan["contrasts"]:
        result = {k: analysis.contrast(data[a][k], data[b][k], sample, ci) for k in metrics}
        result["common"] = common(rows, a, b)
        contrasts[a + "_vs_" + b] = result
    interaction = {}
    for key in metrics:

        def value(method, field=key):
            return data[method][field]

        interaction[key] = analysis.contrast(
            value(ADJUSTED_RL) - value(ADJUSTED), value(RL) - value(SFT), sample, ci
        )
    return dict(
        windows_sha256=fingerprint([q.record() for q in reqs]),
        overall=summary(list(range(len(rows)))),
        mesh={p: summary(sorted(ids)) for p, ids in sorted(groups.items())},
        paired=contrasts,
        change_in_self_play_advantage=interaction,
    )
