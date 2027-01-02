"""Was a high-coverage two-tooth design screened out by the first time step?"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from . import brake_transfer as previous
from .fetch import digest

d, score = previous.d, previous.score
CFG = Path("configs/rim-survey.json")
PIN = "a75907ba9407b404780a9042d7505ba43301d0259d62b54bf6122a1253f99d4e"
PLAN = Path("reports/rim-survey-plan.json")
REPORT = Path("reports/rim-survey.json")
RAW = d.archive(REPORT)
LIMIT = 12_000_000
REF = d.REFERENCE
FINE = previous.PANELS


def settings():
    if CFG.is_symlink() or digest(CFG) != PIN:
        raise ValueError("Changed survey")
    cfg = json.loads(CFG.read_bytes())
    for key, pin in cfg["sources"].items():
        path = Path(key)
        if path.is_symlink() or digest(path) != pin:
            raise ValueError("Different survey input " + key)
    if (
        cfg["uniform"] != REF
        or cfg["orientations"] != d.DRAWINGS["repeat"]
        or cfg["brakes_pN_nm"] != list(d.loads.LOADS)
        or cfg["starts"] != score.N
        or list(FINE) != ["5fs", "1.25fs"]
        or cfg["steps_fs"] != [5, 1.25]
    ):
        raise ValueError("Different grid or family")
    return cfg


def inputs(cfg):
    refs = cfg["sources"]
    draws = d.read(d.PLAN, refs[str(d.PLAN)])
    coarse = previous.game.tasks.load_rows(
        "repeat",
        refs[str(d.PLAN)],
        refs[str(d.REGULAR)],
        draws["drafts"]["repeat"],
        refs[str(previous.p.PRED)],
    )
    layout, record, prior = previous.read_fine(refs[str(previous.OUT)])
    if (
        record["nominations"] != cfg["previous"]
        or layout["measure"] != sorted(prior)
        or record["selection"] != refs[str(previous.SELECT)]
        or layout["sweep"] != refs[str(d.REGULAR)]
        or layout["ballot"] != refs[str(previous.p.PRED)]
        or layout["learned"] != cfg["previous"]["learned"]
        or len(prior) != cfg["known"]
        or not set(prior) <= set(coarse)
        or record["tables"][REF]["robust"] != cfg["baseline"]
        or record["tables"][cfg["previous"]["search"]]["robust"] != cfg["threshold"]
    ):
        raise ValueError("Prior shortlist or observations changed")
    return layout, coarse, prior


def baseline(coarse):
    return sorted(
        coarse, key=lambda w: (-coarse[w].robust.bit_count(), -int(coarse[w].rewards().sum()), w)
    )


def schedule():
    cfg = settings()
    layout, coarse, prior = inputs(cfg)
    ranked = baseline(coarse)
    groups = {n: [w for w in ranked if len(previous.edits(w)) == n] for n in range(3)}
    doubles = groups[2]
    singles = groups[1]
    if (
        groups[0] != [REF]
        or len(singles) != cfg["single"]
        or len(doubles) != cfg["double"]
        or doubles[:24] != layout["shortlist"]
        or doubles[24] != layout["first_excluded"]
        or d.stamp(doubles) != layout["order"]
        or set(prior) != {REF, *doubles[:24], layout["learned"]}
    ):
        raise ValueError("Incorrect historical field ranking")
    todo = [REF, *sorted(set(coarse) - set(prior))]
    return dict(
        version="rim-survey-plan-1",
        protocol=PIN,
        source=digest(Path(__file__)),
        coarse=cfg["sources"][str(d.REGULAR)],
        refined=cfg["sources"][str(previous.OUT)],
        order=dict(single=singles, double=doubles),
        known=sorted(prior),
        measure=todo,
        control=REF,
        new=len(todo) - 1,
        launches=len(todo) * 1280,
    )


def locked(pin):
    plan = d.read(PLAN, pin)
    if d.encode(plan) != d.encode(schedule()):
        raise ValueError("Different registered inventory")
    return plan


def merged(plan, data, old):
    if (
        sorted(data) != plan["measure"]
        or sorted(old) != plan["known"]
        or set(old) & set(data) != {REF}
    ):
        raise ValueError("Unexpected changed wheels")
    fresh = {}
    for w, pair in data.items():
        if set(pair) != set(FINE):
            raise ValueError("Missing time step")
        fresh[w] = {k: score.Result.unpack(pair[k]) for k in FINE}
    if any(old[REF][k].pack() != data[REF][k] for k in FINE):
        raise ValueError("Changed historical control")
    all_rows = {**fresh, **old}
    if set(all_rows) != {REF, *plan["order"]["single"], *plan["order"]["double"]}:
        raise ValueError("Incomplete rim family")
    return all_rows


def fractions(ref, other, mask):
    if not mask:
        return None
    a, b = score.common(ref, mask), score.common(other, mask)

    def raw(v):
        return [v["uniform_u_eV"], v["supply_u_eV"]]

    x, y = raw(a), raw(b)
    return dict(
        reference=x,
        candidate=y,
        better=y[0] * x[1] > x[0] * y[1],
        change=b["uniform_fraction"] - a["uniform_fraction"],
    )


def compared(coarse, ref, current):
    base = ref[FINE[0]].robust & ref[FINE[1]].robust
    mask = current[FINE[0]].robust & current[FINE[1]].robust
    matched = base & mask
    work = {key: fractions(ref[key], current[key], matched) for key in FINE}
    steps = {key: current[key].robust.bit_count() for key in FINE}
    more = mask.bit_count() > base.bit_count() and all(
        steps[key] > ref[key].robust.bit_count() for key in FINE
    )
    qualified = bool(more and matched and all(v["better"] for v in work.values()))
    return dict(
        **score.dual(*(current[k] for k in FINE)),
        coarse=coarse.robust.bit_count(),
        steps=steps,
        gained=(mask & ~base).bit_count(),
        lost=(base & ~mask).bit_count(),
        shared=matched.bit_count(),
        work=work,
        coverage=more,
        qualified=qualified,
    )


def rank(candidates, records):
    return sorted(candidates, key=lambda w: (-records[w]["robust"], -records[w]["credit"], w))


def choose(order, table):
    if (
        not order["double"]
        or len(table) != 1 + len(order["single"]) + len(order["double"])
        or set(table) != {REF, *order["double"], *order["single"]}
    ):
        raise ValueError("One record per distinct signed orientation required")
    eligible = [w for w in table if w != REF and table[w]["qualified"]]
    matched = min(rank(eligible, table), key=lambda w: table[w]["lost"], default=None)
    return dict(full=rank(order["double"], table)[0], matched=matched)


def overview(order, table):
    if not order:
        raise ValueError("Empty family")
    ranks = rank(order, table)
    values = [table[w] for w in order]
    winner = ranks[0]
    return dict(
        size=len(order),
        best=winner,
        best_coarse_rank=order.index(winner) + 1,
        order_sha256=d.stamp(ranks),
        joint_distribution=dict(sorted(Counter(str(v["robust"]) for v in values).items())),
        above_reference=sum(v["robust"] > table[REF]["robust"] for v in values),
        above_three_counts=sum(v["coverage"] for v in values),
        qualified=sum(v["qualified"] for v in values),
    )


def grade(cfg, plan, coarse, all_rows):
    if set(coarse) != set(all_rows):
        raise ValueError("Wrong set of drawings")
    table = {w: compared(coarse[w], all_rows[REF], all_rows[w]) for w in sorted(all_rows)}
    order = plan["order"]
    nominations = choose(order, table)
    selected = cfg["previous"]["search"]
    sizes = cfg["stages"]
    double = order["double"]
    best = {str(n): rank(double[:n], table)[0] for n in sizes}
    ranking = rank(double, table)
    winner = nominations["full"]
    if (
        best["24"] != selected
        or winner != best[str(len(double))]
        or table[REF]["robust"] != cfg["baseline"]
        or table[selected]["robust"] != cfg["threshold"]
    ):
        raise ValueError("Previous outcome did not replay")
    return dict(
        tables=table,
        prior=cfg["previous"],
        nominations=nominations,
        limits=best,
        leader_changed=winner != selected,
        primary=table[winner]["robust"] > cfg["threshold"],
        excess=table[winner]["robust"] - cfg["threshold"],
        strict_outside=sum(table[w]["robust"] > cfg["threshold"] for w in double[24:]),
        top24_overlap=len(set(ranking[:24]) & set(double[:24])),
        ranks={
            w: dict(coarse=double.index(w) + 1, fine=ranking.index(w) + 1)
            for w in {winner, selected, cfg["previous"]["learned"], double[0]}
        },
        groups={name: overview(words, table) for name, words in order.items()},
    )


def rebuild(plan, data):
    cfg = settings()
    _, coarse, old = inputs(cfg)
    return grade(cfg, plan, coarse, merged(plan, data, old))


def read(pin, *, deep=False):
    doc = d.read(REPORT, pin)
    if (
        doc["version"] != "rim-survey-1"
        or doc["protocol"] != PIN
        or doc["study"] != digest(Path(__file__))
        or doc["plan"] != digest(PLAN)
        or doc["archive"] != digest(RAW)
        or doc["recorded"] != doc["repeated"]
        or doc["prior"] != settings()["previous"]
    ):
        raise ValueError("Changed fine field outcome")
    plan = locked(doc["plan"])
    if (
        choose(plan["order"], doc["tables"]) != doc["nominations"]
        or doc["recorded"] != plan["launches"]
    ):
        raise ValueError("Unexpected selections")
    if deep:
        data = d.read(RAW, doc["archive"], LIMIT, packed=True)
        if d.stamp(data) != doc["payload"] or any(
            v != doc[k] for k, v in rebuild(plan, data).items()
        ):
            raise ValueError("Cannot reproduce the survey from the launch masks")
    return doc
