"""Evolve a moving surface. Only the population's current sites define each edit menu."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np

from atompile import evolving_paths as study
from atompile.fetch import digest

from . import four_cuts as old
from . import response_field as field

p = old.p
rule = old.rule


def source():
    modules = (
        study,
        field,
        old,
        p,
        p.c,
        old.spring,
        p.spring,
        p.caps,
        old.spring.sectors,
        study.r,
        rule,
        rule.edge,
    )
    return {
        **{x.__name__: digest(Path(x.__file__)) for x in modules},
        __name__: digest(Path(__file__)),
        "runner": digest(Path("scripts/workshop/evolving_paths.py")),
    }


def shape(stock, prior_ids, move):
    new = move.indices(prior_ids)
    driver, body = p.c.stock()
    variant = body.build(new)
    reverse = move.reversed()
    if reverse not in p.choices(new):
        raise p.c.Rejected("irreversible")
    if (
        not np.array_equal(reverse.indices(new), prior_ids)
        or p.composition(variant.part) != stock.counts
        or p.c.mass(driver.atoms) + p.c.mass(variant.part.atoms) != study.MASS
    ):
        raise ValueError("Exchange fails identity or formula check")
    return variant


def novel(stock, ids, move):
    sites = ids.difference(move.fill).union(move.remove)
    return bool(stock.witness(sites))


def menu(stock, root, arm, depth, parent):
    ids = parent["removed"]
    before = frozenset(ids)
    if arm not in study.ARMS or not 1 <= depth <= study.ROUNDS or root not in study.STARTS:
        raise ValueError("Different population")
    actions = p.choices(ids)
    changes = [move for move in actions if novel(stock, before, move)]
    if arm == "field":
        est = field.estimate(
            ids, parent["k_A2"], stock.features, changes, radius=study.RADIUS, outside=True
        )
        order = sorted(changes, key=lambda x: (-est[x].margin, x))
    else:
        est = {}
        key = parent["carbon_sha256"]
        order = sorted(
            changes, key=lambda x: (study.shuffled(root, depth, key, x.remove, x.fill), x)
        )
    trace = [
        [list(move.remove), list(move.fill), est[move].margin if est else None] for move in order
    ]
    desc = dict(
        parent=parent["carbon_sha256"],
        available=len(actions),
        novel=len(order),
        ranking=study.stamp(trace),
    )
    return desc, order, est


def proposals(stock, parent, ordered, seen, info, est):
    # No child is solved here. Yield one ready geometry per call.
    skipped = Counter()
    info["examined"] = 0
    info["tried"] = 0
    info["skipped"] = {}
    for rank, move in enumerate(ordered):
        info["examined"] += 1
        changed = study.step(stock, frozenset(parent["removed"]), move.remove, move.fill)
        ids = sorted(changed)
        carbon = rule.edge.stamp(ids)
        reason = None
        if carbon in seen:
            reason = "repeated"
        else:
            try:
                variant = shape(stock, parent["removed"], move)
            except p.c.Rejected as error:
                reason = str(error)
                if reason not in study.GEOMETRY:
                    raise
        if reason is not None:
            skipped[reason] += 1
            info["skipped"] = dict(skipped)
            continue
        if ids != move.indices(parent["removed"]).tolist():
            raise ValueError("Inconsistent removal indices")
        seen.add(carbon)
        info["tried"] += 1
        prior = est.get(move)
        plan = dict(
            parent=parent["carbon_sha256"],
            rank=rank,
            remove=list(move.remove),
            fill=list(move.fill),
            carbon_sha256=carbon,
            novel=stock.witness(changed),
            center_change_A=variant.checks["center_change_angstrom"],
            caps=len(variant.caps),
            estimate=None if prior is None else dict(margin=prior.margin, lower=list(prior.lower)),
        )
        yield plan, ids


def generation(stock, root, arm, depth, parents, seen):
    streams = []
    menus = []
    for parent in parents:
        desc, ordered, est = menu(stock, root, arm, depth, parent)
        streams.append(proposals(stock, parent, ordered, seen, desc, est))
        menus.append(desc)
    batch = []
    while len(batch) < study.BUDGET:
        initial = len(batch)
        for stream in streams:
            value = next(stream, None)
            if value is not None:
                batch.append(value)
            if len(batch) == study.BUDGET:
                break
        if len(batch) == initial:
            break
    if len(batch) != sum(m["tried"] for m in menus):
        raise ValueError("Changed exchange budget")
    return dict(menus=menus, proposals=[v for v, _ in batch]), [ids for _, ids in batch]


STUDIES = [(radius, False) for radius in range(0, 11, 2)] + [
    (radius, True) for radius in range(4, 11, 2)
]


def calibration(stock):
    """Practice only. How accurate is each local restriction on previously solved exchanges?"""
    source = study.read(
        Path("reports/four-cuts-list.json"),
        study.plan()["sources"]["reports/four-cuts-list.json"],
        12_000_000,
    )
    solved = {
        v["carbon_sha256"]: v for v in source["drawings"]["four"] if v["status"] == "eligible"
    }
    rows = {}
    for root in study.STARTS:
        current = stock.roots[root]
        ids = current["removed"]
        legal = {
            move: solved[key]
            for move in p.choices(ids)
            if (key := rule.edge.stamp(move.indices(ids).tolist())) in solved
        }
        rows[root] = (ids, current["k_A2"], legal)
    ret = {}
    for radius, outside in STUDIES:
        panel = []
        for root, (ids, k, legal) in rows.items():
            forecasts = field.estimate(
                ids, k, stock.features, list(legal), radius=radius, outside=outside
            )
            for move, target in legal.items():
                pred = forecasts[move]
                if any(
                    lo > 1 / actual + 1e-10
                    for lo, actual in zip(pred.lower, target["k_A2"], strict=True)
                ):
                    raise ValueError("Work bound exceeded the reference")
                panel.append(
                    dict(
                        root=root,
                        target=target["carbon_sha256"],
                        remove=list(move.remove),
                        fill=list(move.fill),
                        actual=target["margin"],
                        forecast=pred.margin,
                    )
                )
        ret[("mobile" if outside else "edit") + str(radius)] = panel
    return ret


def initial(stock):
    out = {}
    for root in study.STARTS:
        d = stock.roots[root]
        cut, ids = old.reconstruct("four", d["paths"])
        if ids != d["removed"] or old.stiffness(cut.part) != d["k_A2"]:
            raise ValueError("Changed starting wheel")
        start = {d["carbon_sha256"]}
        proposals_by_arm = {}
        for arm in study.ARMS:
            proposal, _ = generation(stock, root, arm, 1, [d], start.copy())
            if len(proposal["proposals"]) != study.BUDGET:
                raise ValueError("Not enough exchanges")
            proposals_by_arm[arm] = proposal
        desc, ordered, est = menu(stock, root, "field", 1, d)
        inventory = list(proposals(stock, d, ordered, start.copy(), desc, est))
        choices = [
            set(row["carbon_sha256"] for row in panel["proposals"])
            for panel in proposals_by_arm.values()
        ]
        if not set.union(*choices) <= set(v["carbon_sha256"] for v, _ in inventory):
            raise ValueError("Different available geometries")
        out[root] = dict(
            base=d["carbon_sha256"],
            margin=d["margin"],
            census=desc,
            shared=len(set.intersection(*choices)),
            arms=proposals_by_arm,
        )
    return dict(
        version="evolving-roots-1",
        protocol=study.PIN,
        reader=source(),
        roots=out,
        stock_sites=len(stock.covered),
        calibration=calibration(stock),
    )


def solve(stock, arm, proposal, ids):
    # Rebuild all bonds and release every free carbon before measuring the child.
    _, body = p.c.stock()
    variant = body.build(ids)
    if (
        rule.edge.stamp(ids) != proposal["carbon_sha256"]
        or p.composition(variant.part) != stock.counts
        or len(variant.caps) != proposal["caps"]
        or variant.checks["center_change_angstrom"] != proposal["center_change_A"]
        or stock.witness(ids) != proposal["novel"]
    ):
        raise ValueError("Changed child geometry")
    k = old.stiffness(variant.part)
    result = dict(proposal, k_A2=k, margin=study.margin(stock.features, k))
    study.validate(result, stock, arm)
    return result


def evolve(stock, initial, root, arm, reverse, lookup, store, ack):
    """Checkpoint a whole generation. Regenerate all proposed actions on a resume."""
    start = stock.roots[root]
    parents = [start]
    seen = {start["carbon_sha256"]}
    iterations = []
    for depth in range(1, study.ROUNDS + 1):
        panel, positions = generation(stock, root, arm, depth, parents, seen)
        if depth == 1 and study.encode(panel) != study.encode(initial["roots"][root]["arms"][arm]):
            raise ValueError("First moves differ from the precommitment")
        plan = dict(round=depth, menus=panel["menus"])
        proposals = panel["proposals"]
        now = lookup(depth)
        fresh = now is None
        if fresh:
            batch = list(zip(proposals, positions, strict=True))
            if reverse:
                batch.reverse()
            results = [solve(stock, arm, x, y) for x, y in batch]
            if reverse:
                results.reverse()
            now = dict(plan, children=results)
        results = now["children"]
        check = [{k: v for k, v in x.items() if k not in ("margin", "k_A2")} for x in results]
        if study.encode(dict(plan, children=proposals)) != study.encode(dict(now, children=check)):
            raise ValueError("Different proposals on resume")
        for record in results:
            study.validate(record, stock, arm)
        study.assess_menu(plan["menus"], parents, results)
        ack(depth, now)
        if fresh:
            store(depth, now)
        iterations.append(now)
        carbon = {v["carbon_sha256"]: x for v, x in zip(proposals, positions, strict=True)}
        parents = [dict(row, removed=carbon[row["carbon_sha256"]]) for row in study.best(results)]
        if not parents:
            break
    study.history(stock, initial, root, arm, iterations)
    return iterations
