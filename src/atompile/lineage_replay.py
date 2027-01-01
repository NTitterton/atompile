"""Audit a complete Carbon Lineages download with recorded observations only."""

from __future__ import annotations

import json
from collections import Counter

from . import carbon_lineages as m
from . import cut_replay as base

e, v, t, c, q, p = m.e, m.v, m.t, m.c, m.q, m.p
joined = m.joined


def require(d, h):
    if tuple(d) != tuple(m.PLANS) or tuple(h) != tuple(m.PLANS):
        raise ValueError("Missing lineage plans")
    if h["rules"] != e.PIN or h["recipe"] != m.recipe.PIN:
        raise ValueError("Wrong rules or stock")
    sources = d["rules"]["sources"]
    for name in (
        "parent",
        "wheels",
        "four",
        "library",
        "fit",
        "prompts",
        "examples",
        "predictions",
    ):
        if sources[f"reports/{m.PLANS[name]}.json"] != h[name]:
            raise ValueError("Unexpected training, geometry or control source")
    roots, search, doc, picks, seen = [
        d[k] for k in ("roots", "search", "questions", "choices", "forces")
    ]
    if (
        sources["configs/two-bridges.json"] != h["bridges"]
        or sources["reports/sign-readouts.json.gz"] != d["predictions"]["archive"]
        or h["schedules"] != q.SCHEDULE
        or h["fit"] != q.FIT
        or h["prompts"] != q.TOKENS
        or d["examples"]["protocol"] != p.PIN
        or d["schedules"]["inputs"][str(p.PLAN)] != h["examples"]
        or d["schedules"]["inputs"][str(p.PRED)] != h["predictions"]
        or d["schedules"]["protocol"] != v.m.PIN
        or d["four"]["nominal_pN_nm"] != e.cut.TORQUE
        or d["four"]["states"] != d["four"]["repeated"]
        or d["library"]["protocol"] != e.r.PIN
        or e.stamp(d["library"]["features"]) != e.bridge.SOURCE
        or tuple(d["rules"]["starts"]) != e.STARTS
    ):
        raise ValueError("Changed initial drawings or forecasters")
    if (
        any(x["protocol"] != e.PIN for x in (roots, search, doc, picks, seen))
        or [x["version"] for x in (roots, search, doc, picks, seen)]
        != [
            "evolving-roots-1",
            "evolving-search-1",
            "evolving-questions-1",
            "evolving-choices-1",
            "evolving-paths-1",
        ]
        or roots["stock_sites"] != 525
        or search["roots"] != h["roots"]
        or search["code"] != roots["reader"]
        or seen["solver"] != roots["reader"]
        or seen["reader"] != doc["reader"]
        or picks["reader"] != doc["reader"]
        or doc["panel"]["search"] != h["search"]
        or seen["search"] != h["search"]
        or picks["questions"] != h["questions"]
        or seen["questions"] != h["questions"]
        or seen["choices"] != h["choices"]
        or seen["library"] != d["fixture"]["simulator"]
        or seen["nominal_pN_nm"] != e.cut.TORQUE
        or seen["jobs"] != picks["jobs"]
        or seen["states"] != seen["repeated"]
        or doc["labels"] != list(p.LABELS)
        or doc["shifts"] != list(p.SHIFTS)
        or doc["tokens"]["rows"] != q.N
        or doc["tokens"]["queries"] != p.COLS
        or doc["training"]["training"] != h["fit"]
        or doc["training"]["plan"] != h["examples"]
        or picks["sources"] != doc["panel"]["sources"]
        or picks["scores"] != t.TOTAL
        or search["traversals"] != 2
    ):
        raise ValueError("Different search, inference or force plan")


def stock(d, lab):
    f = d["library"]["features"]
    parent = d["parent"]["drawings"][e.cut.START]
    original = frozenset(parent["removed"])
    covered = frozenset(i for chain in f["chains"] for i in chain[1])
    counts = tuple(a - b for a, b in zip(f["composition"], e.r.LOSS, strict=True))
    if (
        e.stamp(f) != e.bridge.SOURCE
        or counts != m.COMPOSITION
        or sorted(original) != list(lab.stock.base)
        or len(covered) != 525
        or e.cut.edge.stamp(sorted(original)) != f["carbon_sha256"]
        or d["wheels"]["features"]["chains"] != f["chains"][:20]
    ):
        raise ValueError("Different reference wheel")
    candidates = {
        r["carbon_sha256"]: r for r in d["wheels"]["drawings"]["four"] if r["status"] == "eligible"
    }
    starts = {}
    for k in e.STARTS:
        row = candidates[lab.start[k]]
        ids = lab.stock.removed(k)
        measured = d["four"]["drawings"][k]
        if (
            measured["removed"] != ids
            or measured["carbon_sha256"] != lab.start[k]
            or measured["mass_mDa"] != e.MASS
            or measured["paths"] != row["paths"]
            or measured["follower"] != lab.build(k, e.ARMS[0], lab.start[k])[1].signature()
            or row["margin"] != e.margin(f, row["k_A2"])
        ):
            raise ValueError("Different starting layout")
        starts[k] = dict(removed=ids, **row)
    return e.Stock(original, covered, counts, f, starts)


def reconstruct(db):
    """Deinterleave the three tables, preserving empty terminal generations."""
    data = {root: {arm: [] for arm in m.ARMS} for root in m.STARTS}
    for row in joined.rows(db, "menus", "search"):
        groups = data[row["root"]][row["arm"]]
        if row["order"] == 0:
            groups.append(dict(round=row["generation"], menus=[], children=[]))
        if (
            not groups
            or groups[-1]["round"] != row["generation"]
            or len(groups[-1]["menus"]) != row["order"]
        ):
            raise ValueError("Changed menu order")
        skipped = dict(zip(row["reasons"], row["counts"], strict=True))
        if sorted(skipped) != row["reasons"] or not joined.valid(row["ranking"]):
            raise ValueError("Repeated or unsorted skip reason or invalid ordering digest")
        menu = {k: row[k] for k in ("parent", "available", "novel", "examined", "tried", "ranking")}
        groups[-1]["menus"].append(dict(**menu, skipped=skipped))
    for row, response in zip(
        joined.rows(db, "edits", "geometry"), joined.rows(db, "springs", "search"), strict=True
    ):
        blocks = data[row["root"]][row["arm"]]
        depth = row["generation"]
        if (
            not 1 <= depth <= len(blocks)
            or row["turn"] != len(blocks[depth - 1]["children"])
            or any(row[k] != response[k] for k in (*m.OCCURRENCE, "carbon_sha256"))
            or (response["lower"] is None) != (response["expected"] is None)
            or (response["k_A2"] is None) != (response["margin"] is None)
        ):
            raise ValueError("Missing response or changed assignment")
        prior = (
            None
            if response["lower"] is None
            else dict(lower=response["lower"], margin=response["expected"])
        )
        blocks[depth - 1]["children"].append(
            dict(
                **{k: row[k] for k in m.EXCHANGE},
                estimate=prior,
                k_A2=response["k_A2"],
                margin=response["margin"],
            )
        )
    base.compare(db, "menus", "search", m.menus(data))
    base.compare(db, "edits", "geometry", m.edits(data))
    base.compare(db, "springs", "search", m.springs(data))
    return data


def search(d, h, lab, data):
    initial = stock(d, lab)
    stats = {k: {} for k in e.STARTS}
    names = set()
    candidates = {}
    if set(data) != set(e.STARTS) or any(set(v) != set(e.ARMS) for v in data.values()):
        raise ValueError("Missing population")
    for root, arm in m.BRANCHES:
        summary, bodies = e.history(initial, d["roots"], root, arm, data[root][arm])
        branch = lab.histories[root, arm]
        if set(bodies) != set(branch) | {lab.start[root]}:
            raise ValueError("Different visited sets")
        names.update(branch)
        for item in summary["proposals"]:
            key = item["carbon_sha256"]
            sites = lab.removed(root, arm, key)
            if sites != sorted(bodies[key]) or sites != candidates.setdefault(key, sites):
                raise ValueError("Inconsistent finalist history")
        stats[root][arm] = summary
    counts = {
        arm: {
            k: sum(stats[root][arm][k] for root in e.STARTS)
            for k in ("attempts", "solved", "in_band", "representable")
        }
        for arm in e.ARMS
    }
    difference = {
        k: group["field"]["best"] - group["shuffle"]["best"] for k, group in stats.items()
    }
    doc = d["search"]
    expected = dict(
        version="evolving-search-1",
        protocol=e.PIN,
        roots=h["roots"],
        code=d["roots"]["reader"],
        populations=stats,
        totals=counts,
        advantage=difference,
        unique=len(names),
        finalists=len(candidates),
        trials=sum(k["attempts"] for k in counts.values()),
        traversals=2,
        archive=doc["archive"],
    )
    if e.encode(doc) != e.encode(expected):
        raise ValueError("Different selection or population totals")
    rows, groups = v.finalists(doc, candidates, initial)
    _, indices, controls = q.deck(rows, d["examples"]["evaluation"])
    panel = dict(
        search=h["search"],
        groups=groups,
        cases=rows,
        index=indices,
        control=controls,
        sources=dict(roots=h["roots"], search=h["search"], training=q.FIT, schedules=q.SCHEDULE),
    )
    if e.encode(panel) != e.encode(d["questions"]["panel"]):
        raise ValueError("Reassigned question or historical control")
    return panel


def predictions(d, h, raw, tape):
    pred = d["predictions"]
    prior = d["examples"]
    c.validate_runs(pred["job"], pred["runs"], raw, d["prompts"])
    if p.encode(c.summary(prior, raw)) != p.encode(pred["decisions"]):
        raise ValueError("Changed original probabilities")
    doc = d["questions"]
    panel = doc["panel"]
    rows = panel["cases"]
    records = d["choices"]
    runs = records["runs"]
    if len(runs) != 2 or runs[0]["prefix"]["sha256"] != runs[1]["prefix"]["sha256"]:
        raise ValueError("Missing or different inference pass")
    for rev, run in enumerate(runs):
        t.inspect(run, h["questions"], doc, bool(rev), tape)
    scores = t.restore(rows, prior, t.unpack(tape), panel["index"], panel["control"], c.unpack(raw))
    forecasts = t.decide(rows, scores, prior["training"])
    schedules = v.m.schedules(rows, forecasts, d["schedules"]["history"])
    votes = v.nominations(panel, forecasts)
    shared = dict(
        scores=t.TOTAL,
        checked=len(panel["control"]) * t.TOTAL // q.ROWS,
        cases=len(rows),
        unique=len(set(panel["index"])),
        sources=panel["sources"],
        forecasts=forecasts,
        runs=runs,
        readouts=tape,
    )
    reader = {k: w for k, w in doc["reader"].items() if not k.startswith(("scripts/", "src/"))}
    prior_vote = dict(
        version="miss-transfer-1",
        protocol=v.m.PIN,
        questions=h["questions"],
        reader=reader,
        schedule=v.m.describe(rows, schedules),
        **shared,
    )
    actual = dict(
        version="evolving-choices-1",
        protocol=e.PIN,
        reader=doc["reader"],
        questions=h["questions"],
        inference=e.stamp(prior_vote),
        **shared,
        **votes,
    )
    if e.encode(actual) != e.encode(records):
        raise ValueError("Different readouts, forecasts, orders or nominations")
    return actual


def grade(d, results):
    load = d["forces"]
    tickets, jobs = m.trial.allocations(d["choices"])
    compare = m.trial.base
    parents = {k: compare.reduced(d["four"]["results"][k], e.MASS) for k in e.STARTS}
    outcomes = {
        k: m.trial.outcome(k, load["drawings"][k], job, results[k]) for k, job in jobs.items()
    }
    by_design = {k: [] for k in jobs}
    changes = {}
    for root in e.STARTS:
        changes[root] = {}
        for player, key in sorted(tickets[root].items()):
            by_design[key].append(dict(start=root, method=player))
            changes[root][player] = dict(
                wheel=key, **compare.contrast(parents[root], outcomes[key])
            )
    scores = {}
    for player in e.METHODS:
        wheels = [tickets[k][player] for k in e.STARTS]
        deltas = [changes[k][player]["delta"] for k in e.STARTS]
        measures = {
            label: sum(outcomes[k][metric] for k in wheels)
            for label, metric in (
                ("all_eight", "passed"),
                ("signed", "successes"),
                ("returned", "returned"),
                ("valid", "valid"),
            )
        }
        scores[player] = dict(
            **measures,
            wheels=wheels,
            distinct=len(set(wheels)),
            improved=sum(n > 0 for n in deltas),
            worse=sum(n < 0 for n in deltas),
            delta=sum(deltas),
        )
    diff = [
        outcomes[tickets[k]["league"]]["successes"] - outcomes[tickets[k]["margin"]]["successes"]
        for k in e.STARTS
    ]
    return dict(
        primary=bool(scores["league"]["all_eight"]),
        contrast=sum(diff),
        difference=diff,
        same=sum(g["league"] == g["margin"] for g in tickets.values()),
        scores=scores,
        parents=parents,
        changes=changes,
        distinct=len(jobs),
        directions=len(jobs) * 8,
        causes=dict(Counter(r for item in outcomes.values() for r in item["reasons"])),
        all_eight=sorted(k for k, x in outcomes.items() if x["passed"]),
        observed=outcomes,
        by_design=by_design,
    )


def trials(d, h, lab, rows):
    load = d["forces"]
    panel = d["questions"]["panel"]
    fixture = d["fixture"]
    jobs = load["jobs"]
    fields = d["library"]["features"]
    if set(rows) != set(jobs) or set(load["drawings"]) != set(rows):
        raise ValueError("Incorrect load panel")
    routes = {}
    for root, arm in m.BRANCHES:
        for key in panel["groups"][root][arm]:
            routes.setdefault(key, (root, arm))
    results = {}
    for gear, item in rows.items():
        job = jobs[gear]
        key = job["carbon_sha256"]
        root, arm = routes[key]
        driver, child = lab.build(root, arm, key)
        desc = load["drawings"][gear]
        if (
            item["plan"] != h["choices"]
            or item["name"] != gear
            or item["level"] != "middle"
            or driver.signature() != desc["driver"]
            or child.signature() != desc["follower"]
            or desc["removed"] != lab.removed(root, arm, key)
            or desc["driver_atoms"] != len(driver.numbers)
            or desc["follower_atoms"] != len(child.numbers)
        ):
            raise ValueError("Changed geometry, level or force assignment")
        profile = dict(estimates=e.loads.estimates(fields, job))
        result = e.cut.service.evaluate(
            item, e.cut.TORQUE, profile, fixture["fields"], fixture["limits"]
        )
        results[gear] = dict(**result, mass_mDa=e.MASS, fallback=False)
    states = sum(u["saved"] for u in base.trial_rows(rows))
    if (
        states != load["states"]
        or states != load["repeated"]
        or e.encode(results) != e.encode(load["results"])
        or e.encode(grade(d, results)) != e.encode(load["decision"])
    ):
        raise ValueError("Different signed results or comparison")
    return results


def dimensions(d):
    s = d["search"]
    menus = sum(r["parents"] for k, a in m.BRANCHES for r in s["populations"][k][a]["rounds"])
    return m.sizes(s["trials"], menus, s["finalists"], len(d["forces"]["jobs"]))


def overview(d):
    s, force, votes = d["search"], d["forces"], d["choices"]
    decision = force["decision"]
    return dict(
        visits=s["trials"],
        unique=s["unique"],
        finalists=s["finalists"],
        solved=sum(g["solved"] for g in s["totals"].values()),
        inside=sum(g["in_band"] for g in s["totals"].values()),
        signed=decision["directions"],
        measured=len(force["jobs"]),
        states=force["states"],
        primary=decision["primary"],
        all_eight=len(decision["all_eight"]),
        contrast=decision["contrast"],
        tickets=sum(map(len, votes["tickets"].values())),
        scores=votes["scores"],
        controls=votes["checked"],
    )


def run(db):
    d, h = joined.documents(db, m.PLANS)
    require(d, h)
    if db.counts != dimensions(d):
        raise ValueError("Changed dimensions")
    lab = m.library(db)
    base.compare(db, "paths", "geometry", m.repairs.paths(d["library"]["features"]))
    panel = search(d, h, lab, reconstruct(db))
    base.compare(db, "pool", "search", m.pool(panel))
    base.compare(db, "inputs", "test", m.inputs(panel))
    for role in m.old.ROLES:
        base.compare(db, "questions", role, m.questions(role, panel))
    votes = predictions(d, h, m.old.recover(db), m.recover(db))
    for role, values in m.forecasts(votes):
        base.compare(db, "forecasts", role, values)
    base.compare(db, "tickets", "test", m.tickets(votes))
    record = list(joined.rows(db, "trials", "test"))
    saved = {row["gear"]: json.loads(row["record_json"]) for row in record}
    if list(base.trial_rows(saved)) != record:
        raise ValueError("Different force records")
    results = trials(d, h, lab, saved)
    base.compare(db, "loads", "test", m.old.loads(results))
    return overview(d)
