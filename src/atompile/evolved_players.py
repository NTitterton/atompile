"""Select finalists after both searches. No measured response of a descendant is an input."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path

from . import evolving_paths as e
from . import miss_transfer as t
from .fetch import digest

p, q, c, m = t.p, t.q, t.c, t.m
MODELS = ("base", "supervised", "fixed", "league")


def source():
    paths = (
        Path("src/atompile/evolving_paths.py"),
        Path("src/atompile/evolved_players.py"),
        Path("src/nanollm/workshop/evolved_players.py"),
        Path("scripts/workshop/evolved_players.py"),
    )
    if any(f.is_symlink() or not f.is_file() for f in paths):
        raise ValueError("Missing finalist reader")
    return {**t.source(), **{str(f): digest(f) for f in paths}}


def finalists(doc, carbon, stock):
    # The same carbon set may be reached by different exchanges, in different rounds.
    profiles = {}
    groups = {}
    for root in e.STARTS:
        groups[root] = {}
        for arm in e.ARMS:
            pool = doc["populations"][root][arm]["proposals"]
            keys = [x["carbon_sha256"] for x in pool]
            if len(set(keys)) != e.KEEP or sorted(pool, key=e.ranking) != pool:
                raise ValueError("Expected the seven highest eligible margins")
            groups[root][arm] = keys
            for row in pool:
                key = row["carbon_sha256"]
                v = {
                    k: row[k]
                    for k in ("carbon_sha256", "margin", "k_A2", "caps", "center_change_A", "novel")
                }
                if (
                    key not in carbon
                    or not v["novel"]
                    or v["novel"] != stock.witness(carbon[key])
                    or e.cut.edge.stamp(carbon[key]) != key
                    or v["margin"] != e.margin(stock.features, v["k_A2"])
                    or profiles.setdefault(key, v) != v
                ):
                    raise ValueError("Conflicting candidate from another branch")
    if set(profiles) != set(carbon) or len(carbon) != doc["finalists"]:
        raise ValueError("Changed finalists")
    rows = []
    for j, k in enumerate(sorted(profiles)):
        profile = profiles[k]
        angles = e.estimates(stock.features, profile["k_A2"])
        inputs = p.features(e.MASS, e.cut.TORQUE, angles)
        rows.append(dict(**profile, name=f"grown-{j:03d}", inputs=inputs))
    return rows, groups


def inputs(search):
    doc, carbon = e.locked(search)
    stock = e.stock()
    rows, groups = finalists(doc, carbon, stock)
    prior, orders = m.locked(q.SCHEDULE)
    if set(carbon).intersection(orders["carbon_sha256"]) or p.LABELS != e.TAGS:
        raise ValueError("Expected disjoint cases and the original signed fixture")
    batch, indices, controls = q.deck(rows, prior["evaluation"])
    return dict(
        search=search,
        groups=groups,
        cases=rows,
        index=indices,
        control=controls,
        sources=dict(roots=doc["roots"], search=search, training=q.FIT, schedules=q.SCHEDULE),
    ), batch


def board(pin):
    doc = m.checked(e.QUESTIONS, pin, 140_000)
    panel, _ = inputs(doc["panel"]["search"])
    tokens = m.checked(p.TOKENS, q.TOKENS)["groups"]["train"]["0"]
    job = doc["training"]
    if (
        doc["version"] != "evolving-questions-1"
        or doc["protocol"] != e.PIN
        or doc["reader"] != source()
        or p.encode(doc["panel"]) != p.encode(panel)
        or doc["labels"] != list(p.LABELS)
        or doc["shifts"] != list(p.SHIFTS)
        or doc["tokenizer"] != tokens["tokenizer"]
        or doc["revision"] != tokens["revision"]
        or doc["microbatch"] != tokens["microbatch"]
        or doc["final_batch"] != p.GROUP
        or job["protocol"] != p.PIN
        or job["plan"] != m.settings()["sources"][str(p.PLAN)]
        or job["training"] != q.FIT
        or digest(p.FIT) != q.FIT
        or any(job["code"][k] != v for k, v in c.source().items())
    ):
        raise ValueError("Changed finalist questions")
    item = doc["tokens"]
    if (
        item["vocabulary"] != tokens["tokens"]["vocabulary"]
        or item["used"] != 255
        or item["width"] != 384
        or item["queries"] != 8
        or item["tokens"] != q.N * 255
        or item["rows"] != q.N
        or item["bytes"] != q.N * 384 * 2880 * 2
        or not all(t.fingerprint(item[k]) for k in ("inputs", "positions", "prompts"))
    ):
        raise ValueError("Different signed contexts")
    return doc


def units(values):
    # The published probabilities carry eleven decimal places.
    if len(values) != 8 or any(type(x) not in (float, int) or not 0 <= x <= 1 for x in values):
        raise ValueError("Invalid signed probability")
    v = [Decimal(str(x)) * 100_000_000_000 for x in values]
    if any(int(x) != x for x in v):
        raise ValueError("Expected eleven decimal places")
    return min(map(int, v)), sum(map(int, v))


def nominations(panel, forecasts):
    rows = panel["cases"]
    if (
        [r["name"] for r in rows] != forecasts["names"]
        or list(e.TAGS) != forecasts["signs"]
        or set(forecasts["probabilities"]) != set(m.FORECASTS)
        or set(panel["groups"]) != set(e.STARTS)
    ):
        raise ValueError("Misaligned signed forecasts")
    catalog = {r["carbon_sha256"]: r for r in rows}
    if len(catalog) != len(rows) or len(set(forecasts["names"])) != len(rows):
        raise ValueError("Repeated finalist")
    keys = [r["carbon_sha256"] for r in rows]
    by_key = {
        k: dict(zip(keys, map(units, scores), strict=True))
        for k, scores in forecasts["probabilities"].items()
    }
    picks, rankings = {}, {}
    all_seen = set()
    for root in e.STARTS:
        groups = panel["groups"][root]
        if set(groups) != set(e.ARMS):
            raise ValueError("Need both searches")
        pool = set()
        chosen = {}
        for arm, entries in groups.items():
            if (
                len(set(entries)) != e.KEEP
                or len(entries) != e.KEEP
                or not set(entries) <= set(catalog)
                or entries != sorted(entries, key=lambda k: e.ranking(catalog[k]))
            ):
                raise ValueError("Different elite pool")
            chosen[arm] = entries[0]
            pool.update(entries)
        all_seen.update(pool)
        ordered = {"margin": sorted(pool, key=lambda k: e.ranking(catalog[k]))}
        for method in by_key:

            def priority(k, weights=by_key[method]):
                low, total = weights[k]
                return -low, -total, *e.ranking(catalog[k])

            ordered[method] = sorted(pool, key=priority)
        for method in ("margin", *MODELS):
            chosen[method] = ordered[method][0]
        if set(chosen) != set(e.METHODS) or chosen["margin"] not in {chosen[k] for k in e.ARMS}:
            raise ValueError("Different policy set")
        picks[root] = {method: catalog[k]["name"] for method, k in chosen.items()}
        rankings[root] = {
            method: [catalog[k]["name"] for k in order] for method, order in ordered.items()
        }
    if all_seen != set(catalog):
        raise ValueError("Unattached finalist")
    load = {k for ticket in picks.values() for k in ticket.values()}
    jobs = {row["name"]: row for row in rows if row["name"] in load}
    if set(jobs) != load or not 1 <= len(jobs) <= 24:
        raise ValueError("Wrong number of force drawings")
    return dict(tickets=picks, orders=rankings, jobs=jobs)


def receipt(pin, doc, tape, runs):
    # Use the complete First Miss replay so the weights, old control logits, seed
    # averaging, view rotations and eleven-place rounding stay identical.
    result = t.receipt(pin, doc, tape, runs)
    ballot = nominations(doc["panel"], result["forecasts"])
    fields = ("scores", "checked", "cases", "unique", "sources", "forecasts", "runs", "readouts")
    return dict(
        version="evolving-choices-1",
        protocol=e.PIN,
        reader=source(),
        questions=pin,
        inference=e.stamp(result),
        **{k: result[k] for k in fields},
        **ballot,
    )


def locked(plan, picks):
    doc = board(plan)
    vote = m.checked(e.CHOICES, picks, t.LIMIT)
    if e.encode(receipt(plan, doc, vote["readouts"], vote["runs"])) != e.CHOICES.read_bytes():
        raise ValueError("Changed proposals or player scores")
    return doc["panel"], vote
