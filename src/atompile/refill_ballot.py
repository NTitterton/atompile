"""Choose a repair at each of four masses with published Eight Signs weights."""

from __future__ import annotations

from pathlib import Path

from . import evolved_players as reference
from . import miss_transfer as t
from . import sign_controls as controls
from . import two_atoms as e
from .fetch import digest

p, q, c, m = t.p, t.q, t.c, t.m
MODELS = ("base", "supervised", "fixed", "league")


def source():
    paths = (
        Path("src/atompile/two_atoms.py"),
        Path("src/atompile/refill_ballot.py"),
        Path("src/nanollm/workshop/refill_ballot.py"),
        Path("scripts/workshop/refill_ballot.py"),
    )
    if any(f.is_symlink() or not f.is_file() for f in paths):
        raise ValueError("Missing finalist reader")
    return {**reference.source(), **controls.source(), **{str(f): digest(f) for f in paths}}


CONTROL = Path("reports/refill-ballot-controls.json")
STUDY = "refill"
METHODS = ("spring", *MODELS)


def profile(doc, name):
    job = doc["jobs"][name]
    return dict(
        name=name,
        **{
            k: job[k]
            for k in (
                "carbon_sha256",
                "margin",
                "mass_mDa",
                "group",
                "net",
                "seen_spring",
                "visit",
                "k_A2",
            )
        },
    )


def competitors(doc):
    groups = {}
    selected = {}
    for label in e.GROUPS:
        g = doc["panels"][label]
        groups[label] = g["finalists"]
        if len(g["finalists"]) != e.KEEP:
            raise ValueError("Incomplete finalist group")
        for name in g["finalists"]:
            item = profile(doc, name)
            if item["group"] != label or name in selected:
                raise ValueError("Repeated drawing or changed mass")
            angles = doc["jobs"][name]["angles_mdeg"]
            values = p.features(item["mass_mDa"], e.e.cut.TORQUE, angles)
            selected[name] = dict(**item, inputs=values)
    all_repairs = doc["panels"]["restore"]["complete"]
    if (
        len(set(all_repairs)) != 31
        or not set(groups["restore"]) <= set(all_repairs)
        or set(doc["jobs"]) != set(selected) | set(all_repairs)
    ):
        raise ValueError("Unexpected restoration or nomination")
    return sorted(selected.values(), key=lambda x: x["carbon_sha256"]), groups


def inputs(search):
    doc = e.locked(search)
    rows, groups = competitors(doc)
    prior, orders = m.locked(q.SCHEDULE)
    if any(row["carbon_sha256"] in orders["carbon_sha256"] for row in rows) or p.LABELS != e.e.TAGS:
        raise ValueError("Expect new drawings and registered signs")
    batch, indices, controls = q.deck(rows, prior["evaluation"])
    return dict(
        search=search,
        groups=groups,
        cases=rows,
        index=indices,
        control=controls,
        sources=dict(menus=doc["menus"], search=search, training=q.FIT, schedules=q.SCHEDULE),
    ), batch


def board(pin):
    doc = m.checked(e.QUESTIONS, pin, 140_000)
    panel, _ = inputs(doc["panel"]["search"])
    tokens = m.checked(p.TOKENS, q.TOKENS)["groups"]["train"]["0"]
    job = doc["training"]
    if (
        doc["version"] != "refill-ballot-prompts-1"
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


def nominations(panel, forecasts):
    rows = panel["cases"]
    groups = panel["groups"]
    names = [v["name"] for v in rows]
    if (
        len(rows) != len(e.GROUPS) * e.KEEP
        or len(set(names)) != len(names)
        or len({v["carbon_sha256"] for v in rows}) != len(rows)
        or set(groups) != set(e.GROUPS)
        or forecasts["names"] != names
        or forecasts["signs"] != list(p.LABELS)
        or set(forecasts["probabilities"]) != set(m.FORECASTS)
        or sorted(names) != sorted(x for seq in groups.values() for x in seq)
    ):
        raise ValueError("Mismatched wheel groups, players or signs")
    catalog = {r["name"]: r for r in rows}
    scores = {
        k: dict(zip(names, map(reference.units, v), strict=True))
        for k, v in forecasts["probabilities"].items()
    }

    def spring(name):
        return e.e.ranking(catalog[name])

    tickets, orders, jobs = {}, {}, {}
    for group in e.GROUPS:
        cases = groups[group]
        if (
            len(cases) != e.KEEP
            or cases != sorted(cases, key=spring)
            or any(
                r["group"] != group
                or r["net"] != e.NET[group]
                or r["mass_mDa"] != e.formula(group)[-1]
                or r["name"] != "refill-" + r["carbon_sha256"][:12]
                or type(r["visit"]) is not int
                or not 0 <= r["visit"] < e.TOTALS[group][1]
                for r in (catalog[k] for k in cases)
            )
        ):
            raise ValueError("Changed repair group, rank or composition")
        ranks = {"spring": cases}
        for mode in MODELS:

            def order(key, weights=scores[mode]):
                low, total = weights[key]
                return -low, -total, *spring(key)

            ranks[mode] = sorted(cases, key=order)
        tickets[group] = {k: v[0] for k, v in ranks.items()}
        orders[group] = ranks
        for k in tickets[group].values():
            entry = {f: v for f, v in catalog[k].items() if f != "inputs"}
            if jobs.setdefault(k, entry) != entry:
                raise ValueError("Conflicting measurements")
    if not 4 <= len(jobs) <= 20:
        raise ValueError("Wrong number of signed tests")
    return dict(tickets=tickets, orders=orders, jobs=jobs)


def receipt(pin, doc, tape, runs):
    # Use the complete First Miss replay so the weights, old control logits, seed
    # averaging, view rotations and eleven-place rounding stay identical.
    result = t.receipt(pin, doc, tape, runs)
    ballot = nominations(doc["panel"], result["forecasts"])
    fields = ("scores", "checked", "cases", "unique", "sources", "forecasts", "runs", "readouts")
    return dict(
        version="refill-ballot-1",
        protocol=e.PIN,
        reader=source(),
        questions=pin,
        inference=e.stamp(result),
        **{k: result[k] for k in fields},
        **ballot,
    )


def validate(plan, doc, vote, review):
    tape, runs = vote["readouts"], vote["runs"]
    expected = receipt(plan, doc, tape, runs)
    comparison = controls.bind(STUDY, plan, doc, review["mixed"], tape, runs, controls.history(doc))
    if e.encode(comparison) != e.encode(review) or e.encode(
        dict(expected, controls=t.stamp(comparison))
    ) != e.encode(vote):
        raise ValueError("Unconfirmed ballot or historical controls")
    return comparison["comparison"]


def locked(plan, picks):
    doc = board(plan)
    vote = m.checked(e.CHOICES, picks, t.LIMIT)
    review = m.checked(CONTROL, vote["controls"], t.LIMIT)
    validate(plan, doc, vote, review)
    return doc["panel"], vote
