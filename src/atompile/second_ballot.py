"""Select second-split wheels at a fixed mass with published Eight Signs weights."""

from __future__ import annotations

from pathlib import Path

from . import evolved_players as reference
from . import miss_transfer as t
from . import second_split as e
from . import sign_controls as controls
from .fetch import digest

p, q, c, m = t.p, t.q, t.c, t.m
MODELS = ("base", "supervised", "fixed", "league")


def source():
    paths = (
        Path("src/atompile/second_split.py"),
        Path("src/atompile/second_ballot.py"),
        Path("src/nanollm/workshop/second_ballot.py"),
        Path("scripts/workshop/second_ballot.py"),
    )
    if any(f.is_symlink() or not f.is_file() for f in paths):
        raise ValueError("Missing finalist reader")
    return {**reference.source(), **controls.source(), **{str(f): digest(f) for f in paths}}


CONTROL = Path("reports/second-ballot-controls.json")
STUDY = "second"
METHODS = ("spring", "initial", *MODELS)


def profile(doc, name):
    job = doc["jobs"][name]
    return dict(
        name=name,
        **{
            k: job[k]
            for k in ("carbon_sha256", "margin", "mass_mDa", "loss", "ancestor", "visit", "k_A2")
        },
    )


def competitors(doc):
    groups = {}
    initial = {}
    selected = {}
    for root, n in e.groups():
        label = e.key(root, n)
        g = doc["panels"][label]
        first = profile(doc, g["initial"])
        if first["visit"][0] != 0 or first["loss"] != n:
            raise ValueError("Changed initial design")
        initial[label] = first
        groups[label] = g["finalists"]
        for name in g["finalists"]:
            item = profile(doc, name)
            if item["loss"] != n or name in selected:
                raise ValueError("Repeated design or changed mass")
            angles = doc["jobs"][name]["angles_mdeg"]
            values = p.features(item["mass_mDa"], e.e.cut.TORQUE, angles)
            selected[name] = dict(**item, inputs=values)
    if set(doc["jobs"]) != set(selected) | {f["name"] for f in initial.values()}:
        raise ValueError("Unexpected nominations")
    return sorted(selected.values(), key=lambda x: x["carbon_sha256"]), groups, initial


def inputs(search):
    doc = e.locked(search)
    rows, groups, initial = competitors(doc)
    prior, orders = m.locked(q.SCHEDULE)
    if any(row["carbon_sha256"] in orders["carbon_sha256"] for row in rows) or p.LABELS != e.e.TAGS:
        raise ValueError("Expect new drawings and registered signs")
    batch, indices, controls = q.deck(rows, prior["evaluation"])
    return dict(
        search=search,
        groups=groups,
        initial=initial,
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
        doc["version"] != "second-ballot-prompts-1"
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
    initial = panel["initial"]
    names = [v["name"] for v in rows]
    if (
        not 1 <= len(rows) <= len(e.LOSSES) * e.KEEP
        or len(set(names)) != len(names)
        or len({v["carbon_sha256"] for v in rows}) != len(rows)
        or set(groups) != {e.key(*t) for t in e.groups()}
        or set(initial) != set(groups)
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
        return e.ranking(catalog[name])

    tickets, orders, jobs = {}, {}, {}
    for parent, n in e.groups():
        group = e.key(parent, n)
        cases = groups[group]
        baseline = initial[group]
        name = baseline["name"]
        if (
            not 1 <= len(cases) <= e.KEEP
            or cases != sorted(cases, key=spring)
            or any(
                r["loss"] != n
                or r["mass_mDa"] != e.formula(n)[-1]
                or r["name"] != "second-" + r["carbon_sha256"][:12]
                for r in [baseline, *(catalog[k] for k in cases)]
            )
            or baseline["visit"][0] != 0
            or name in catalog
            and any(baseline[k] != catalog[name][k] for k in baseline)
        ):
            raise ValueError("Different eligibility or initial drawing")
        ranks = {"spring": cases}
        for mode in MODELS:

            def order(key, weights=scores[mode]):
                low, total = weights[key]
                return -low, -total, *spring(key)

            ranks[mode] = sorted(cases, key=order)
        tickets[group] = {k: v[0] for k, v in ranks.items()} | {"initial": name}
        orders[group] = ranks
        for k in tickets[group].values():
            entry = (
                baseline if k == name else {f: v for f, v in catalog[k].items() if f != "inputs"}
            )
            if jobs.setdefault(k, entry) != entry:
                raise ValueError("Conflicting measurements")
    if not 3 <= len(jobs) <= 18:
        raise ValueError("Wrong number of signed tests")
    return dict(tickets=tickets, orders=orders, jobs=jobs)


def receipt(pin, doc, tape, runs):
    # Use the complete First Miss replay so the weights, old control logits, seed
    # averaging, view rotations and eleven-place rounding stay identical.
    result = t.receipt(pin, doc, tape, runs)
    ballot = nominations(doc["panel"], result["forecasts"])
    fields = ("scores", "checked", "cases", "unique", "sources", "forecasts", "runs", "readouts")
    return dict(
        version="second-ballot-1",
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
