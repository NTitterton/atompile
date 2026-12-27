"""Repeat the original two-step deployment with different sources of command supervision."""

from __future__ import annotations

import json
from pathlib import Path

from safetensors.torch import load_file

from atompile.fetch import digest
from nanollm.gears.tournament import fingerprint
from nanollm.rival import game, repair, repair_results, results

from . import assess, compare, credit, filtered, preferences

ROOT = credit.ROOT / "evaluation"
SEAL = Path("reports/repair-credit-selection.json")
REPORT = Path("reports/repair-credit.json")
# Preserve the original order, padding and simulator grouping in assess.repairs.
SLOTS = dict(zip(assess.names(), credit.NAMES, strict=True))


def named(items):
    if set(items) != SLOTS.keys():
        raise ValueError("Missing inference slot")
    return {name: items[k] for k, name in SLOTS.items()}


def slot_builds(builds):
    if set(builds) != {"opening", *credit.NAMES}:
        raise ValueError("Missing filtered policy")
    return dict(opening=builds["opening"], **{k: builds[v] for k, v in SLOTS.items()})


def prepare(training, out, *, load):
    filtered.masks()
    reference, _ = assess.preparation(training, load=False)
    pairs = preferences.table(training, reference)
    paths = {k: filtered.chosen(training, out, k) for k in credit.NAMES[:2]}
    paths["preference"] = preferences.chosen(training, out, reference, pairs)
    origin = dict(
        protocol=credit.PIN,
        reference=reference,
        slots=SLOTS,
        weights={k: digest(p) for k, p in paths.items()},
        training={k: digest(p.parent / "fit.json") for k, p in paths.items()},
    )
    factors = {k: load_file(paths[v]) for k, v in SLOTS.items()} if load else None
    return origin, factors


def selection(root, origin):
    table, batches = assess.select(root, origin)
    return dict(
        protocol=credit.PIN,
        source=digest(Path(__file__)),
        models=origin,
        files=table["files"],
        builds=[
            dict(opening=x["opening"], **named({k: x[k] for k in SLOTS})) for x in table["builds"]
        ],
    ), batches


def locked(path, sha):
    if not sha or digest(path) != sha:
        raise ValueError("Use the committed comparison digest")
    book = json.loads(path.read_bytes())
    if (
        book["protocol"] != credit.PIN
        or book["source"] != digest(Path(__file__))
        or book["models"]["protocol"] != credit.PIN
        or book["models"]["slots"] != SLOTS
        or len(book["builds"]) != credit.settings()["evaluation"]["sessions"]
    ):
        raise ValueError("Invalid credit comparison")
    for i, row in enumerate(book["builds"]):
        if row["opening"] != repair.assignment(i)[0].program:
            raise ValueError("Different initial machine")
        for b in slot_builds(row).values():
            if game.Build(*b).program != b:
                raise ValueError("Invalid choice")
    return book


def test(root, sha, book, indices, pool, reserve):
    for i in indices:
        if pool is not None:
            assess.cache.budget(root, reserve, 1_000_000)
        for label in repair.plan()["test"]["panels"]:
            assess.panel(root, sha, i, label, slot_builds(book["builds"][i]), pool)
        print("Both panels", i + 1, flush=True)


def agree(entries):
    bank = {}
    for trial, builds in entries:
        if trial["results"].keys() != builds.keys():
            raise ValueError("Results for different competitors")
        for k, z in trial["results"].items():
            key = game.Build(*builds[k])
            if bank.setdefault(key, z) != z:
                raise ValueError("Repeated deployment measurements disagree")


def combine(roots, stamps, books, label):
    new, original, controls = roots
    sha, old, pin = stamps
    book, reference, rule = books
    files = []
    counts = dict(launches=0, steps=0)
    players = {k: [] for k in (*credit.NAMES, *assess.names(), *repair_results.players())}
    for i, row in enumerate(book["builds"]):
        fresh = slot_builds(row)
        base = reference["builds"][i]
        ctrl = rule["builds"][i]
        if fresh["opening"] != base["opening"] or base["opening"] != ctrl["opening"]:
            raise ValueError("Different starting design")
        a = assess.panel(new, sha, i, label, fresh)
        b = assess.panel(original, old, i, label, base)
        c = repair_results.panel(controls, pin, i, label, ctrl)
        agree([(a, fresh), (b, base), (c, ctrl)])
        extra = named({k: a["results"][k] for k in SLOTS})
        for k, z in (b["results"] | c["results"] | extra).items():
            players[k].append([z])
        files.append([t["file"] for t in (a, b, c)])
        for k in counts:
            counts[k] += a["counts"][k]
    return {k: results.scores(v) for k, v in players.items()}, dict(
        counts=counts, evidence=fingerprint(files)
    )


def measure(roots, stamps, paths, origin):
    root, _, other = roots
    sha, old, pin = stamps
    path, original, control = paths
    book = locked(path, sha)
    reference = assess.locked(original, old)
    rule = repair_results.locked(control, pin)
    repeated, groups = selection(root, origin)
    if (
        book != repeated
        or reference["models"] != origin["reference"]
        or rule != repair_results.candidates(repair_results.read(other))
    ):
        raise ValueError("Training or selection has changed")
    take = compare.resample()
    cfg = credit.settings()["evaluation"]
    pairs = [cfg["primary"].removesuffix(" on transfer"), *cfg["secondary"]]
    tests = {}
    summaries = {}
    for label in repair.plan()["test"]["panels"]:
        players, metadata = combine(roots, stamps, (book, reference, rule), label)
        tests[label] = {k: players[v] for k, v in SLOTS.items()}
        contrasts = {}
        for key in pairs:
            a, b = key.split(" minus ")
            contrasts[a + "-" + b] = compare.compare(players[a], players[b], take)
        summaries[label] = dict(
            **metadata,
            summaries={k: results.summarize(z) for k, z in players.items()},
            contrasts=contrasts,
        )
    detail = compare.detail(groups, tests, take)
    for tag in ("decisions", "sensitivity"):
        detail[tag] = named(detail[tag])
    return dict(
        protocol=credit.PIN,
        models=origin,
        selection=sha,
        reference=old,
        control=pin,
        **detail,
        analysis=summaries,
        primary=summaries["transfer"]["contrasts"]["gain-random"]["grade"],
    )
