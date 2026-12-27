"""A second, disjoint 120B comparison. Absolute indices refer to the original controls."""

from __future__ import annotations

import json
from pathlib import Path

from safetensors.torch import load_file

from atompile.fetch import digest
from nanollm.gears.tournament import fingerprint
from nanollm.rival import game, league, repair, repair_results, results

from . import assess, cache, compare, credit_test, episodes

ROOT = episodes.ROOT / "evaluation"
SEAL = Path("reports/repair-reset-selection.json")
REPORT = Path("reports/repair-reset.json")
CONTROL = Path("reports/repairs-selection.json")
SLOTS = {"base": "reset", "sft": "sft", "league": "league"}


def sessions():
    spec = episodes.settings()["evaluation"]
    interval = range(spec["first"], spec["stop"])
    if (
        spec["slots"] != SLOTS
        or tuple(SLOTS) != assess.names()
        or interval.start != assess.cfg()["sessions"]
        or interval.stop != repair.size()
        or len(interval) != interval.start
        or interval.start % len(game.openings())
    ):
        raise ValueError("Use only the second half of the original sessions")
    return interval


def batches():
    first = sessions().start
    for group in assess.batches():
        yield [first + i for i in group]


def named(data):
    if set(data) != set(SLOTS):
        raise ValueError("Wrong inference slots")
    return {name: data[k] for k, name in SLOTS.items()}


def slots(row):
    if set(row) != {"opening", *SLOTS.values()}:
        raise ValueError("Expected the three trained policies and their opening")
    return dict(opening=row["opening"], **{slot: row[name] for slot, name in SLOTS.items()})


def prepare(training, run, *, load):
    reference, factors = assess.preparation(training, load=load)
    with league.lock(training / "supervised", verify=True), league.lock(run, verify=True):
        report = episodes.run(training, run)
    last = run / f"round-{len(report['rounds']) - 1:03}" / "adapter.safetensors"
    if (
        digest(last) != report["adapter"]
        or reference["updates"] != episodes.settings()["inputs"]["repair-league"]
    ):
        raise ValueError("Comparison requires both complete trajectories")
    origin = dict(
        protocol=episodes.PIN,
        reference=reference,
        slots=SLOTS,
        reset=report["adapter"],
        updates=digest(run / "league.json"),
    )
    if load:
        factors["base"] = load_file(last)
    return origin, factors


def selection(root, origin):
    groups = [assess.repairs(root, indices, origin) for indices in batches()]
    builds = []
    for i, record in zip(sessions(), (v for g in groups for v in g["records"]), strict=True):
        opening, seen, _ = repair.assignment(i)
        if (
            record["opening"] != opening.program
            or record["index"] != i
            or record["stress"] != seen.vector
            or tuple(record["arms"]) != tuple(SLOTS)
        ):
            raise ValueError("Unmatched repair inputs")
        choices = named({k: v["build"] for k, v in record["arms"].items()})
        builds.append(dict(opening=opening.program, **choices))
    return dict(
        protocol=episodes.PIN,
        models=origin,
        source=digest(Path(__file__)),
        files=fingerprint([g["files"] for g in groups]),
        indices=list(sessions()),
        builds=builds,
    ), groups


def locked(path, sha):
    if not sha or digest(path) != sha:
        raise ValueError("Provide the committed reset selection hash")
    book = json.loads(path.read_bytes())
    ref = book["models"]
    if (
        book["protocol"] != episodes.PIN
        or book["source"] != digest(Path(__file__))
        or ref["slots"] != SLOTS
        or ref["protocol"] != episodes.PIN
        or ref["reference"]["updates"] != episodes.settings()["inputs"]["repair-league"]
        or book["indices"] != list(sessions())
    ):
        raise ValueError("Mismatched policy or deployment indices")
    for i, row in zip(sessions(), book["builds"], strict=True):
        if row["opening"] != repair.assignment(i)[0].program:
            raise ValueError("Wrong opening")
        for build in slots(row).values():
            if game.Build(*build).program != build:
                raise ValueError("Invalid committed design")
    return book


def run_panel(root, path, sha, pool=None, reserve=10):
    book = locked(path, sha)
    for i, row in zip(sessions(), book["builds"], strict=True):
        if pool is not None:
            cache.budget(root, reserve, 1_000_000)
        for label in repair.plan()["test"]["panels"]:
            assess.panel(root, sha, i, label, slots(row), pool)
        print("Checked installation", i, flush=True)


def combine(root, other, book, sha, controls, pin, label):
    players = {k: [] for k in (*SLOTS.values(), *repair_results.players())}
    files = []
    counts = dict(launches=0, steps=0)
    hosts = {}
    for i, row in zip(sessions(), book["builds"], strict=True):
        ordered, fixed = slots(row), controls["builds"][i]
        a = assess.panel(root, sha, i, label, ordered)
        b = repair_results.panel(other, pin, i, label, fixed)
        if a["origin"] != b["origin"] or ordered["opening"] != fixed["opening"]:
            raise ValueError("Expected matched installations on one simulator")
        credit_test.agree([(a, ordered), (b, fixed)])
        hosts[fingerprint(a["origin"])] = a["origin"]
        extra = named({k: a["results"][k] for k in SLOTS})
        for name, values in (extra | b["results"]).items():
            players[name].append([values])
        files.append([a["file"], b["file"]])
        for k in counts:
            counts[k] += a["counts"][k]
    if len(hosts) != 1:
        raise ValueError("Mixed measurement hosts")
    return {k: results.scores(v) for k, v in players.items()}, dict(
        counts=counts, evidence=fingerprint(files), origins=hosts
    )


def measure(root, origin, path, sha, other, control, pin):
    if pin != episodes.settings()["inputs"]["repairs-selection"]:
        raise ValueError("Use the original 192 control deployments")
    book = locked(path, sha)
    repeated, groups = selection(root, origin)
    controls = repair_results.locked(control, pin)
    if book != repeated or controls != repair_results.candidates(repair_results.read(other)):
        raise ValueError("Different models, controls or deployments")
    take = compare.resample()
    info = {}
    panels = {}
    for label in repair.plan()["test"]["panels"]:
        players, meta = combine(root, other, book, sha, controls, pin, label)
        panels[label] = {slot: players[k] for slot, k in SLOTS.items()}
        info[label] = dict(
            **meta,
            summaries={k: results.summarize(z) for k, z in players.items()},
            contrasts={
                f"{k}-{j}": compare.compare(players[k], v, take)
                for k in SLOTS.values()
                for j, v in players.items()
                if k != j
            },
        )
    summary = compare.detail(groups, panels, take)
    for tag in ("decisions", "sensitivity"):
        summary[tag] = named(summary[tag])
    return dict(
        protocol=episodes.PIN,
        models=origin,
        selection=sha,
        controls=pin,
        indices=list(sessions()),
        analysis=info,
        **summary,
        primary=info["transfer"]["contrasts"]["reset-league"]["grade"],
    )
