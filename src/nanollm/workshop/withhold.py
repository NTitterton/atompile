"""Paired inferences with blank measurement tables, using both fixed 120B policies."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from atompile.fetch import digest
from nanollm.gears.tournament import fingerprint
from nanollm.rival import game, league, program, repair, results

from . import assess, compare, study

CONFIG = game.ROOT / "configs/repair-readings.json"
PIN = "997fe70095a7d753f9f712e8ba073962a78981a0f152a6f92ecc8cd9bd5a2457"
SEAL = Path("reports/repair-blind-selection.json")
REPORT = Path("reports/repair-readings.json")
ROOT = study.ROOT / "without-readings"
NAMES = ("sft", "league")
STEPS = repair.N_STEPS


@lru_cache(maxsize=1)
def settings():
    spec = json.loads(CONFIG.read_bytes())
    if (
        digest(CONFIG) != PIN
        or spec["experiment"] != study.PIN
        or spec["sessions"] != assess.cfg()["sessions"]
        or tuple(spec["policies"]) != NAMES
        or STEPS != 2
        or spec["batch"] * len(NAMES) != assess.BATCH * len(assess.names())
    ):
        raise ValueError("Changed prompt comparison")
    return spec


def groups():
    count = settings()["sessions"]
    batch = settings()["batch"]
    if count % batch or batch % len(game.openings()):
        raise ValueError("Unbalanced inference batch")
    return [list(range(s, s + batch)) for s in range(0, count, batch)]


def setup(origin):
    return dict(
        protocol=PIN,
        models=origin,
        base=study.PIN,
        modules={
            p.name: digest(p)
            for p in [
                Path(__file__),
                *(
                    Path(m.__file__)
                    for m in (assess, compare, assess.generate, assess.head, program, repair, game)
                ),
            ]
        },
    )


def answers(root, indices, origin, respond=None):
    """Both decisions must be recoverable without a measurement file or grade."""
    p = root / "proposals" / f"batch-{indices[0]:03}"
    context = p / "session.json.gz"
    params = dict(indices=indices, run=setup(origin))
    if respond:
        league.store(context, params)
    if league.restore(context) != params:
        raise ValueError("Different blind experiment")
    entries = [(i, k) for i in indices for k in NAMES]
    policies = [k for _, k in entries]
    parents = [repair.assignment(i)[0] for i, _ in entries]
    stress = [repair.assignment(i)[1] for i, _ in entries]
    moves = [{k: [] for k in NAMES} for _ in indices]
    files = [digest(context)]
    for step in range(STEPS):
        prompts = [program.describe(b, s, None) for b, s in zip(parents, stress, strict=True)]
        path = p / f"codes-{step}.json.gz"
        if not path.is_file():
            if not respond:
                raise ValueError("Missing no-readings inference")
            league.store(path, respond(prompts, policies))
        record = league.restore(path)
        decoded = assess.verify_greedy(record, prompts, policies)
        files.append(digest(path))
        for j, ((i, k), edit) in enumerate(zip(entries, decoded, strict=True)):
            parents[j] = edit.apply(parents[j])
            moves[indices.index(i)][k].append(
                dict(code=str(edit), build=parents[j].program, tokens=record["tokens"][j])
            )
    return moves, files


def simulate(folder, labels, builds, stress, stage, tag, pool):
    doc = folder / "host.json.gz"
    if not doc.is_file():
        if pool is None:
            raise ValueError("Missing measurements")
        league.store(doc, repair.identity())
    stamp = league.restore(doc)
    repair.consistent(stamp, live=pool is not None)
    path = folder / "results.json.gz"
    token = fingerprint(dict(inputs=tag, host=digest(doc), order=labels))
    observed, costs = assess.group(
        path, token, builds, [stress] * len(builds), repair.plan()[stage], pool
    )
    mapping = dict(zip(labels, observed, strict=True))
    if len(mapping) != len(builds):
        raise ValueError("Repeated method label")
    return mapping, dict(host=stamp, counts=costs, measurement=digest(path))


def qualify(root, i, moves, bindings, pool):
    parent, stress, _ = repair.assignment(i)
    options = {"opening": parent}
    for label in NAMES:
        if len(moves[label]) != STEPS:
            raise ValueError("Expected two attempts")
        for j, a in enumerate(moves[label]):
            options[f"{label}-{j}"] = game.Build(*a["build"])
    folder = root / "selection" / f"session-{i:03}"
    tag = dict(seal=PIN, index=i, files=bindings, proposals=moves)
    rows, measurement = simulate(
        folder, list(options), list(options.values()), stress, "select", tag, pool
    )
    deployments = {"opening": parent.program}
    choices = {}
    for label in NAMES:
        keys = ["opening", *(f"{label}-{j}" for j in range(STEPS))]
        accepted = repair.choice([(options[k], rows[k]) for k in keys])
        deployments[label] = accepted["build"]
        choices[label] = accepted
    return dict(
        index=i,
        attempts=moves,
        diagnosis=program.diagnosis(rows["opening"]),
        local=choices,
        deployments=deployments,
        measurement=measurement,
    )


def select(root, origin, pool=None):
    rows = []
    generations = []
    for idx in groups():
        decisions, files = answers(root, idx, origin)
        generations.extend(files)
        for i, moves in zip(idx, decisions, strict=True):
            rows.append(qualify(root, i, moves, files, pool))
        if pool is not None:
            print("Checked deployment through", idx[-1] + 1, flush=True)
    return dict(
        run=setup(origin),
        proposals=fingerprint(generations),
        rows=fingerprint(rows),
        builds=[q["deployments"] for q in rows],
    ), rows


def locked(path, sha):
    if not sha or not path.is_file() or digest(path) != sha:
        raise ValueError("Use the published blind selection hash")
    table = json.loads(path.read_bytes())
    if (
        table["run"] != setup(table["run"]["models"])
        or len(table["builds"]) != settings()["sessions"]
        or table["run"]["models"]["base"] != study.settings()["revision"]
    ):
        raise ValueError("Different blind selection")
    for i, row in enumerate(table["builds"]):
        if (
            set(row) != {"opening", *NAMES}
            or row["opening"] != repair.assignment(i)[0].program
            or any(game.Build(*z).program != z for z in row.values())
        ):
            raise ValueError("Changed assignment")
    return table


def test_session(root, i, label, book, sha, pool):
    if label not in repair.plan()["test"]["panels"]:
        raise ValueError("Different held-out installation")
    design = book["builds"][i]
    anchors = ("opening", *NAMES)
    builds = [game.Build(*design[k]) for k in anchors]
    _, seen, other = repair.assignment(i)
    stress = seen if label == "same" else other
    return simulate(
        root / label / f"session-{i:03}",
        anchors,
        builds,
        stress,
        "test",
        dict(sha=sha, index=i, label=label),
        pool,
    )


def endpoints(root, book, sha, reference, full, pin, label):
    groups = {tag: [] for tag in ("opening", *NAMES, *["blind_" + k for k in NAMES])}
    receipts = []
    for i, first in enumerate(full["builds"]):
        old = assess.panel(reference, pin, i, label, first)
        reduced, receipt = test_session(root, i, label, book, sha, None)
        if old["origin"] != receipt["host"]:
            raise ValueError("Unmatched simulator builds")
        bank = {}
        for row, obs in ((old["results"], first), (reduced, book["builds"][i])):
            for name, launches in row.items():
                design = game.Build(*obs[name])
                if bank.setdefault(design, launches) != launches:
                    raise ValueError("Different measurements for same assembly")
        for tag in ("opening", *NAMES):
            groups[tag].append([old["results"][tag]])
        for tag in NAMES:
            groups["blind_" + tag].append([reduced[tag]])
        receipts.append((old["file"], receipt["measurement"]))
    return {k: results.scores(lines) for k, lines in groups.items()}, fingerprint(receipts)


def analysis(groups, take):
    contrasts = {k: compare.compare(groups[k], groups["blind_" + k], take) for k in NAMES}
    gap = {
        k: groups[k]["aggregate"]["score"] - groups["blind_" + k]["aggregate"]["score"]
        for k in NAMES
    }
    return dict(
        summaries={k: results.summarize(v) for k, v in groups.items()},
        observations_minus_blind=contrasts,
        league_minus_supervised_gap=compare.paired(gap["league"], gap["sft"], take),
    )


def decisions(blind, actual):
    """Paired diagnosis at the first parent. The second parent can differ."""

    def tally(label):
        first = []
        for off, on in zip(blind, actual, strict=True):
            a = off["attempts"][label][0]
            b = on["arms"][label]["turns"][0]
            if (
                off["index"] != on["index"]
                or off["diagnosis"] != b["diagnosis"]
                or off["deployments"]["opening"] != on["opening"]
                or off["local"][label]["scores"][0] != on["arms"][label]["scores"][0]
            ):
                raise ValueError("Different original readings")
            f = off["diagnosis"]
            first.append(
                dict(
                    first_answer=a["code"] == b["code"],
                    first_physical_fields=a["code"][3:] == b["code"][3:],
                    first_build=a["build"] == b["build"],
                    blind_correct=program.Edit.parse(a["code"]).fault == f,
                    readings_correct=program.Edit.parse(b["code"]).fault == f,
                    same_deployment=off["deployments"][label] == on["arms"][label]["build"],
                    blind_tokens=sum(z["tokens"] for z in off["attempts"][label]),
                    readings_tokens=sum(z["prompt_tokens"] for z in on["arms"][label]["turns"]),
                )
            )
        return {k: sum(r[k] for r in first) for k in first[0]}

    return {k: tally(k) for k in NAMES}


def measure(root, origin, path, sha, reference, other, pin):
    book = locked(path, sha)
    full = assess.locked(other, pin)
    repeated, rows = select(root, origin)
    actual, batches = assess.select(reference, origin)
    if repeated != book or actual != full or book["run"]["models"] != full["models"]:
        raise ValueError("Proposals, weights or selection changed")
    take = compare.resample()
    panels = {}
    for label in repair.plan()["test"]["panels"]:
        points, digest_ = endpoints(root, book, sha, reference, full, pin, label)
        panels[label] = dict(replay=digest_, **analysis(points, take))
    records = [r for group in batches for r in group["records"]]
    return dict(
        plan=PIN,
        models=origin,
        commitments=dict(readings=pin, blind=sha),
        sessions=len(rows),
        opening=decisions(rows, records),
        panels=panels,
    )
