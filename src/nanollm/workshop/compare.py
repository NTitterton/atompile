"""Paired two-step comparisons on held-out installations and repeated duties."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np

from atompile.fetch import digest
from nanollm.gears import tournament
from nanollm.gears.mount_report import compare_lock
from nanollm.rival import game, program, repair, repair_results, results

from . import assess, study

REPORT = Path("reports/repair-training.json")


def resample():
    """Each starting design contributes exactly as many sessions in every draw."""
    cfg = assess.cfg()
    n = cfg["sessions"]
    k = len(game.openings())
    if not n or n % k:
        raise ValueError("Unequal opening counts")
    bins = np.arange(n).reshape(-1, k)
    shape = (cfg["resamples"], len(bins), k)
    take = np.random.default_rng(cfg["seed"]).integers(len(bins), size=shape)
    return (k * take + np.arange(k)).reshape(cfg["resamples"], n)


def paired(x, y, take):
    a = np.asarray(x)
    b = np.asarray(y)
    if a.size != assess.cfg()["sessions"] or a.shape != b.shape:
        raise ValueError("Missing matched trials")
    a = a.reshape(-1, 1)
    b = b.reshape(-1, 1)
    shift = results.paired(a, b, take, assess.cfg()["percentiles"])
    del shift["by_seed"]
    return dict(**shift, by_opening=(a - b).reshape(-1, len(game.openings())).mean(0).tolist())


def edits(entries, take):
    stats = {}
    for player in assess.names():
        methods = [e["arms"][player] for e in entries]
        grades = np.array([r["scores"] for r in methods])
        picks = [r["choice"] for r in methods]
        selected = [game.grade(r["records"]) for r in methods]
        if not np.array_equal(grades.argmax(1), picks) or not np.allclose(
            grades.max(1), selected, rtol=1e-10, atol=1e-10
        ):
            raise ValueError("Unexpected winner")
        all_moves = [m for r in methods for m in r["turns"]]
        matrix = np.zeros((len(program.FAULTS),) * 2, int)
        for m in all_moves:
            matrix[m["diagnosis"], program.Edit.parse(m["code"]).fault] += 1
        first = [r["turns"][0] for r in methods]
        stats[player] = dict(
            entered=grades.mean(0).tolist(),
            frequencies=[picks.count(j) for j in range(repair.N_STEPS + 1)],
            selected=float(np.mean(selected)),
            gain=paired(selected, grades[:, 0], take),
            attempts=len(all_moves),
            changed=sum(m["changed"] for m in all_moves),
            reverted=sum(
                r["turns"][0]["changed"] and r["turns"][1]["build"] == e["opening"]
                for r, e in zip(methods, entries, strict=True)
            ),
            distinct=len({m["code"][3:] for m in all_moves}),
            cuts=dict(sorted(Counter(m["code"][3:9] for m in all_moves).items())),
            tokens=sum(m["prompt_tokens"] for m in all_moves),
            diagnoses=dict(
                correct=int(matrix.trace()),
                total=int(matrix.sum()),
                first_correct=sum(
                    program.Edit.parse(m["code"]).fault == m["diagnosis"] for m in first
                ),
                labels=list(program.FAULTS),
                actual_by_predicted=matrix.tolist(),
            ),
        )
    return stats


def join(root, sha, decision, other, control_sha, controls, label):
    """Include all common comparison arms only after both commitments are frozen."""
    sources = {}
    files = []
    groups = {k: [] for k in (*assess.names(), *repair_results.players())}
    costs = dict(launches=0, steps=0)
    for i, builds in enumerate(decision["builds"]):
        row = assess.panel(root, sha, i, label, builds)
        ext = repair_results.panel(other, control_sha, i, label, controls["builds"][i])
        if row["results"]["opening"] != ext["results"]["opening"]:
            raise ValueError("Independent opening measurements disagree")
        bank = {}
        for trial, table in ((row, builds), (ext, controls["builds"][i])):
            for k, launches in trial["results"].items():
                design = game.Build(*table[k])
                if bank.setdefault(design, launches) != launches:
                    raise ValueError("Same build produced different measurements")
            sources[tournament.fingerprint(trial["origin"])] = trial["origin"]
        for k, z in (ext["results"] | row["results"]).items():
            groups[k].append([z])
        for k in costs:
            costs[k] += row["counts"][k]
        files.append([row["file"], ext["file"]])
    return {k: results.scores(a) for k, a in groups.items()}, dict(
        counts=costs, origins=sources, trials=tournament.fingerprint(files)
    )


def compare(a, b, take):
    return dict(
        grade=paired(a["aggregate"]["score"], b["aggregate"]["score"], take),
        passes=paired(a["aggregate"]["pass_rate"], b["aggregate"]["pass_rate"], take),
        complete=paired(a["aggregate"]["complete"], b["aggregate"]["complete"], take),
        shared=results.common(a, b),
    )


def panel_metrics(players, take):
    return dict(
        summaries={k: results.summarize(z) for k, z in players.items()},
        contrasts={
            f"{a}-{b}": compare(players[a], players[b], take)
            for a in ("league", "sft", "base")
            for b in players
            if b != a
        },
    )


def detail(groups, panels, take):
    entries = [r for batch in groups for r in batch["records"]]
    counts = [v for batch in groups for v in batch["costs"]]
    local = edits(entries, take)
    same = panels["same"]
    transfer = panels["transfer"]
    differences = {}
    for k in assess.names():
        selected = results.scores([[v["arms"][k]["records"]] for v in entries])
        differences[k] = dict(
            same_minus_coarse=compare(same[k], selected, take),
            changed_verdicts=int((same[k]["ok"] != selected["ok"]).sum()),
            transfer_minus_same=compare(transfer[k], same[k], take),
        )
    return dict(
        sessions=len(entries),
        fit={k: sum(r[k] for r in counts) for k in ("steps", "launches")},
        decisions=local,
        sensitivity=differences,
    )


def measure(root, origin, path, sha, other, control_path, control_sha, output, *, verify):
    book = assess.locked(path, sha)
    repeated, batches = assess.select(root, origin)
    if repeated != book:
        raise ValueError("Changed 120B selection or policy")
    controls = repair_results.locked(control_path, control_sha)
    if controls != repair_results.candidates(repair_results.read(other)):
        raise ValueError("Changed control selection")
    take = resample()
    tests = {}
    summaries = {}
    for label in repair.plan()["test"]["panels"]:
        data, meta = join(root, sha, book, other, control_sha, controls, label)
        tests[label] = data
        summaries[label] = dict(**meta, **panel_metrics(data, take))
    result = dict(
        protocol=study.PIN,
        selection=sha,
        controls=control_sha,
        models=origin,
        script=digest(Path(__file__)),
        **detail(batches, tests, take),
        analysis=summaries,
        primary=summaries["transfer"]["contrasts"]["league-sft"]["grade"],
    )
    if verify:
        compare_lock(json.loads(output.read_bytes()), result)
    else:
        tournament.save(output, result)
    return result["primary"]
