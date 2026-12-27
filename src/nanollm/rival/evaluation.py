"""Withhold the operating panel until validation commits one machine per fit."""

from __future__ import annotations

import json
import math
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from atompile.fetch import digest
from nanollm.gears.mount_report import compare_lock
from nanollm.gears.tournament import fingerprint, save

from . import game as g
from . import league, policy

CANDIDATES = Path("reports/rivals-candidates.json")
SELECTION = Path("reports/rivals-selection.json")
STAGES = ("validation", "test", "refine", "endurance", "challenge")


def key(arm, seed):
    return f"{arm}-{seed}"


def catalog(training):
    """Replay 12 fits, including all updates, before admitting validation candidates."""
    cfg = g.settings()["training"]
    reports = {}
    groups = {"original": [b.program for b in g.openings()]}
    for seed in cfg["seeds"]:
        runs = set()
        for arm in cfg["arms"]:
            folder = league.locations(training, seed, arm)[1]
            report = league.start(training, seed, arm, None, None, verify=True, portable=True)
            runs.add(fingerprint(json.loads((folder / "run.json").read_bytes())["run"]))
            name = key(arm, seed)
            reports[name] = report
            groups[name] = report["designs"]
        if len(runs) != 1:
            raise ValueError("All arms of a seed must run on the same host build")
    return dict(plan=g.PIN, training=reports, groups=groups)


def check_catalog(candidates):
    cfg = g.settings()["training"]
    expect = {key(arm, seed) for arm in cfg["arms"] for seed in cfg["seeds"]}
    record = candidates["groups"]
    if (
        candidates["plan"] != g.PIN
        or set(record) != expect | {"original"}
        or set(candidates["training"]) != expect
        or record["original"] != [b.program for b in g.openings()]
    ):
        raise ValueError("Incomplete training panel")
    for name, report in candidates["training"].items():
        if (
            name != key(report["arm"], report["seed"])
            or report["designs"] != record[name]
            or len(record[name]) != len(g.openings())
            or report["rounds"] != cfg["rounds"]
            or report["totals"]["launches"]
            != cfg["rounds"] * (cfg["children"] + 1) * len(g.openings()) * 4
        ):
            raise ValueError("Invalid candidate report or rollout budget")
        for move in record[name]:
            g.Build(*move)


def offers(index):
    cfg = g.settings()["challenge"]
    return g.draw(cfg["seed"], 4, index, count=g.settings()["training"]["offers"])


def load_agents(training, seed, arm, report):
    actor, tester = policy.initialize(seed)
    models = dict(actor=actor, tester=tester if arm == "league" else None)
    path = league.locations(training, seed, arm)[1] / "final.npz"
    if report["sha256"] != digest(path):
        raise ValueError("Final weights changed")
    league.load_checkpoint(path, models)
    return models


@torch.no_grad()
def challenge_panel(candidates, winners, training):
    """Average log probabilities within a common menu. Use one offer for all players."""
    cfg = g.settings()["challenge"]
    slates = [offers(i) for i in range(cfg["installations"])]
    all_log = []
    for seed in g.settings()["training"]["seeds"]:
        name = key("league", seed)
        tester = load_agents(training, seed, "league", candidates["training"][name])["tester"]
        chosen = g.Build(*winners[name])
        predictions = policy.advice(tester, [chosen] * len(slates), slates)
        scores = predictions.log().numpy()
        all_log.append(scores - scores.mean(1, keepdims=True))
    ranks = np.mean(all_log, axis=0)
    result = []
    for i, row in enumerate(slates):
        best = int(ranks[i].argmax())
        result.append(
            dict(
                index=i,
                candidates=fingerprint([x.vector for x in row]),
                choice=best,
                scores=ranks[i].tolist(),
                installation=row[best].vector,
            )
        )
    return result


def challenges(rows):
    cfg = g.settings()["challenge"]
    if len(rows) != cfg["installations"]:
        raise ValueError("Incomplete challenge panel")
    selected = []
    for i, row in enumerate(rows):
        menu = offers(i)
        scores = np.asarray(row["scores"])
        if (
            row["index"] != i
            or row["candidates"] != fingerprint([x.vector for x in menu])
            or scores.shape != (len(menu),)
            or not np.isfinite(scores).all()
            or not math.isclose(float(scores.mean()), 0.0, abs_tol=1e-10)
            or type(row["choice"]) is not int
            or row["choice"] != int(scores.argmax())
            or row["installation"] != menu[row["choice"]].vector
        ):
            raise ValueError("Invalid learned stress panel")
        selected.append(menu[row["choice"]])
    return selected


def select(record, averages):
    winners = {}
    for name, moves in record.items():
        if len(moves) != len(averages[name]) or not np.isfinite(averages[name]).all():
            raise ValueError("Missing validation result")
        winners[name] = moves[int(np.argmax(averages[name]))]
    return winners


def admitted(stage, candidates, selection=None):
    if stage not in STAGES:
        raise ValueError("Unknown assessment")
    check_catalog(candidates)
    if stage == "validation":
        groups = candidates["groups"]
        sealed = None
    else:
        if (
            not selection
            or selection["plan"] != g.PIN
            or selection["pool"] != fingerprint(candidates)
            or selection["winners"] != select(candidates["groups"], selection["grade"])
        ):
            raise ValueError("The validation choices have not been committed")
        sealed = fingerprint(selection)
        groups = {
            label: [move, g.Build(*move).intact().program]
            for label, move in selection["winners"].items()
        }
    tests = challenges(selection["challenge"]) if stage == "challenge" else g.panel(stage)
    builds = list(dict.fromkeys(g.Build(*b) for moves in groups.values() for b in moves))
    if len(tests) != g.settings()[stage]["installations"] or len(set(tests)) != len(tests):
        raise ValueError("Invalid challenge dimensions")
    if stage != "validation" and set(tests) & set(g.panel("validation")):
        raise ValueError("Validation overlap")
    mapping = {
        name: [builds.index(g.Build(*move)) for move in moves] for name, moves in groups.items()
    }
    experiment = dict(
        stage=stage,
        candidates=fingerprint(candidates),
        sealed=sealed,
        groups=mapping,
        builds=[b.program for b in builds],
        installations=[s.vector for s in tests],
        code=digest(Path(__file__)),
    )
    return experiment, builds, tests


def record_path(folder, i):
    return folder / f"installation-{i:04}.json.gz"


def verify(row, plan, builds, stress, mode, index):
    if (
        row["panel"] != plan
        or row["index"] != index
        or row["installation"] != stress.vector
        or not math.isfinite(row["elapsed"])
        or row["elapsed"] < 0
    ):
        raise ValueError("Mismatched installation")
    league.consistent(row["run"])
    for b, r in zip(builds, row["outcomes"], strict=True):
        g.check(b, stress, mode, r)
    return row["outcomes"]


def assess(root, stage, spec, workers, *, verify_only=False, offset=0, stop=None, reserve=0):
    """Distribute by installation so all contender comparisons are on one host."""
    experiment, builds, tests = spec
    plan = fingerprint(experiment)
    mode = g.settings()[stage]
    folder = root / stage
    stop = len(tests) if stop is None else stop
    if (
        stage != experiment["stage"]
        or not 0 <= offset < stop <= len(tests)
        or not 1 <= workers <= 32
        or not math.isfinite(reserve)
        or reserve < 0
    ):
        raise ValueError("Invalid stage, range or workers")
    source = league.identity()
    if not verify_only:
        folder.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i in range(offset, stop):
            path = record_path(folder, i)
            s = tests[i]
            if path.is_file():
                verify(league.restore(path), plan, builds, s, mode, i)
                continue
            if verify_only:
                raise ValueError(f"Missing record at {path}")
            if shutil.disk_usage(folder).free < reserve * 1e9 + 40_000_000:
                raise ValueError("Evaluation would violate disk reserve")
            start = time.monotonic()
            outcomes = g.matches(pool, builds, [s] * len(builds), mode)
            row = dict(
                panel=plan,
                run=source,
                index=i,
                installation=s.vector,
                elapsed=time.monotonic() - start,
                outcomes=outcomes,
            )
            verify(row, plan, builds, s, mode, i)
            league.store(path, row)
            print(
                stage,
                i + 1,
                "of",
                stop,
                len(builds) * 4,
                "launches",
                round(row["elapsed"], 2),
                flush=True,
            )
    print("verified", stage, offset, stop, plan, flush=True)


def read(root, stage, spec):
    experiment, builds, tests = spec
    plan = fingerprint(experiment)
    mode = g.settings()[stage]
    folder = root / stage
    records = []
    stamps = []
    if set(folder.glob("*.json.gz")) != {record_path(folder, i) for i in range(len(tests))}:
        raise ValueError("Incomplete panel")
    for i, s in enumerate(tests):
        row = league.restore(record_path(folder, i))
        records.append(verify(row, plan, builds, s, mode, i))
        stamps.append(fingerprint(row))
    return records, dict(experiment=experiment, inputs=fingerprint(stamps))


def selection(candidates, root):
    """No calls to test measurements. Prepare the learned challenge from training weights."""
    spec = admitted("validation", candidates)
    results, stamp = read(root, "validation", spec)
    grade = {
        name: [math.fsum(g.grade(row[i]) for row in results) / len(results) for i in idx]
        for name, idx in spec[0]["groups"].items()
    }
    winners = select(candidates["groups"], grade)
    return dict(
        plan=g.PIN,
        pool=fingerprint(candidates),
        validation=fingerprint(stamp),
        grade=grade,
        winners=winners,
        challenge=challenge_panel(candidates, winners, root / "training"),
    )


def publish(path, report, *, verify_only):
    if verify_only:
        old = json.loads(path.read_bytes())
        compare_lock(old, report)
    else:
        save(path, report)
    print(path, digest(path))


def open_release(stage, pool=CANDIDATES, seal=SELECTION, sha256=None):
    if stage != "validation" and (not sha256 or digest(seal) != sha256):
        raise ValueError(
            "Pass the published SHA-256 of the selection file before accessing the test panel"
        )
    candidates = json.loads(pool.read_bytes())
    selection = None if stage == "validation" else json.loads(seal.read_bytes())
    return admitted(stage, candidates, selection)
