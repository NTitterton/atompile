"""Validate training lineage, complete match coverage and validation-only selection."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from atompile.fetch import digest
from nanollm.gears.tournament import fingerprint
from nanollm.posttrain.holdout import choose
from nanollm.posttrain.runner import fingerprint as decoder_fingerprint

from . import matches, questions, space, teachers


def code():
    state = hashlib.sha256(decoder_fingerprint().encode())
    for name in ("fit", "select", "engine", "matches", "policy", "questions", "space", "teachers"):
        state.update(Path(__file__).with_name(name + ".py").read_bytes())
    return state.hexdigest()


def recipe(root, cfg, domain, primary, phase, source, caches):
    return dict(
        phase=phase,
        settings=cfg,
        origin=digest(source),
        code=code(),
        base=primary,
        inputs=caches,
        simulation=teachers.provenance(cfg),
        questions={
            role: digest(root / "questions" / (role + ".json")) for role in questions.ROLES[:-1]
        },
        menus={pair: [list(x) for x in domain.choices(pair)] for pair in cfg["training_pairs"]},
    )


def stage(root, phase, expected):
    folder = root / phase
    result = teachers.load(folder / "result.json")
    settings = expected["settings"][phase]
    if (
        teachers.load(folder / "recipe.json") != expected
        or result["phase"] != phase
        or result["recipe"] != digest(folder / "recipe.json")
        or result["history_sha256"] != digest(folder / "curve.json")
        or result["epochs"] != settings["epochs"]
        or result["model"] != expected["base"]["model"]
    ):
        raise ValueError("Changed run or incomplete assembly phase")
    curve = teachers.load(folder / "curve.json")
    best = max(curve, key=lambda row: row["validation"]["score"])
    if (
        best != result["best"]
        or digest(folder / "best.safetensors") != best["sha256"]
        or [r["epoch"] for r in curve] != list(range(result["epochs"] + 1))
    ):
        raise ValueError("Inconsistent selection or missing epoch")
    for row in curve:
        i = row["epoch"]
        val = folder / f"validation-{i}.json"
        if (
            row["sha256"] != digest(folder / f"epoch-{i}.safetensors")
            or row["predictions"] != digest(val)
            or row["validation"] != matches.summary(teachers.load(val))
        ):
            raise ValueError("Modified validation observations")
    return curve


def check_episode(row, requests, cfg, role, index, epoch):
    i = row["index"]
    if (
        i != index
        or row["request"] != requests[i].record()
        or row["conditions"] != space.stresses(cfg, requests[i], role, i, epoch)
    ):
        raise ValueError("Wrong request or challenge set")
    for trial in row["attempts"]:
        values = trial["outcomes"]
        if len(values) != len(row["conditions"]) or not np.isclose(
            trial["utility"], space.robustness(values), rtol=0, atol=1e-12
        ):
            raise ValueError("Invalid program utility")


def audit_matches(root, cfg, specs):
    """Recheck one contest per play request per epoch, including failed engagements."""
    directory = root / "rl"
    identity = digest(directory / "recipe.json")
    n = cfg["rl"]["rivals"]
    records = {}
    coverage = set()
    evaluations = 0
    physical = 0
    steps = 0
    for file in sorted((directory / "matches").glob("match-*.json")):
        data = teachers.load(file)
        found = data["episodes"]
        if fingerprint(found) != data["sha256"] or not found:
            raise ValueError("Damaged contest history")
        indices = [r["index"] for r in found]
        programs = [[p["program"] for p in r["attempts"]] for r in found]
        choices = [
            i
            for i in range(cfg["rl"]["epochs"])
            if fingerprint(dict(inputs=identity, epoch=i, indices=indices, proposals=programs))
            == data["key"]
        ]
        if len(choices) != 1:
            raise ValueError("Wrong opponent or training epoch")
        epoch = choices[0]
        for row, moves, i in zip(found, programs, indices, strict=True):
            if not 0 <= i < len(specs) or (epoch, i) in coverage or len(moves) != 2 * n:
                raise ValueError("Unexpected or repeated request")
            coverage.add((epoch, i))
            check_episode(row, specs, cfg, "play", i, epoch)
            distinct = {}
            for a in row["attempts"]:
                p = tuple(a["program"])
                if p in distinct and distinct[p] != a:
                    raise ValueError("Repeated program with a different measurement")
                distinct[p] = a
            physical += len(distinct) * len(row["conditions"])
            evaluations += len(row["attempts"]) * len(row["conditions"])
            steps += sum(m["steps"] for d in distinct.values() for m in d["outcomes"])
        records[file.name] = digest(file)
    if len(coverage) != len(specs) * cfg["rl"]["epochs"] or not coverage:
        raise ValueError("Partial match coverage")
    return dict(
        duels=len(coverage) * n,
        evaluations=evaluations,
        physical=physical,
        steps=steps,
        records_sha256=fingerprint(records),
        files=len(records),
    )


def decide(root, cfg):
    s = teachers.load(root / "sft/recipe.json")
    r = teachers.load(root / "rl/recipe.json")
    before = s["base"]
    if (
        s["settings"] != cfg
        or s["code"] != code()
        or s["simulation"] != teachers.provenance(cfg)
        or r != {**s, "phase": "rl", "origin": digest(root / "sft/best.safetensors")}
        or s["origin"] != before["alternatives"][before["recommended"]]["sha256"]
        or s["phase"] != "sft"
    ):
        raise ValueError("Incorrect primary initialization or assembly training lineage")
    curves = {k: stage(root, k, v) for k, v in (("sft", s), ("rl", r))}
    domain = space.Domain()
    if s["menus"] != {k: [list(v) for v in domain.choices(k)] for k in cfg["training_pairs"]}:
        raise ValueError("Changed assembly action space")
    requests = {}
    for role in questions.ROLES[:-1]:
        if digest(root / "questions" / (role + ".json")) != s["questions"][role]:
            raise ValueError("Altered input receipt")
        rows = questions.read(cfg, domain, root / "questions", role)
        requests[role] = [x.request for x in rows]
    for phase, curve in curves.items():
        for item in curve:
            path = root / phase / f"validation-{item['epoch']}.json"
            rows = teachers.load(path)
            if len(rows) != len(requests["validation"]):
                raise ValueError("Incomplete validation")
            for i, row in enumerate(rows):
                check_episode(row, requests["validation"], cfg, "validation", i, 0)
    counts = audit_matches(root, cfg, requests["play"])
    if counts["duels"] != teachers.load(root / "rl/result.json")["duels"]:
        raise ValueError("Missing contests")
    chosen, options = choose(curves["sft"], curves["rl"])
    return dict(
        model=before["model"],
        revision=before["revision"],
        settings=fingerprint(cfg),
        origin=s["origin"],
        alternatives=options,
        recommended=chosen,
        training={k: digest(root / k / "result.json") for k in curves},
        contests=counts,
    )


def verify(root, cfg, *, create=False):
    path = root / "locked.json"
    if not path.exists() and not create:
        raise ValueError("Lock the assembly experiment before testing")
    record = decide(root, cfg)
    teachers.persist(path, record)
    return record
