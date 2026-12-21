"""Complete engagement cycles for the preselected held-out placement requests."""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import platform
import random
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np

from atompile.curriculum import examples
from atompile.fetch import atomic_json, digest
from nanollm.posttrain.arena import GEAR_ACTIONS, grid_for
from nanollm.posttrain.moving_arena import MovingBrief
from nanollm.synthesis.outcomes import paired, resample, work

from . import bank, kinetic, moving, tandem
from .mount_report import verify_trial
from .parts import REFERENCE

VERSION = "held-out-turns-v1"
SOURCES = ("pretrained", "supervised", "self_play", "editor", "self_play_revised")


def read(path):
    return json.loads(path.read_bytes())


def select(records, per_cell, meshes=bank.GEARS["test"]):
    cells = defaultdict(list)
    seen = set()
    for row in records:
        brief = MovingBrief(**json.loads(row.details))
        if (
            row.task != "drive"
            or row.split != "test"
            or row.object != brief.mesh
            or row.group != "mesh/" + brief.mesh
            or row.actions != GEAR_ACTIONS
            or row.id in seen
        ):
            raise ValueError("Mismatched or repeated drive request")
        cells[brief.mesh, brief.load, brief.pitch].append(row)
        seen.add(row.id)
    keys = list(itertools.product(meshes, kinetic.DUTY, moving.SPEEDS))
    if set(keys) != set(cells) or min(map(len, cells.values())) < per_cell or per_cell < 1:
        raise ValueError("Insufficient requests in some mesh and duty cells")
    for key in keys:
        chosen = sorted(
            cells[key], key=lambda r: hashlib.sha256((VERSION + "\0" + r.id).encode()).digest()
        )
        yield from enumerate(chosen[:per_cell])


def decisions(identifier, game, sequences):
    if (
        any(
            len(a) != 5 or len(set(a)) != 5 or not set(a) <= set(game.actions)
            for a in sequences.values()
        )
        or set(sequences) != set(SOURCES)
        or sequences["self_play_revised"][0] != sequences["self_play"][0]
    ):
        raise ValueError("Incomplete or incompatible proposal lists")
    robust = dict(zip(game.actions, game.robust.tolist(), strict=True))
    proposals = dict(
        center=["220"],
        uniform=[random.Random(VERSION + "/uniform/" + identifier).choice(game.actions)],
        pretrained=sequences["pretrained"][:1],
        supervised=sequences["supervised"][:1],
        self_play=sequences["self_play"][:1],
        supervised_5=sequences["supervised"],
        self_play_5=sequences["self_play"],
        editor_5=sequences["editor"],
        revised_5=sequences["self_play_revised"],
        screen_75=game.actions,
    )
    selected = {}
    for key, choices in proposals.items():
        action = max(choices, key=robust.__getitem__)
        i = game.actions.index(action)
        selected[key] = dict(
            move=action,
            calls=len(choices),
            short_utility=robust[action],
            short_nominal_pass=bool(game.feasible[i, game.center]),
            short_all_pass=bool(game.feasible[i].all()),
        )
    return selected


def rankings(root, revision, primary):
    result = {}
    for name in SOURCES:
        path = root / "test" / (name + ".json")
        if digest(path) != revision["policies"][name]["actions_sha256"]:
            raise ValueError("Editor predictions changed")
        rows = read(path)
        lookup = {r["id"]: r["actions"] for r in rows if r["task"] == "drive"}
        if len(lookup) != sum(r["task"] == "drive" for r in rows):
            raise ValueError("Duplicate prediction")
        if name in ("pretrained", "supervised", "self_play"):
            path = primary / "test" / (name + ".json")
            expected = read(primary / "test/result.json")["results"][name]["predictions_sha256"]
            if digest(path) != expected or lookup != {
                r["id"]: r["moves"] for r in read(path) if r["task"] == "drive"
            }:
                raise ValueError("Language policy predictions changed")
        result[name] = lookup
    return result


def prepare(cfg, language, editor, source, report):
    selection = read(language / "locked.json")
    held = language / "test/result.json"
    revision = read(report)
    receipt = revision["sources"]
    if (
        cfg["version"] != VERSION
        or read(held)["selection"] != selection
        or digest(held) != receipt["baseline"]
        or digest(editor / "locked.json") != receipt["editor"]
        or digest(language / "locked.json") != receipt["language"]
        or digest(source) not in {r["recipe"]["input_sha256"] for r in read(held)["test_files"]}
        or digest(source) != read(source.with_suffix(".json"))["sha256"]
    ):
        raise ValueError("Incomplete held-out decision or changed test file")
    rankings_by_arm = rankings(editor, revision, language)
    rows = list(examples([source]))
    if any(set(lookup) != {r.id for r in rows} for lookup in rankings_by_arm.values()):
        raise ValueError("Missing predictions")
    for name, sha in read(source.with_suffix(".json"))["input_hashes"].items():
        if digest(moving.OUT / "test" / name) != sha:
            raise ValueError("Changed short trajectory")
    requests = []
    for slot, row in select(rows, cfg["per_cell"]):
        brief = MovingBrief(**json.loads(row.details))
        game = brief.payoffs()
        sequences = {k: v[row.id] for k, v in rankings_by_arm.items()}
        selected = decisions(row.id, game, sequences)
        if list(selected) != cfg["policies"] or game.teacher != row.answer:
            raise ValueError("Changed request or policies")
        requests.append(
            dict(id=row.id, slot=slot, brief=asdict(brief), sequences=sequences, selected=selected)
        )
    return dict(
        config=cfg,
        requests=requests,
        selection=selection,
        revision=digest(report),
        test=digest(held),
        briefs=digest(source),
        cad=digest(REFERENCE),
        code=source_hashes(),
    )


def source_hashes():
    root = Path(__file__).parent
    scripts = [
        "contact.c",
        "trajectory.c",
        "transfer.py",
        "dynamics.py",
        "parts.py",
        "kinetic.py",
        "tandem.py",
        "surface.py",
        "mount_report.py",
    ]
    return {name: digest(root / name) for name in scripts}


def write_plan(root, plan):
    path = root / "recipe.json"
    if not path.exists():
        atomic_json(path, plan)
    if read(path) != plan:
        raise ValueError("Mismatched full-cycle recipe")
    return digest(path)


def read_plan(root, cfg, identity):
    path = root / "recipe.json"
    if digest(path) != identity:
        raise ValueError("Full-cycle plan digest mismatch")
    plan = read(path)
    if (
        plan["config"] != cfg
        or cfg["version"] != VERSION
        or plan["cad"] != digest(REFERENCE)
        or plan["code"] != source_hashes()
        or any(
            v["move"] not in GEAR_ACTIONS for r in plan["requests"] for v in r["selected"].values()
        )
    ):
        raise ValueError("Different simulator or actions")
    return plan


def compiled():
    root = Path(__file__).parent
    return dict(
        os=platform.system(),
        arch=platform.machine(),
        contact=digest(root / "_contact.so"),
        trajectory=digest(root / "_trajectory.so"),
    )


def conditions(cfg, brief, slot):
    for label, case in cfg["cases"].items():
        trial = dict(start=0, **case)
        if "load_multiplier" in trial:
            trial["load_pn_nm"] = brief.load * trial.pop("load_multiplier")
        yield label, trial, cfg["dt_ps"]
    if slot < cfg["refine_per_cell"]:
        yield "half_step", dict(start=0), cfg["dt_ps"] / 2


def session(cfg, request, action, *, existing=None):
    brief = MovingBrief(**request["brief"])
    mesh = grid_for(brief.mesh).mesh
    pose = brief.physical(action)
    mount = tandem.Mount(pose["span_angstrom"], pose["axial_angstrom"], pose["clock"])
    move = [0, 0, mount.span, mount.axial, mount.clock]
    pitches = math.lcm(mesh.driver.teeth, mesh.follower.teeth)
    results = {}
    for label, trial, step in conditions(cfg, brief, request["slot"]):
        row = (
            tandem.evaluate(mesh, mount, brief, trial, pitches=pitches, dt=step)
            if existing is None
            else existing[label]
        )
        if row.get("mesh", brief.mesh) != brief.mesh:
            raise ValueError("Different gear pair")
        verify_trial(
            row,
            move,
            trial,
            dict(pitches=pitches, dt=step),
            asdict(brief),
            follower_teeth=mesh.follower.teeth,
        )
        results[label] = row
    if existing is not None and existing != results:
        raise ValueError("Different scenario set")
    return results


def run(plan, root, workers=0, *, subset=None):
    """Evaluate identical actions just once per request, never discard failed attempts."""
    path = root / "recipe.json"
    if workers:
        write_plan(root, plan)
    current = compiled() if workers else None
    if read(path) != plan:
        raise ValueError("Mismatched full-cycle recipe")
    identity = digest(path)
    tasks = [
        (i, a)
        for i, r in enumerate(plan["requests"])
        if subset is None or i in subset
        for a in sorted({v["move"] for v in r["selected"].values()})
    ]

    if not tasks:
        raise ValueError("Empty full-cycle partition")
    builds = {}

    def measure(task):
        i, action = task
        file = root / "runs" / f"{i:03d}-{action}.json"
        req = plan["requests"][i]
        if file.exists():
            item = read(file)
            if (item["recipe"], item["id"], item["action"]) != (identity, req["id"], action):
                raise ValueError("Wrong motion record")
            recorded = item["build"]
            if (
                workers
                and recorded != current
                or not workers
                and recorded != builds.setdefault(i, recorded)
            ):
                raise ValueError("Simulator build changed within a request")
            results = session(plan["config"], req, action, existing=item["cases"])
        elif workers:
            results = session(plan["config"], req, action)
            atomic_json(
                file,
                dict(recipe=identity, id=req["id"], action=action, build=current, cases=results),
            )
        else:
            raise FileNotFoundError(file)
        return task, results

    if not workers:
        return dict(map(measure, tasks)), builds
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for count, _ in enumerate(pool.map(measure, tasks), 1):
            if count % 10 == 0 or count == len(tasks):
                print(count, "of", len(tasks), "distinct placements", flush=True)
    return run(plan, root, subset=subset)


def scores(rows):
    """No delivery credit without a successful motion and a balanced energy ledger."""
    utility = np.asarray([row["utility"] for row in rows])
    return dict(
        delivery=float(
            np.mean([row["delivery_fraction"] if row["admissible"] else 0.0 for row in rows])
        ),
        pass_fraction=float(np.mean([row["admissible"] for row in rows])),
        all_passed=all(row["admissible"] for row in rows),
        robust=float(0.25 * utility[0] + 0.25 * utility.mean() + 0.50 * utility.min()),
    )


def summarize(plan, data):
    cfg, requests = plan["config"], plan["requests"]
    strata = [(b["mesh"], b["load"], b["pitch"]) for b in (r["brief"] for r in requests)]
    draws = resample(
        ["/".join(map(str, x)) for x in strata], draws=cfg["bootstrap"]["draws"], label=VERSION
    )
    grouped = {
        mesh: [j for j, t in enumerate(strata) if t[0] == mesh]
        for mesh in sorted({t[0] for t in strata})
    }
    if not requests or next(iter(cfg["cases"])) != "nominal":
        raise ValueError("A nominal condition is required first")
    results = {}
    columns = {}
    for name in cfg["policies"]:
        choices = [r["selected"][name] for r in requests]
        output = [data[(i, r["move"])] for i, r in enumerate(choices)]
        table = [scores([row[k] for k in cfg["cases"]]) for row in output]
        columns[name] = {k: [r[k] for r in table] for k in table[0]}

        def rows(indices, output=output):
            return [output[i][k] for i in indices for k in cfg["cases"]]

        checks = [row for row in output if "half_step" in row]
        short = [d["short_nominal_pass"] for d in choices]
        nominal = [d["nominal"]["admissible"] for d in output]
        results[name] = dict(
            calls=choices[0]["calls"],
            requests=len(requests),
            unique_codes=len({c["move"] for c in choices}),
            mean_short_utility=float(np.mean([v["short_utility"] for v in choices])),
            short_nominal_passes=sum(short),
            short_all_passes=sum(c["short_all_pass"] for c in choices),
            lost_nominal=sum(a and not b for a, b in zip(short, nominal, strict=True)),
            gained_nominal=sum(b and not a for a, b in zip(short, nominal, strict=True)),
            entire_panel=sum(r["all_passed"] for r in table),
            overall=work(rows(range(len(requests)))),
            mesh={k: work(rows(indices)) for k, indices in grouped.items()},
            cases={k: work([r[k] for r in output]) for k in cfg["cases"]},
            refinement=dict(
                attempts=len(checks),
                original=sum(r["nominal"]["admissible"] for r in checks),
                refined=sum(r["half_step"]["admissible"] for r in checks),
                changed=sum(
                    r["nominal"]["admissible"] != r["half_step"]["admissible"] for r in checks
                ),
            ),
        )
    contrasts = {}
    for a, b in cfg["contrasts"]:
        contrasts[a + "_vs_" + b] = {
            key: paired(values, columns[b][key], draws) for key, values in columns[a].items()
        }
    return dict(
        config=cfg,
        requests=len(requests),
        evaluated_placements=len(data),
        simulations=sum(len(records) for records in data.values()),
        steps=sum(row["steps"] for records in data.values() for row in records.values()),
        policies=results,
        contrasts=contrasts,
    )
