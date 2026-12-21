"""Compare first proposals on 72 installations skipped by the original transfer study."""

from __future__ import annotations

import argparse
import gzip
import json
from collections import Counter
from contextlib import chdir
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from teach_robust import clear_caches

from atompile.curriculum import examples
from atompile.fetch import atomic_json, digest
from atompile.workspace import restore
from nanollm.gears import transfer
from nanollm.gears.tournament import fingerprint
from nanollm.posttrain.moving_arena import game_for

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "configs/placement-study.json"
TRIAL = ROOT / "configs/transfer.json"
DRIVE = Path(".local/trial/drive/test.parquet")
LEFT = "robust_subset"
RIGHT = "nominal_all"


def panel(records):
    original = list(transfer.select(records, 3))
    selected = [(k - 3, r) for k, r in transfer.select(records, 6) if k >= 3]
    earlier = {r.id for k, r in original}
    if len(earlier) != 72 or len(selected) != 72 or any(r.id in earlier for k, r in selected):
        raise ValueError("Non-independent request panel")
    return selected, fingerprint(sorted(earlier))


def selected_rows(folder, v1, report, cfg, records):
    lock = folder / "selection.json"
    predictions = folder / "test-decisions.json.gz"
    settings = cfg["full_cycles"]
    if (
        report["cfg"] != cfg
        or digest(lock) != report["selection"]
        or digest(predictions) != report["decisions"]["sha256"]
        or digest(v1) != settings["v1"]
    ):
        raise ValueError("Different training or test report")
    chosen = json.loads(lock.read_bytes())
    if (
        chosen["ranking"] != report["ranking"]
        or chosen["phase"] != "selected"
        or chosen["context"] != report["context"]
    ):
        raise ValueError("Wrong selection")
    test = json.loads(gzip.decompress(predictions.read_bytes()))
    contest = report["ranking"]
    codes = {}
    models = {}
    required = {r.id for r in records}
    for name in settings["selection"]:
        if name == "v1":
            key = "self_play"
            values = [
                (r["id"], r["moves"][0])
                for r in json.loads(v1.read_bytes())
                if r["task"] == "drive"
            ]
        else:
            arm = contest["winner"] if name == "validation_winner" else name
            seed = contest["arms"][arm]["seed"]
            key = f"{arm}.{seed}.selected"
            values = [(r["id"], r["code"]) for r in test[key] if r["task"] == "drive"]
        if not len(values) == len(records) == len(required) or set(dict(values)) != required:
            raise ValueError("Incomplete or duplicated predictions")
        codes[name] = dict(values)
        models[name] = key
    return codes, models


def prepare(folder, v1, report, cfg, measurements):
    records = list(examples([DRIVE]))
    if digest(DRIVE) != report["heldout"]["drive"]["recipe"]["input_sha256"]:
        raise ValueError("Unrecognized test geometry")
    codes, models = selected_rows(folder, v1, report, cfg, records)
    settings = cfg["full_cycles"]
    dt = measurements["dt_ps"]
    if (
        [dt, dt / 2] != settings["steps_ps"]
        or measurements["refine_per_cell"] != 1
        or list(measurements["cases"]) != ["nominal", "near", "far", "reverse"]
    ):
        raise ValueError("Unexpected transfer settings")
    pairs = [[LEFT, RIGHT], [LEFT, "v1"], [RIGHT, "v1"]]
    if models["validation_winner"] not in (models[LEFT], models[RIGHT]):
        pairs.extend([["validation_winner", "v1"], ["validation_winner", RIGHT]])
    trial = dict(
        measurements,
        version="placement-panel-v1",
        primary=settings["primary"],
        policies=list(codes),
        contrasts=pairs,
    )
    subset, old = panel(records)
    requests = []
    for idx, r in subset:
        game = game_for(r)
        if r.answer != game.teacher or r.actions != game.actions:
            raise ValueError("Different grid")
        choices = {}
        for name, policy in codes.items():
            move = policy[r.id]
            i = r.actions.index(move)
            choices[name] = dict(
                move=move,
                calls=1,
                short_utility=float(game.robust[i]),
                short_nominal_pass=bool(game.feasible[i, game.center]),
                short_all_pass=bool(game.feasible[i].all()),
            )
        requests.append(dict(id=r.id, slot=idx, brief=json.loads(r.details), selected=choices))
    return dict(
        config=trial,
        requests=requests,
        models=models,
        selection=report["selection"],
        old_ids=old,
        decisions=report["decisions"],
        v1=digest(v1),
        cad=digest(transfer.REFERENCE),
        code=transfer.source_hashes(),
        source=digest(Path(__file__)),
        study=fingerprint(cfg),
        transfer=fingerprint(measurements),
    )


def common(pairs):
    left, right = zip(*pairs, strict=True)
    shared = [
        (a["delivery_fraction"], b["delivery_fraction"])
        for a, b in pairs
        if a["admissible"] and b["admissible"]
    ]
    wins = sum(a["admissible"] and not b["admissible"] for a, b in pairs)
    losses = sum(not a["admissible"] and b["admissible"] for a, b in pairs)

    def total(rows):
        return float(np.mean([r["delivery_fraction"] if r["admissible"] else 0.0 for r in rows]))

    return dict(
        trials=len(pairs),
        gains=wins,
        losses=losses,
        both=len(shared),
        neither=len(pairs) - wins - losses - len(shared),
        left=total(left),
        right=total(right),
        difference=total(left) - total(right),
        shared_left=float(np.mean([a for a, b in shared])) if shared else None,
        shared_right=float(np.mean([b for a, b in shared])) if shared else None,
    )


def summarize(plan, data, builds):
    result = transfer.summarize(plan, data)
    result["models"] = plan["models"]
    if any(v != builds[0] for v in builds.values()):
        raise ValueError("Inconsistent simulator builds")
    result["build"] = builds[0]
    result["comparisons"] = {}
    requests = plan["requests"]
    cfg = plan["config"]
    for left, right in cfg["contrasts"]:
        name = left + "_vs_" + right
        matches = 0
        outcomes = []
        for i, r in enumerate(requests):
            a, b = (r["selected"][k]["move"] for k in (left, right))
            matches += int(a == b)
            outcomes.append((data[i, a], data[i, b]))
        by_case = {
            label: common([(a[label], b[label]) for a, b in outcomes if label in a])
            for label in [*cfg["cases"], "half_step"]
        }
        pairs = [(a[key], b[key]) for a, b in outcomes for key in cfg["cases"]]
        all_rows = common(pairs)
        if (
            abs(result["contrasts"][name]["delivery"]["difference"] - all_rows["difference"])
            > 1e-12
        ):
            raise ValueError("Panel means differ")
        result["comparisons"][name] = dict(same_code=matches, overall=all_rows, conditions=by_case)
    result["panel"] = [
        dict(
            id=r["id"],
            slot=r["slot"],
            mesh=r["brief"]["mesh"],
            load=r["brief"]["load"],
            pitch=r["brief"]["pitch"],
            moves={k: v["move"] for k, v in r["selected"].items()},
        )
        for r in requests
    ]
    strata = Counter((r["mesh"], r["load"], r["pitch"]) for r in result["panel"])
    if len(strata) != 24 or set(strata.values()) != {3}:
        raise ValueError("Unbalanced panel")
    return result


def run(a):
    cfg = json.loads(STUDY.read_bytes())
    measurements = json.loads(TRIAL.read_bytes())
    report = json.loads(a.report.read_bytes())
    folder = a.run.resolve()
    v1 = a.v1.resolve()
    root = a.output.resolve()
    note = a.out.resolve()
    with TemporaryDirectory(prefix="placement-panel-") as work:
        study = Path(work) / "study"
        restore(a.machines.resolve(), study, ("drive",), ("test",), sha256=cfg["machines"])
        clear_caches()
        try:
            with chdir(study):
                plan = prepare(folder, v1, report, cfg, measurements)
                if not a.verify:
                    transfer.write_plan(root, plan)
                stamp = digest(root / "recipe.json")
                print("Sealed", stamp, plan["models"], flush=True)
                data, builds = transfer.run(plan, root, workers=0 if a.verify else a.workers)
                stats = summarize(plan, data, builds)
        finally:
            clear_caches()
    receipt = dict(
        recipe=stamp,
        selection=report["selection"],
        excluded=plan["old_ids"],
        inputs=digest(a.report),
        trials=fingerprint([[i, code, rows] for (i, code), rows in sorted(data.items())]),
        **stats,
    )
    if a.verify:
        if json.loads(note.read_bytes()) != receipt:
            raise ValueError("Results changed")
    else:
        atomic_json(note, receipt)
    print(receipt["simulations"], receipt["comparisons"][LEFT + "_vs_" + RIGHT]["overall"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--machines", type=Path, default=Path("artifacts/snapshots/v1/machines"))
    p.add_argument("--run", type=Path, default=Path("runs/placement-study"))
    p.add_argument("--v1", type=Path, default=Path("runs/continuation/gpt-oss/test/self_play.json"))
    p.add_argument("--report", type=Path, default=Path("reports/placement-study.json"))
    p.add_argument("--output", type=Path, default=Path("runs/placement-panel"))
    p.add_argument("--out", type=Path, default=Path("reports/placement-panel.json"))
    p.add_argument("--workers", type=int, choices=range(1, 7), default=2)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    if any(
        q.resolve().is_relative_to(d.resolve())
        for q in (a.out, a.output)
        for d in (a.machines, a.run, a.report, a.v1)
    ):
        p.error("Outputs must be separate from sources")
    run(a)
