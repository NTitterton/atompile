"""Compare two fresh league fits to the archived reference without reading test outcomes."""

from __future__ import annotations

import argparse
import csv
import gzip
from pathlib import Path

import fit_turns as fitting
import turn_choices as original
import turn_store as store
from safetensors.torch import load_file

from atompile.fetch import digest
from nanollm.gears import turn_arrays as ta
from nanollm.gears.turn_metrics import picks

panel = original.panel


def reference(folder, stage):
    arm = stage + ".league"
    baseline = folder / original.fit.FITS[stage]
    recorded = panel.read(baseline)
    proof = folder / ("variation-" + stage + ".json")
    path = folder / ("variation-" + stage + "-choices.csv.gz")
    if digest(path) != panel.read(proof)["csv"]:
        raise ValueError("Modified decisions")
    with gzip.open(path, "rt") as f:
        items = list(csv.DictReader(f))
    main = "raw.delivery.league"
    actions = {r["id"]: r[main] for r in items}
    if len(actions) != ta.SIZES["test"] + ta.SIZES["validation"] or len(actions) != len(items):
        raise ValueError("Missing choices")
    if stage == "full":
        official = panel.read(folder / original.CHOICES)
        if official["fits"] != digest(baseline) or any(
            actions[r["id"]] != r["choices"][arm] for r in official["requests"]
        ):
            raise ValueError("Changed control")
    return recorded, actions, dict(fits=digest(baseline), choices=digest(proof))


def compare(folder, a, cfg, recorded, baseline):
    path = folder / "training.json"
    doc = panel.read(path)
    arm = a.stage + ".league"
    schedule = fitting.syllabus(cfg, arm)
    if (
        doc["policy"] != arm
        or doc["schedule"] != schedule
        or doc["script"] != digest(Path(fitting.__file__))
        or doc["protocol"] != fitting.CONFIG
        or doc["implementation"] != digest(Path(fitting.policy.__file__))
        or doc["updates"] != 2400
        or doc["duels"] != 1843200
    ):
        raise ValueError("Other protocol or policy")
    stats = dict(
        recipe=digest(path),
        torch=doc["torch"],
        duels=doc["duels"],
        updates=doc["updates"],
        weights={},
        matched_weights=0,
        matched_epochs=0,
        decisions={},
    )
    models = []
    for seed in cfg["seeds"]:
        net = fitting.policy.initialize(cfg, seed, doc["scale"])
        for role, stage in (("train", "sft"), ("play", "league")):
            key = f"{a.stage}.{stage}.{seed}"
            old = recorded["fits"][key]
            row = doc["seeds"][str(seed)][role]
            source = folder / f"{role}-{seed}.safetensors"
            if digest(source) != row["sha256"] or old["scale"] != doc["scale"]:
                raise ValueError("Unexpected weights or scale")
            net.load_state_dict(load_file(source), strict=True)
            stats["weights"][key] = row["sha256"]
            stats["matched_weights"] += int(old["sha256"] == row["sha256"])
            stats["matched_epochs"] += sum(
                int(x == y) for x, y in zip(row["curve"], old["curve"], strict=True)
            )
        models.append(net)
    for role in ("validation", "test"):
        meta = panel.read(a.reports / "full-states.json")["roles"][role]
        rows = store.load(a.cache, role, "prompts", meta["prompts"]).to_pylist()
        ids = [r["id"] for r in rows]
        x = fitting.policy.Inputs.read(store.load(a.cache, role, "states", meta["states"]), ids)
        answers = folder / (role + ".json")
        if digest(answers) != doc["decisions"][role]["sha256"]:
            raise ValueError("Modified answers")
        selections = panel.read(answers)
        choice = picks(rows, selections)
        replay = fitting.choices(models, x)
        stats["decisions"][role] = dict(
            sha256=digest(answers),
            requests=len(rows),
            same_as_original=sum(selections[i] == baseline[i] for i in ids),
            replayed=sum(selections[i] == v for i, v in zip(ids, replay, strict=True)),
        )
        if role == "validation":
            name = "short" if a.stage == "short" else "cycles"
            split = "short" if name == "short" else role
            label = panel.read(a.reports / f"full-{split}.json")["roles"][role][name]
            feedback = ta.unpack(name, store.load(a.cache, role, name, label), ids)
            stats["validation"] = original.results(feedback, choice)
    return stats, doc["dataset"]


def run(a):
    original.fit.prepare()
    recorded, baseline, refs = reference(a.reports, a.stage)
    cfg = store.settings()
    info = {}
    archive = None
    for path in a.roots:
        stats, sha = compare(path, a, cfg, recorded, baseline)
        if (archive and sha != archive) or stats["torch"] in info:
            raise ValueError("Compare the same inputs on distinct Torch versions")
        archive = sha
        info[stats["torch"]] = stats
        print(
            stats["torch"],
            stats["matched_weights"],
            stats["matched_epochs"],
            stats["decisions"],
            stats["validation"]["mean"],
            flush=True,
        )
    panel.source.write_once(
        a.out,
        dict(
            script=digest(Path(__file__)),
            stage=a.stage,
            inputs=archive,
            reference=refs,
            versions=info,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("short", "full"))
    p.add_argument("roots", nargs="+", type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--cache", type=Path, default=store.CACHE)
    p.add_argument("--reports", type=Path, default=store.menu.REPORTS)
    run(p.parse_args())
