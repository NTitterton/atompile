"""Freeze the selection on validation and audit the unseen tests only after that lock."""

from __future__ import annotations

import json
from dataclasses import asdict

import torch
from safetensors.torch import load_file

from atompile.fetch import atomic_json, digest

from .backbone import metadata
from .benchmark import Benchmark
from .boundaries import parity
from .controls import Controls
from .mix import Mix, validate_mixture
from .runner import fingerprint
from .text import Encoding


def stage(plan, phase):
    folder = plan.root() / phase
    record = json.loads((folder / "result.json").read_bytes())
    config = json.loads((folder / "recipe.json").read_bytes())
    curve = json.loads((folder / "curve.json").read_bytes())
    best = max(curve, key=lambda r: r["validation"]["score"])
    if (
        record["model"] != plan.name
        or record["phase"] != phase
        or record["recipe"] != digest(folder / "recipe.json")
        or record["history_sha256"] != digest(folder / "curve.json")
        or config["code"] != fingerprint()
        or config["settings"] != plan.settings
        or config["comparison"] != digest(plan.args.comparison)
        or record["best"] != best
        or best["sha256"] != digest(folder / "best.safetensors")
        or [e["epoch"] for e in curve] != list(range(plan.settings[phase]["epochs"] + 1))
    ):
        raise ValueError("Changed result or incomplete training phase")
    for e in curve:
        if e["sha256"] != digest(folder / f"epoch-{e['epoch']}.safetensors") or e[
            "predictions"
        ] != digest(folder / f"validation-{e['epoch']}.json"):
            raise ValueError("Adapter or validation predictions changed")
    return config, curve


def choice(stage, entry):
    return dict(
        phase=stage,
        epoch=entry["epoch"],
        sha256=entry["sha256"],
        validation=entry["validation"]["score"],
    )


def choose(sft, rl):
    best_sft = max(sft, key=lambda row: row["validation"]["score"])
    best_rl = max(rl[1:], key=lambda row: row["validation"]["score"])
    candidates = dict(supervised=choice("sft", best_sft), self_play=choice("rl", best_rl))
    selected = max(candidates, key=lambda k: candidates[k]["validation"])
    return selected, candidates


def selection(plan):
    before, sft = stage(plan, "sft")
    after, rl = stage(plan, "rl")
    if (
        before["origin"] != digest(plan.origin)
        or after["origin"] != digest(plan.root() / "sft/best.safetensors")
        or any(before[k] != after[k] for k in before if k not in ("origin", "phase"))
    ):
        raise ValueError("Invalid continuation lineage")
    recommended, candidates = choose(sft, rl)
    # Compare the shallow output adapters with the same initial seed as the
    # winner's attention run. Avoid any seed choice based on test outcomes.
    seed = plan.origin.parent.name
    origin = plan.args.trial / "rl" / plan.name
    shallow = json.loads((origin / "result.json").read_bytes())
    if (
        shallow["phase"] != "rl"
        or shallow["recipe"]["model"] != plan.name
        or shallow["recipe"]["origin_sha256"] != digest(plan.origin.parent.parent / "result.json")
    ):
        raise ValueError("Changed projection baseline")
    rl_seed = next(r for r in shallow["seeds"] if str(r["seed"]) == seed)
    if rl_seed["sha256"] != digest(origin / seed / "best.safetensors"):
        raise ValueError("Shallow control changed")
    return dict(
        model=plan.name,
        revision=metadata(plan.name)["revision"],
        comparison=digest(plan.args.comparison),
        training={k: digest(plan.root() / k / "result.json") for k in ("sft", "rl")},
        projection_seed=int(seed),
        projection_sft=digest(plan.origin),
        projection_rl=rl_seed["sha256"],
        alternatives=candidates,
        recommended=recommended,
        selection=plan.settings["selection"],
    )


def lock(plan, *, create=False):
    path = plan.root() / "locked.json"
    if not path.exists() and not create:
        raise ValueError("Lock the validation result first")
    receipt = selection(plan)
    if path.exists():
        if receipt != json.loads(path.read_bytes()):
            raise ValueError("The frozen selection changed")
    else:
        atomic_json(path, receipt)
    return receipt


def restore_full(plan, decoder, entry):
    source = plan.root() / entry["phase"] / f"epoch-{entry['epoch']}.safetensors"
    if digest(source) != entry["sha256"]:
        raise ValueError("Checkpoint drift")
    decoder.restore(load_file(source))


def export_model(plan, decoder, receipt, folder):
    record = receipt["alternatives"][receipt["recommended"]]
    restore_full(plan, decoder, record)
    if not folder.exists():
        decoder.export(folder)
        files = {
            key: digest(folder / key)
            for key in ("adapter_config.json", "adapter_model.safetensors")
        }
        doc = dict(
            model=plan.name,
            revision=receipt["revision"],
            attention=asdict(plan.spec),
            token_ids=decoder.tokens.tolist(),
            files=files,
            choice=receipt,
            prompt_template=Encoding(plan.name).render("{{prompt}}"),
        )
        atomic_json(folder / "designer.json", doc)
    else:
        doc = json.loads((folder / "designer.json").read_bytes())
        if doc["choice"] != receipt or any(
            digest(folder / k) != doc["files"][k]
            for k in ("adapter_config.json", "adapter_model.safetensors")
        ):
            raise ValueError("The destination already has a different model")
    return doc["files"]


@torch.no_grad()
def evaluate(plan, dest):
    receipt = lock(plan)
    train, ds = Mix.read(plan, "train")
    valid, _ = Mix.read(plan, "validation")
    play, _ = Mix.read(plan, "play")
    test, tds = Mix.read(plan, "test")
    validate_mixture(train, valid, play, test)
    recipe = json.loads((plan.root() / "sft/recipe.json").read_bytes())
    if (
        train.info != recipe["train"]
        or valid.info != recipe["validation"]
        or play.info != recipe["play"]
    ):
        raise ValueError("Training groups or caches changed after locking")
    print("Verified held-out groups", len(test), flush=True)
    score = Benchmark(test.rows, plan.settings["selection"])
    controls = Controls(train.rows, test.rows)
    decoder = plan.decoder(plan.load(), ds)
    checks = parity(decoder, tds, all_batches=True)
    results = {}
    out = plan.root() / "test"
    out.mkdir(exist_ok=True, parents=True)

    def measure(label, mode):
        logits, other = test.predict(decoder, mode=mode)
        metrics, rows = score.summarize(logits, other, predictions=True)
        path = out / (label + ".json")
        atomic_json(path, rows)
        report = dict(**metrics, checks=controls.score(rows), predictions_sha256=digest(path))
        results[label] = report
        print(label, metrics["score"], metrics["components"], flush=True)

    measure("pretrained", "base")
    measure("projection_sft", "head")
    previous = (
        plan.args.trial / "rl" / plan.name / str(receipt["projection_seed"]) / "best.safetensors"
    )
    decoder.action.load_state_dict(load_file(previous))
    decoder.action.A.div_(decoder.action.scale)
    measure("projection_rl", "head")
    for label, entry in receipt["alternatives"].items():
        restore_full(plan, decoder, entry)
        measure(label, "model")
    checksums = export_model(plan, decoder, receipt, dest)
    report = dict(
        model=plan.name,
        selection=receipt,
        count=len(test),
        test_files=test.info,
        baselines=controls.baselines(),
        results=results,
        replay=dict(
            batches=len(checks), maximum_relative_error=max(r["relative_error"] for r in checks)
        ),
        adapter=checksums,
    )
    atomic_json(out / "result.json", report)
    return report
