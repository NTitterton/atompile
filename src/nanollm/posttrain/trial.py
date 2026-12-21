"""Matched, multi-seed training and validation. Test data is not loaded here."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from atompile.fetch import atomic_json, digest

from .adapter import Readout, Replay, SparseLoRA, check_disjoint
from .backbone import metadata
from .learn import Batch, self_play, supervised
from .score import Evaluation, mean
from .text import MODELS


def code_digest():
    h = hashlib.sha256()
    for stem in (
        "trial",
        "adapter",
        "score",
        "learn",
        "arena",
        "briefs",
        "encode",
        "text",
        "backbone",
        "packed",
    ):
        file = Path(__file__).with_name(stem + ".py")
        h.update(file.name.encode())
        h.update(file.read_bytes())
    return h.hexdigest()


def cohort(data, role):
    groups = ("gear", "bearing") if role == "play" else ("science", "gear", "bearing")
    return [data / group / f"{role}.parquet" for group in groups]


def identifier(model, config, training, valid, play):
    return {
        "model": model,
        "revision": metadata(model)["revision"],
        "trial": digest(config),
        "code": code_digest(),
        "train": training.info,
        "validation": valid.info,
        "self_play": play.info if play else [],
    }


def train(args):
    start = time.monotonic()
    folder = args.features / args.model
    plan = json.loads(args.config.read_text())
    rl = args.phase == "rl"
    run = args.output / args.phase / args.model
    head = Readout.load(folder)
    train_inputs = cohort(args.data, "train") + args.extra_train
    training = Replay.read(folder, train_inputs, "train", head)
    valid = Replay.read(folder, cohort(args.data, "validation"), "validation", head)
    play = None
    if rl:
        play = Replay.read(folder, cohort(args.data, "play") + args.extra_play, "train", head)
    check_disjoint(training, valid, play)
    recipe = identifier(args.model, args.config, training, valid, play)
    if rl:
        source = (
            args.origin / "sft" / args.model if args.origin else args.output / "sft" / args.model
        )
        previous = json.loads((source / "result.json").read_text())
        if any(
            previous["recipe"][k] != recipe[k] for k in ("model", "revision", "train", "validation")
        ):
            raise ValueError("RL needs a matching supervised run")
        recipe["origin_sha256"] = digest(source / "result.json")
    manifest = run / "recipe.json"
    if manifest.exists() and recipe != json.loads(manifest.read_text()):
        raise ValueError("Run changed. Use a fresh output path")
    atomic_json(manifest, recipe)
    scores = Evaluation(valid.rows, plan["selection"])
    train_batch = Batch(training, head, args.device)
    validation = Batch(valid, head, args.device)
    if rl:
        play_batch = Batch(play, head, args.device)
    results = []
    parameter_count = None
    for index, seed in enumerate(plan["seeds"]):
        torch.manual_seed(seed)
        np.random.seed(seed)
        dest = run / str(seed)
        summary = dest / "best.json"
        adapter = dest / "best.safetensors"
        if summary.exists():
            best = json.loads(summary.read_bytes())
            if best["sha256"] != digest(adapter) or best["predictions"] != digest(
                dest / "validation.json"
            ):
                raise ValueError("Earlier checkpoint changed")
            results.append(best)
            parameter_count = best["parameters"]
            continue
        tick = time.monotonic()
        if rl:
            before = source / str(seed) / "best.safetensors"
            if previous["seeds"][index]["sha256"] != digest(before):
                raise ValueError("Base checkpoint changed")
            model = SparseLoRA.read(before, head).to(args.device)
            # Keep the same effective learning rate on the unnormalized activation scale.
            model.scale = train_batch.feature_scale()
            with torch.no_grad():
                model.A.div_(model.scale)
            steps = self_play(model, play_batch, train_batch, plan)
        else:
            model = train_batch.init_model(plan["sft"], head)
            steps = supervised(model, train_batch, plan["sft"])
        parameter_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
        initial = validation.project(model)
        initial_report, _ = scores.summarize(initial, validation.other)
        history = [dict(epoch=0, validation=initial_report)]
        print(f"{args.model}/{seed} initial {initial_report['score']:.6f}", flush=True)
        best = None
        for row in steps:
            logits = validation.project(model)
            report, _ = scores.summarize(logits, validation.other)
            history.append(dict(**row, validation=report))
            print(
                f"{args.model}/{seed} {row['epoch']} {report['score']:.6f}",
                {k: round(v, 5) for k, v in report["components"].items()},
                flush=True,
            )
            if best is None or report["score"] > best["score"]:
                model.checkpoint(adapter)
                best = dict(seed=seed, epoch=row["epoch"], score=report["score"], validation=report)
            atomic_json(dest / "curve.json", history)
        saved = SparseLoRA.read(adapter, head).to(args.device)
        actual, predictions = scores.summarize(
            validation.project(saved), validation.other, predictions=True
        )
        if abs(actual["score"] - best["score"]) > 1e-4:
            raise ValueError("Saved adapter score changed on round trip")
        atomic_json(dest / "validation.json", predictions)
        best.update(
            parameters=parameter_count,
            sha256=digest(adapter),
            seconds=round(time.monotonic() - tick, 3),
            predictions=digest(dest / "validation.json"),
            initial=initial_report["score"],
            duels=sum(x.get("duels", 0) for x in history),
        )
        atomic_json(summary, best)
        results.append(best)
    result = {
        "recipe": recipe,
        "phase": args.phase,
        "parameters": parameter_count,
        "seeds": results,
        "mean": mean([r["score"] for r in results]),
        "initial": mean([r["initial"] for r in results]),
        "std": float(np.std([r["score"] for r in results])),
        "total_seconds": round(time.monotonic() - start, 3),
        "torch": str(torch.__version__),
        "device": str(args.device),
        "mean_components": {
            k: mean([r["validation"]["components"][k] for r in results]) for k in plan["selection"]
        },
    }
    atomic_json(run / "result.json", result)
    print(args.model, args.phase, result["mean"], result["mean_components"], flush=True)
    return result


def select(output, report):
    scores = {}
    ids = []
    records = {}
    for model in MODELS:
        source = output / "sft" / model / "result.json"
        data = json.loads(source.read_bytes())
        cfg = data["recipe"]
        if cfg["model"] != model or data["phase"] != "sft":
            raise ValueError("Wrong model or stage")
        scores[model] = data["mean"]
        if scores[model] != mean([s["score"] for s in data["seeds"]]):
            raise ValueError("Mean score mismatch")
        ids.append(
            (
                cfg["trial"],
                cfg["code"],
                [s["seed"] for s in data["seeds"]],
                [(k, r["input"]) for k in ("train", "validation") for r in cfg[k]],
            )
        )
        records[model] = dict(
            result_sha256=digest(source),
            pretrained=data["initial"],
            mean=data["mean"],
            std=data["std"],
            components=data["mean_components"],
            seeds=[dict(seed=s["seed"], epoch=s["epoch"], score=s["score"]) for s in data["seeds"]],
            prompt_tokens=sum(r["tokens"] for k in ("train", "validation") for r in cfg[k]),
            forward_seconds=sum(r["seconds"] for k in ("train", "validation") for r in cfg[k]),
        )
    if not all(x == ids[0] for x in ids):
        raise ValueError("Unmatched comparison")
    ordered = sorted(MODELS, key=lambda key: (-scores[key], records[key]["forward_seconds"]))
    result = dict(
        winner=ordered[0],
        margin=scores[ordered[0]] - scores[ordered[1]],
        recipe=ids[0][0],
        models=records,
        cloud_usd=0,
    )
    atomic_json(report, result)
    return result
