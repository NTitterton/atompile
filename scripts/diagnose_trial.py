"""Run fixed-action, equal-call and context controls on the frozen comparison validation set."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from atompile.curriculum import examples
from atompile.fetch import atomic_json, digest
from nanollm.posttrain.adapter import Readout, Replay, SparseLoRA
from nanollm.posttrain.controls import Controls, aggregate
from nanollm.posttrain.learn import Batch
from nanollm.posttrain.score import Evaluation
from nanollm.posttrain.text import MODELS
from nanollm.posttrain.trial import cohort


def summary(analysis):
    return {k: v["summary"] for k, v in analysis.items()}


def main(args):
    train = list(examples(cohort(args.data, "train")))
    validation = list(examples(cohort(args.data, "validation")))
    ctl = Controls(train, validation)
    report = dict(partition="validation", controls=ctl.baselines(), models={})
    weights = json.loads(args.config.read_bytes())["selection"]
    evaluator = Evaluation(validation, weights)
    for name in args.models:
        folder = args.features / name
        head = Readout.load(folder)
        valid = Replay.read(folder, cohort(args.data, "validation"), "validation", head)
        if valid.rows != validation:
            raise ValueError("Validation order or data changed")
        batch = Batch(valid, head, "cpu")
        untrained = SparseLoRA(head.base.shape[-1], 1, head.softcap)
        result, base = evaluator.summarize(batch.project(untrained), batch.other, predictions=True)
        checks = {"untrained": dict(score=result["score"], metrics=summary(ctl.score(base)))}
        for stage in args.phases:
            path = args.runs / stage / name
            file = path / "result.json"
            data = json.loads(file.read_bytes())
            if (
                data["recipe"]["trial"] != digest(args.config)
                or data["recipe"]["validation"] != valid.info
            ):
                raise ValueError("Unmatched trial")
            if stage == "sft" and not np.isclose(result["score"], data["initial"], atol=1e-4):
                raise ValueError("Untrained score does not reproduce")
            scores = []
            details = []
            for trial in data["seeds"]:
                row = path / str(trial["seed"])
                pred = row / "validation.json"
                if (
                    digest(pred) != trial["predictions"]
                    or digest(row / "best.safetensors") != trial["sha256"]
                ):
                    raise ValueError("Predictions or weights changed")
                predictions = json.loads(pred.read_bytes())
                scores.append(summary(ctl.score(predictions)))
                details.append(
                    dict(
                        seed=trial["seed"],
                        epoch=trial["epoch"],
                        score=trial["score"],
                        metrics=scores[-1],
                    )
                )
            means = {task: aggregate([s[task] for s in scores]) for task in scores[0]}
            checks[stage] = dict(
                score=data["mean"],
                std=data["std"],
                metrics=means,
                seeds=details,
                result_sha256=digest(file),
            )
            print(
                name,
                stage,
                round(data["mean"], 6),
                {k: round(v["context_gain"], 6) for k, v in means.items()},
                flush=True,
            )
        report["models"][name] = checks
    atomic_json(args.report, report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("models", nargs="+", choices=MODELS)
    p.add_argument("--config", type=Path, default=Path("configs/comparison.json"))
    p.add_argument("--data", type=Path, default=Path(".local/trial"))
    p.add_argument("--features", type=Path, default=Path("runs/features"))
    p.add_argument("--runs", type=Path, default=Path("runs/trial"))
    p.add_argument("--report", type=Path, default=Path("reports/trial-controls.json"))
    p.add_argument("--phases", nargs="+", choices=["sft", "rl"], default=["sft"])
    with torch.no_grad():
        main(p.parse_args())
