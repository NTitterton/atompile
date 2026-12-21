"""Paired test of self-play with an explicit, label-free format likelihood term."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from atompile.fetch import atomic_json, digest
from nanollm.posttrain import validity
from nanollm.posttrain.adapter import Readout, Replay, SparseLoRA, check_disjoint
from nanollm.posttrain.learn import Batch, Referee
from nanollm.posttrain.score import Evaluation
from nanollm.posttrain.trial import cohort, identifier


def main(a):
    model = "gpt-oss"
    base = Path("runs/trial/sft") / model
    plan = json.loads(a.config.read_bytes())
    saved = json.loads((base / "result.json").read_bytes())
    folder = Path("runs/features") / model
    head = Readout.load(folder)
    data = [
        Replay.read(
            folder, cohort(Path(".local/trial"), role), "train" if role == "play" else role, head
        )
        for role in ("train", "validation", "play")
    ]
    check_disjoint(*data)
    recipe = identifier(model, a.config, *data)
    if any(
        recipe[k] != saved["recipe"][k] for k in ("model", "train", "validation", "trial", "code")
    ):
        raise ValueError("Wrong starting experiment")
    info = dict(
        source_sha256=digest(base / "result.json"),
        original_sha256=digest(Path("runs/trial/rl") / model / "result.json"),
        protocol=digest(Path(validity.__file__)),
        runner=digest(Path(__file__)),
        sampling=digest(Path(validity.__file__).with_name("optimize.py")),
        training=recipe,
        device=a.device,
        torch_version=str(torch.__version__),
        weights=[0, 0.02, 0.10],
    )
    dest = a.root
    manifest = dest / "recipe.json"
    if manifest.exists() and json.loads(manifest.read_bytes()) != info:
        raise ValueError("Different experiment")
    atomic_json(manifest, info)
    train, valid, play = [Batch(d, head, a.device) for d in data]
    referee = Referee(play)
    evaluator = Evaluation(valid.rows, plan["selection"])
    output = {}
    for weight in info["weights"]:
        summaries = []
        for i, seed in enumerate(plan["seeds"]):
            torch.manual_seed(seed)
            np.random.seed(seed)
            origin = base / str(seed) / "best.safetensors"
            if digest(origin) != saved["seeds"][i]["sha256"]:
                raise ValueError("Starting adapter changed")
            policy = SparseLoRA.read(origin, head).to(a.device)
            policy.scale = train.feature_scale()
            with torch.no_grad():
                policy.A.div_(policy.scale)
            directory = dest / f"w{weight:.2f}" / str(seed)
            directory.mkdir(exist_ok=True, parents=True)
            initial, _ = evaluator.summarize(valid.project(policy), valid.other)
            if abs(initial["score"] - saved["seeds"][i]["score"]) > 0.005:
                raise ValueError("Starting score drift")
            history = [dict(epoch=0, validation=initial)]
            best = None
            for row in validity.experiment(policy, play, train, plan, referee, weight):
                report, _ = evaluator.summarize(valid.project(policy), valid.other)
                history.append(dict(**row, validation=report))
                if best is None or report["score"] > best["score"]:
                    best = dict(
                        epoch=row["epoch"], score=report["score"], seed=seed, validation=report
                    )
                    policy.checkpoint(directory / "best.safetensors")
            actual = SparseLoRA.read(directory / "best.safetensors", head).to(a.device)
            record, answers = evaluator.summarize(
                valid.project(actual), valid.other, predictions=True
            )
            if abs(record["score"] - best["score"]) > 1e-4:
                raise ValueError("Adapter changed")
            atomic_json(directory / "curve.json", history)
            atomic_json(directory / "validation.json", answers)
            metrics = dict(
                score=record["score"],
                **{
                    f"{t}_{key}": record["tasks"][t][key]
                    for t in ("gear", "bearing")
                    for key in ("utility", "legal_mass", "verified5", "accuracy")
                },
                science=record["components"]["science"],
            )
            print(
                weight,
                seed,
                best["epoch"],
                *[f"{metrics[k]:.5g}" for k in ("score", "gear_legal_mass", "bearing_legal_mass")],
                flush=True,
            )
            summaries.append(
                dict(
                    seed=seed,
                    epoch=best["epoch"],
                    metrics=metrics,
                    parameters=digest(directory / "best.safetensors"),
                    predictions=digest(directory / "validation.json"),
                )
            )
        avg = {
            k: float(np.mean([s["metrics"][k] for s in summaries])) for k in summaries[0]["metrics"]
        }
        output[str(weight)] = dict(mean=avg, records=summaries)
    atomic_json(
        a.report,
        dict(recipe=digest(manifest), versions=info["weights"], device=a.device, results=output),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path("configs/comparison.json"))
    p.add_argument("--root", type=Path, default=Path("runs/format"))
    p.add_argument("--report", type=Path, default=Path("reports/format-probe.json"))
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    main(p.parse_args())
