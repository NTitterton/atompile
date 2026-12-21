"""Report paired group and seed sensitivity separately from the fixed selection criterion."""

import argparse
import json
from pathlib import Path

import numpy as np

from atompile.fetch import atomic_json, digest
from nanollm.posttrain.uncertainty import sensitivity


def read_seeded(folder):
    file = folder / "result.json"
    doc = json.loads(file.read_bytes())
    data = []
    seeds = []
    for seed in doc["seeds"]:
        path = folder / str(seed["seed"]) / "validation.json"
        if seed["predictions"] != digest(path):
            raise ValueError("Prediction file changed")
        data.append(json.loads(path.read_bytes()))
        seeds.append(seed["seed"])
    return data, seeds, doc["mean"]


def trial(a):
    first, second = [read_seeded(a.trial / key) for key in a.stages]
    if first[1] != second[1]:
        raise ValueError("Unpaired seeds")
    mix = json.loads(a.config.read_bytes())["selection"]
    result = sensitivity(first[0], second[0], mix)
    if not np.isclose(result["difference"], first[2] - second[2], atol=1e-8):
        raise ValueError("Score did not reconstruct")
    return dict(split="validation", order=a.stages, seeds=first[1], **result)


def holdout(a):
    doc = json.loads((a.test / "result.json").read_bytes())
    data = []
    for key in a.stages:
        if key not in doc["results"]:
            raise ValueError("Unknown policy")
        source = a.test / (key + ".json")
        if doc["results"][key]["predictions_sha256"] != digest(source):
            raise ValueError("Prediction file changed")
        data.append([json.loads(source.read_bytes())])
    result = sensitivity(*data, doc["selection"]["selection"])
    left, right = [doc["results"][k]["score"] for k in a.stages]
    if not np.isclose(result["difference"], left - right, atol=1e-8):
        raise ValueError("Score did not reconstruct")
    return dict(split="test", order=a.stages, **result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stages", nargs=2)
    p.add_argument("--trial", type=Path, default=Path("runs/trial"))
    p.add_argument("--config", type=Path, default=Path("configs/comparison.json"))
    p.add_argument("--test", type=Path)
    p.add_argument("--report", type=Path, required=True)
    args = p.parse_args()
    result = holdout(args) if args.test else trial(args)
    atomic_json(args.report, result)
    print(result["order"], result["difference"], result["percentiles"])
