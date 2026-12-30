"""Check whether training choices reproduce the lowest-cost individual edit."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file

from atompile.fetch import digest
from nanollm.workshop import combination_controls as data
from nanollm.workshop.body_cuts import encode
from nanollm.workshop.tooth_scan import write_once

PINS = {
    "physical": "d7cb86a2388416856b5b8f046b67ff15d65f417ee5a6fc894693c987034057e2",
    "ranked": "e83cd9bbe7363b45a0fcba08c225be22527de5ea7ae1661c30b8c4193a6f2acc",
}
FEEDBACK = "df7bbdb91f0a21ae8dbc60aeb38cf0f39a46f233320f6257fa6b53c49290d0e6"
SEEDS = (2731503, 2731504, 2731505)
ROLES = ("supervised", "direct", "league")
REPORT = Path("reports/combination-ranks.json")


def choices(scores, order):
    """The recorded columns already refer to physical cuts in both runs."""
    n = len(scores)
    if (
        not n
        or scores.dtype != np.dtype("float32")
        or scores.shape != (n, 64)
        or not np.isfinite(scores).all()
        or order.shape != (n, 16, 4)
        or order.dtype.kind not in "iu"
        or not (np.sort(order, axis=2) == np.arange(4)).all()
    ):
        raise ValueError("Expected complete decisions in physical order")
    values = scores.astype(np.float64).reshape(n, 16, 4)
    digits = values.argmax(-1)
    ranked = np.take_along_axis(values, order, axis=-1)
    rank = np.take_along_axis(order.argsort(-1), digits[:, :, None], axis=2)[:, :, 0]
    # A tie can favor a lower physical digit than the best individual edit.
    margins = ranked[:, :, 0] - ranked[:, :, 1:].max(-1)
    counts = np.bincount(rank.ravel(), minlength=4)
    return dict(
        sites=int(rank.size),
        identical_sites=int(counts[0]),
        identical_words=int((rank == 0).all(1).sum()),
        rank_counts=counts.tolist(),
        cut_counts=np.bincount(digits.ravel(), minlength=4).tolist(),
        minimum_margin=float(margins.min()),
        tied_for_first=int((margins == 0).sum()),
        decisions=hashlib.sha256(digits.astype("u1").tobytes()).hexdigest(),
    )


def load(path, sha):
    if (
        path.is_symlink()
        or not path.is_file()
        or path.stat().st_size > 5000000
        or digest(path) != sha
    ):
        raise ValueError("Different score file")
    return load_file(path)


def study(folder, packaged):
    observations = data.observations("train", FEEDBACK)
    order = np.stack([case.order for case in observations])
    if order.shape != (1024, 16, 4):
        raise ValueError("Wrong training sample")
    sets = {}
    for layout, pin in PINS.items():
        file = Path("reports") / f"combination-fit-{layout}.json"
        if file.is_symlink() or digest(file) != pin:
            raise ValueError("Different training record")
        record = json.loads(file.read_bytes())
        model = record["run"]
        if (
            record["order"] != layout
            or model["feedback"] != FEEDBACK
            or set(model["seeds"]) != set(map(str, SEEDS))
        ):
            raise ValueError("Wrong model")
        if packaged:
            root = (folder if layout == "physical" else folder / layout) / "logits"
        else:
            root = folder / ("combination-models-" + layout)
        if root.is_symlink():
            raise ValueError("Unexpected score folder")
        raw = load(root / "base.safetensors", model["base"])
        if set(raw) != {"base"} or raw["base"].shape != (1024, 72):
            raise ValueError("Invalid base outputs")
        results = {"base": choices(raw["base"][:, :64], order)}
        for seed in SEEDS:
            p = (
                root / f"{seed}-scores.safetensors"
                if packaged
                else root / str(seed) / "scores.safetensors"
            )
            raw = load(p, model["seeds"][str(seed)]["files"]["scores.safetensors"])
            if set(raw) != set(ROLES) | {"tester"}:
                raise ValueError("Invalid roles")
            for role in ROLES:
                results[f"{role}-{seed}"] = choices(raw[role], order)
        for k, summary in results.items():
            if summary["cut_counts"] != record["training_metrics"][k]["frequency"]:
                raise ValueError("Incorrect interpretation of columns")
        sets[layout] = results
    return dict(version="combination-ranks-1", training=PINS, feedback=FEEDBACK, orders=sets)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--models", type=Path)
    src.add_argument("--package", type=Path)
    action = p.add_mutually_exclusive_group(required=True)
    action.add_argument("--record", action="store_true")
    action.add_argument("--verify", action="store_true")
    args = p.parse_args()
    if args.record and REPORT.exists():
        p.error("Need an unused destination")
    record = study(args.models or args.package, args.package is not None)
    write_once(REPORT, encode(record), args.verify)
    print(digest(REPORT))


if __name__ == "__main__":
    main()
