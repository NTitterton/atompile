"""Check geometric reasoning under equivalent and changed queries after locking the policy."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from atompile.curriculum import examples, write
from atompile.fetch import GB, atomic_json, digest
from nanollm.posttrain.boundaries import parity, prepare
from nanollm.posttrain.continuation import Plan, options
from nanollm.posttrain.encode import ACTION_ID
from nanollm.posttrain.holdout import lock, restore_full
from nanollm.posttrain.mix import Mix
from nanollm.posttrain.symmetry import TASKS, challenge, score
from nanollm.posttrain.text import Encoding


def cases(plan, root, *, create=False):
    parent = plan.args.data / "extra/test.parquet"
    source = json.loads((parent.parent / "manifest.json").read_bytes())["test"]
    if source["sha256"] != digest(parent):
        raise ValueError("Changed source questions")
    originals = [e for e in examples([parent]) if e.task in TASKS]
    if any(e.split != "test" for e in originals):
        raise ValueError("Wrong partition")
    known = [p for p, _ in plan.sources(["train", "validation", "test"], ["science", "extra"])]
    variants, metadata = challenge(originals, (r.id for r in examples(known)))
    path = root / "test.parquet"
    receipt = root / "manifest.json"
    if create and not receipt.exists():
        write(variants, path)
        atomic_json(receipt, dict(**metadata, source=source["sha256"], sha256=digest(path)))
    info = json.loads(receipt.read_bytes())
    if info != dict(**metadata, source=source["sha256"], sha256=digest(path)) or variants != list(
        examples([path])
    ):
        raise ValueError("Different variant set")
    return originals, variants, info, path


def read_moves(originals, reported, path):
    if digest(path) != reported["predictions_sha256"]:
        raise ValueError("Changed original predictions")
    lookup = {r["id"]: r for r in json.loads(path.read_bytes())}
    moves = {}
    for ex in originals:
        row = lookup[ex.id]
        if (row["task"], row["group"], row["answer"]) != (ex.task, ex.group, ex.answer):
            raise ValueError("Predictions do not match questions")
        moves[ex.id] = row["moves"][0]
    return moves


@torch.no_grad()
def evaluate(plan, receipt, root, dest):
    main = plan.root() / "test"
    report = json.loads((main / "result.json").read_bytes())
    if report["selection"] != receipt:
        raise ValueError("Primary test result does not match the locked selection")
    originals, variants, info, path = cases(plan, root)
    if {e.task for e in originals} != set(TASKS):
        raise ValueError("Missing site task")
    datasets = plan.open([(path, "test")])
    mix = Mix(datasets, "cuda")
    decoder = plan.decoder(plan.load(), datasets)
    checks = parity(decoder, datasets, all_batches=True)
    results = {}
    for label in ("pretrained", *receipt["alternatives"]):
        moves = read_moves(originals, report["results"][label], main / (label + ".json"))
        if label != "pretrained":
            restore_full(plan, decoder, receipt["alternatives"][label])
        logits, other = mix.predict(decoder, mode="base" if label == "pretrained" else "model")
        if not torch.isfinite(logits).all() or not torch.isfinite(other).all():
            raise ValueError("Non-finite probabilities")
        logits = logits.cpu().numpy()
        for row, values in zip(mix.rows, logits, strict=True):
            # As in the primary test, break exact ties by printed order.
            moves[row.id] = max(row.actions, key=lambda token: values[ACTION_ID[token]])
        table = score(originals, variants, moves)
        out = root / (label + ".json")
        atomic_json(out, moves)
        results[label] = dict(scores=table, predictions_sha256=digest(out))
        print(
            label, {k: round(v["relabel"]["both_correct"], 4) for k, v in table.items()}, flush=True
        )
    atomic_json(
        dest,
        dict(
            model=plan.name,
            selection=receipt["recommended"],
            lock_sha256=digest(plan.root() / "locked.json"),
            primary_sha256=digest(main / "result.json"),
            questions=info,
            cache=mix.info[0]["manifest_sha256"],
            replay=dict(
                batches=len(checks), max_relative_error=max(r["relative_error"] for r in checks)
            ),
            results=results,
        ),
    )


def main(args):
    plan = Plan.make(args)
    receipt = lock(plan)
    root = plan.root() / "symmetry"
    if args.mode == "score":
        return evaluate(plan, receipt, root, args.report)
    if args.reserve_gb < 0:
        raise ValueError("Negative reserve")
    _, _, info, path = cases(plan, root, create=True)
    print(info, flush=True)
    sources = [*plan.sources(["test"]), (path, "test")]
    codec = Encoding(plan.name)
    model = plan.load()
    for source, _ in sources:
        prepare(
            model,
            plan.spec.depth,
            plan.budget,
            source,
            args.cache,
            reserve=args.reserve_gb * GB,
            codec=codec,
        )
    print(
        sum(len(ds.rows) for ds in plan.open(sources)),
        "test prompts including variants",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    options(parser)
    parser.add_argument("mode", choices=("cache", "score"))
    parser.add_argument("--report", type=Path, default=Path("reports/coordinate-tests.json"))
    parser.add_argument("--reserve-gb", type=int, default=900)
    main(parser.parse_args())
