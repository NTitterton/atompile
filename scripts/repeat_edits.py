"""Repeat edit-frequency correction on the fresh, locked library requests."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from safetensors.torch import load_file

from atompile import assemblies
from atompile.fetch import atomic_json, digest
from nanollm import edit_exposure
from nanollm import edit_repeat as repeat
from nanollm.gears.tournament import fingerprint
from nanollm.library import fit, forecast, physical
from nanollm.posttrain import boundaries
from nanollm.posttrain.continuation import Plan, options
from nanollm.synthesis import final, matches, policy, space, teachers


def lineage(study):
    root = study.root
    return dict(
        version=physical.read(repeat.PLAN)["version"],
        plan=digest(repeat.PLAN),
        assembly=digest(physical.BASE / "locked.json"),
        library=digest(root / "locked.json"),
        source=digest(root / "test/forecast.json"),
        parent_scores=digest(root / "test/fields.json"),
        protocol=teachers.provenance(study.cfg),
        code={
            p.name: digest(p)
            for p in map(
                Path, (__file__, repeat.__file__, edit_exposure.__file__, assemblies.__file__)
            )
        },
    )


def active_choice(parent):
    """This separate copy records the explicitly requested RL checkpoint, preserving the lock."""
    return dict(
        parent,
        recommended="self_play",
        validation_recommendation=parent["recommended"],
        purpose="edit-repeat-v1",
        origin_lock=digest(physical.BASE / "locked.json"),
    )


@torch.no_grad()
def predict(plan, study, records, domain, sealed, args):
    root = study.root
    path = root / "questions/test.parquet"
    if (root / "test/protocol.json").exists() and not (args.dest / "predictions.json").exists():
        raise ValueError("Seal the six programs before measuring library cycles")
    datasets = plan.open([(path, "test")])
    if datasets[0].signature != sealed["prefixes"]:
        raise ValueError("Changed prefix cache")
    group = policy.Batch(datasets[0], records, domain, "cuda")
    decoder = plan.decoder(plan.load(), [study.datasets[0]])
    checks = boundaries.parity(decoder, datasets, all_batches=True)
    if (
        not checks
        or checks != physical.read(root / "test-parity.json")
        or any(x["relative_error"] for x in checks)
    ):
        raise ValueError("Different frozen backbone")
    expected = physical.read(root / "test/fields.json")
    answers = [dict(request=r.record()) for r in group.request]
    for role in edit_exposure.MODELS:
        source = final.checkpoint(physical.BASE, study.parent["alternatives"][role])
        decoder.restore(load_file(source))
        values = group.snapshot(decoder, 1.0).cpu()
        for ans, row, req, control in zip(answers, values, group.request, expected, strict=True):
            menus = domain.choices(req.window.pair)
            ans[role] = [v[list(menu)].tolist() for v, menu in zip(row, menus, strict=True)]
            if role == "supervised" and ans[role] != control["restricted"]:
                raise ValueError("Changed five-field supervised baseline")
    chosen = active_choice(study.parent)
    files = final.export(
        decoder, physical.read(physical.PREVIOUS), chosen, repeat.EXPERIMENTAL, domain
    )
    targets = repeat.targets(domain, group.request, answers, fresh=True)
    teachers.persist(
        args.dest / "predictions.json",
        dict(
            lineage=lineage(study),
            parity=checks,
            values=answers,
            targets=targets,
            experimental=files,
        ),
    )
    print(len(answers), "paired forecasts sealed", digest(args.dest / "predictions.json"))


def confirm(study, reqs, domain, previous, args):
    data = physical.read(args.dest / "predictions.json")
    targets = repeat.targets(domain, reqs, data["values"], fresh=True)
    fields = physical.read(study.root / "test/fields.json")
    folder = repeat.EXPERIMENTAL
    if (
        data["lineage"] != lineage(study)
        or data["parity"] != physical.read(study.root / "test-parity.json")
        or any(x["relative_error"] for x in data["parity"])
        or targets != data["targets"]
        or physical.read(folder / "assembly.json")["choice"] != active_choice(study.parent)
        or any(v != digest(folder / k) for k, v in data["experimental"].items())
        or len(reqs) != 128
    ):
        raise ValueError("Changed checkpoints, decisions or inputs")
    for decisions, proposal, values, old in zip(
        targets, previous, data["values"], fields, strict=True
    ):
        if values["supervised"] != old["restricted"]:
            raise ValueError("Modified parent distribution")
        for key, j in (("original", 0), ("adjusted", 1)):
            if decisions[j] != proposal["programs"][proposal["actions"][key]]:
                raise ValueError("Different control program")
    return targets


def compare_parent(root, prior, i, row):
    old = physical.read(root / "test" / f"window-{i:03d}.json")
    if fingerprint(old["row"]) != old["sha256"] or row["conditions"] != old["row"]["conditions"]:
        raise ValueError("Changed complete-cycle control or installation")
    for j, name in enumerate(("original", "adjusted")):
        idx = prior["actions"][name]
        if row["attempts"][j] != old["row"]["attempts"][idx]:
            raise ValueError("A baseline cycle changed on independent replay")


def evaluate(study, domain, reqs, prior, decisions, args):
    root = args.dest
    inputs = digest(root / "predictions.json")
    workers = args.workers if args.mode == "test" else 0
    data = []
    files = {}
    runs = 0
    steps = 0
    with ThreadPoolExecutor(workers or 1) as pool:
        arena = matches.Arena(domain, study.cfg, pool)
        for first in range(0, len(reqs), 4):
            ids = list(range(first, first + 4))
            proposals = decisions[first : first + 4]
            path = root / f"block-{first:04d}.json"
            signature = fingerprint(dict(predictions=inputs, indices=ids, programs=proposals))
            if workers and not path.exists():
                rows = arena.evaluate("test", reqs, ids, proposals)
                atomic_json(path, dict(inputs=signature, sha256=fingerprint(rows), rows=rows))
            block = physical.read(path)
            if signature != block["inputs"] or block["sha256"] != fingerprint(block["rows"]):
                raise ValueError("Changed repeated measurement")
            for i, row in zip(ids, block["rows"], strict=True):
                if (
                    len(list(repeat.check_window(study.cfg, domain, i, reqs[i], decisions[i], row)))
                    != 24
                ):
                    raise ValueError("Incomplete operating cases")
                if args.mode == "verify":
                    compare_parent(study.root, prior[i], i, row)
                seen = set()
                for a in row["attempts"]:
                    key = tuple(a["program"])
                    if key in seen:
                        continue
                    seen.add(key)
                    runs += len(a["outcomes"])
                    steps += sum(r["steps"] for r in a["outcomes"])
                data.append(row)
            files[path.name] = digest(path)
            print(len(data), "of", len(reqs), runs, "simulations", steps, "steps", flush=True)
    stats = repeat.stats(domain, study.cfg, reqs, data)
    report = dict(
        plan=physical.read(repeat.PLAN),
        predictions=inputs,
        physical=runs,
        steps=steps,
        files=files,
        results=stats,
    )
    if not workers and not args.report.exists():
        raise ValueError("Missing trial report")
    teachers.persist(args.report, report)
    print(stats["paired"]["self_play_adjusted_vs_supervised_adjusted"]["delivered_credit"])
    if args.mode == "verify":
        print("Replayed", 2 * 4 * len(reqs), "control measurements")


def run(args):
    plan = Plan.make(args)
    domain = space.Domain()
    study = fit.Training.open(plan, physical.ROOT, physical.BASE)
    if study.parent["recommended"] != "supervised":
        raise ValueError("The parent assembly checkpoint changed")
    if args.mode == "preflight":
        cfg = physical.read(repeat.PLAN)
        if tuple(cfg["arms"]) != repeat.ARMS or len(repeat.requests()) != 128:
            raise ValueError("Study menu or operating grid changed")
        for role, v in study.parent["alternatives"].items():
            print(role, final.checkpoint(physical.BASE, v))
        return
    lock = study.lock()
    records, prior, sealed = forecast.verify(study, lock, domain, args)
    reqs = [r.request for r in records]
    if reqs != repeat.requests():
        raise ValueError("Different library conditions")
    if args.mode == "predict":
        predict(plan, study, records, domain, sealed, args)
    decisions = confirm(study, reqs, domain, prior, args)
    if args.mode in ("test", "verify"):
        evaluate(study, domain, reqs, prior, decisions, args)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    options(p)
    p.add_argument("mode", choices=("preflight", "predict", "check", "test", "verify"))
    p.add_argument("--adapter", type=Path, default=Path("artifacts/models/nanollm-library"))
    p.add_argument("--dest", type=Path, default=repeat.ROOT)
    p.add_argument("--report", type=Path, default=repeat.REPORT)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    if not 1 <= args.workers <= 18:
        p.error("Use 1–18 workers")
    run(args)
