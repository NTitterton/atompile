"""Train a separate force adapter without touching the selected design weights."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors.torch import load_file

from atompile import direction, steps
from atompile.fetch import GB, atomic_json, digest
from nanollm.posttrain import boundaries, holdout, progress, runner
from nanollm.posttrain.mix import Mix
from nanollm.posttrain.optimize import Engine
from nanollm.posttrain.text import Encoding

from . import metrics


def source(plan):
    record = holdout.lock(plan)
    ref = record["alternatives"][record["recommended"]]
    file = plan.root() / ref["phase"] / f"epoch-{ref['epoch']}.safetensors"
    if plan.name != "gpt-oss" or digest(file) != ref["sha256"]:
        raise ValueError("Incorrect placement checkpoint")
    return record, file


def local_plan(plan, args):
    opts = SimpleNamespace(**{**vars(plan.args), "output": args.study})
    if opts.output.resolve() == plan.args.output.resolve():
        raise ValueError("Keep the direction study in a separate directory")
    return replace(plan, args=opts, settings=direction.setting(args.experiment))


def recipe(plan, args):
    return dict(
        code=runner.fingerprint(),
        experiment={p.name: digest(p) for p in (Path(__file__), Path(metrics.__file__))},
        settings=direction.setting(args.experiment),
        model=plan.name,
        comparison=digest(plan.args.comparison),
        parent=digest(plan.root() / "locked.json"),
        fit=digest(args.questions / "fit.json"),
        native=steps.check_questions(args.diagnostic),
        torch=str(torch.__version__),
    )


def lock(plan, args, *, create=False):
    local = local_plan(plan, args)
    config, start = source(plan)
    info = recipe(plan, args)
    if direction.check(args.questions)["settings"] != local.settings:
        raise ValueError("Changed sampling or settings")
    first, curve = holdout.stage(local, "sft")
    second, play = holdout.stage(local, "rl")
    if (
        any(first[k] != v or second[k] != v for k, v in info.items())
        or first["phase"] != "sft"
        or second["phase"] != "rl"
        or first["origin"] != digest(start)
        or second["origin"] != digest(local.root() / "sft/best.safetensors")
        or first["inputs"] != second["inputs"]
    ):
        raise ValueError("Changed force adapter lineage")
    recommended, alternatives = holdout.choose(curve, play)
    result = dict(
        format="local-force-v1",
        model=plan.name,
        revision=config["revision"],
        parent=info["parent"],
        source=first["origin"],
        training={p: digest(local.root() / p / "result.json") for p in ("sft", "rl")},
        selection=local.settings["selection"],
        recommended=recommended,
        alternatives=alternatives,
    )
    path = args.study / "locked.json"
    if create and not path.exists():
        atomic_json(path, result)
    if not path.is_file() or json.loads(path.read_bytes()) != result:
        raise ValueError("Missing or changed force checkpoint selection")
    return result


def files(folder, test, diagnostic):
    names = (
        [("local", "test"), ("cartesian", "test")]
        if test
        else [("local", role) for role in direction.NAMES[:-1]]
    )
    selected = {
        (kind if test else role): (direction.tab(folder, kind, role), direction.split(role))
        for kind, role in names
    }
    if test:
        for key in steps.check_questions(diagnostic):
            selected[key] = (diagnostic / (key + ".parquet"), "test")
    return selected


def cache(plan, args, *, test):
    source(plan)
    if test:
        lock(plan, args)
    if args.reserve_gb < 0:
        raise ValueError("Negative storage reserve")
    info = direction.check(args.questions, test=test, replay=True, frozen=plan.args.data)
    if direction.setting(args.experiment) != info["settings"]:
        raise ValueError("Unexpected study settings")
    codec = Encoding(plan.name)
    model = plan.load()
    paths = files(args.questions, test, args.diagnostic)
    for path, _ in paths.values():
        boundaries.prepare(
            model,
            plan.spec.depth,
            plan.budget,
            path,
            plan.args.cache,
            codec=codec,
            reserve=args.reserve_gb * GB,
        )
    datasets = plan.open(list(paths.values()))
    print("Verified", sum(len(d.rows) for d in datasets), "questions", flush=True)


def initialize(plan, args, test):
    record = direction.check(args.questions, test=test)
    if record["settings"] != direction.setting(args.experiment):
        raise ValueError("Wrong protocol")
    paths = files(args.questions, test, args.diagnostic)
    datasets = plan.open(list(paths.values()))
    data = {k: Mix([ds], "cuda") for k, ds in zip(paths, datasets, strict=True)}
    decoder = plan.decoder(plan.load(), [datasets[0]])
    checks = boundaries.parity(decoder, datasets, all_batches=True)
    label = "test" if test else "fit"
    atomic_json(args.study / (label + "-parity.json"), checks)
    print(label, "replay", len(checks), max(row["relative_error"] for row in checks), flush=True)
    return decoder, data


def fit(plan, args):
    if (args.study / "locked.json").exists():
        raise ValueError("Already locked")
    local = local_plan(plan, args)
    _, parent = source(plan)
    decoder, data = initialize(plan, args, False)
    score = metrics.Score(data["validation"].rows)
    settings = recipe(plan, args)
    for phase in ("sft", "rl"):
        folder = local.root() / phase
        base = parent if phase == "sft" else local.root() / "sft/best.safetensors"
        spec = dict(
            **settings,
            phase=phase,
            origin=digest(base),
            inputs={k: v.info for k, v in data.items()},
        )
        key = progress.initialize(folder, spec)
        if not (folder / "result.json").exists():
            decoder.restore(load_file(base))
            engine = Engine(
                decoder,
                local.settings,
                phase,
                data["train"],
                data["play"],
                referee=metrics.referee(data["play"]) if phase == "rl" else None,
            )
            result = runner.optimize(engine, data["validation"], score, folder, key, save_every=16)
            print(phase, result["score"], result["duels"], flush=True)
            del engine
            torch.cuda.empty_cache()
        holdout.stage(local, phase)
    print(lock(plan, args, create=True), flush=True)


@torch.no_grad()
def test_model(plan, args):
    selection = lock(plan, args)
    local = local_plan(plan, args)
    parent, _ = source(plan)
    decoder, data = initialize(plan, args, True)
    root = args.study / "test"
    record = {}
    for frame, group in data.items():
        score = metrics.Score(group.rows)
        record[frame] = {}
        names = ["pretrained", "placement"]
        if frame in ("local", "contacts_local"):
            names.extend(selection["alternatives"])
        for name in names:
            if name == "placement":
                holdout.restore_full(plan, decoder, parent["alternatives"][parent["recommended"]])
            elif name != "pretrained":
                holdout.restore_full(local, decoder, selection["alternatives"][name])
            values = group.predict(decoder, mode="base" if name == "pretrained" else "model")
            result, rows = score.summarize(*values, predictions=True)
            path = root / frame / (name + ".json")
            atomic_json(path, rows)
            record[frame][name] = dict(summary=result["summary"], predictions=digest(path))
            print(frame, name, result["summary"], flush=True)
    files = holdout.export_model(local, decoder, selection, args.adapter)
    atomic_json(
        root / "result.json",
        dict(
            selection=selection,
            inputs={k: v.info for k, v in data.items()},
            test=digest(args.questions / "test.json"),
            results=record,
            adapter=files,
        ),
    )
