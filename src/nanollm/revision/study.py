"""Four independent GPU phases, with a fixed SFT behavior policy for league histories."""

from __future__ import annotations

import json
import random
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors.torch import load_file

from atompile.curriculum import examples
from atompile.fetch import GB, digest
from atompile.tasks import seed
from nanollm.directions.study import source
from nanollm.posttrain import boundaries, holdout, progress, runner
from nanollm.posttrain.adapter import Readout, check_disjoint
from nanollm.posttrain.decoder import Decoder, load_head
from nanollm.posttrain.encode import ACTION_ID
from nanollm.posttrain.learn import Referee
from nanollm.posttrain.mix import Mix
from nanollm.posttrain.optimize import Engine
from nanollm.posttrain.text import Encoding

from . import episode, lesson
from . import questions as q
from .episode import State
from .questions import CONFIG, QUESTIONS, ROOT, STEPS, read, store_json

LOCK = ROOT / "locked.json"
PARENT = ROOT / "parent"


def local_plan(plan):
    args = SimpleNamespace(**{**vars(plan.args), "output": ROOT})
    if plan.args.output.resolve() == ROOT.resolve() or plan.name != "gpt-oss":
        raise ValueError("Use the selected placement experiment as the source")
    return replace(plan, args=args, settings=q.settings())


def identity(plan):
    record, checkpoint = source(plan)
    return dict(
        code=runner.fingerprint(),
        experiment={
            Path(file).name: digest(Path(file))
            for file in (__file__, q.__file__, lesson.__file__, episode.__file__)
        },
        settings=q.settings(),
        model=plan.name,
        revision=record["revision"],
        comparison=digest(plan.args.comparison),
        parent=digest(plan.root() / "locked.json"),
        checkpoint=digest(checkpoint),
        torch=str(torch.__version__),
    )


@torch.no_grad()
def rank_parents(plan):
    """Use the exact original placement cache. Test questions remain unopened."""
    _, checkpoint = source(plan)
    roles = ("train", "validation", "play")
    rows = {k: q.originals(k) for k in roles}
    if {r.id for r in rows["train"]} & {r.id for r in rows["play"]}:
        raise ValueError("Parent prompt repeated in league")
    datasets = plan.open([(q.original_path(k), "train" if k == "play" else k) for k in roles])
    decoder = plan.decoder(plan.load(), datasets)
    checks = boundaries.parity(decoder, datasets, all_batches=True)
    decoder.restore(load_file(checkpoint))
    receipt = dict(
        lineage=identity(plan),
        data={},
        rankings={},
        parity=store_json(PARENT / "parity.json", checks),
    )
    for key, ds in zip(roles, datasets, strict=True):
        if rows[key] != ds.rows:
            raise ValueError("Original placement inputs changed")
        data = Mix([ds], "cuda")
        picks = lesson.ranks(rows[key], *data.predict(decoder))
        values = {r["id"]: r["actions"] for r in picks}
        receipt["rankings"][key] = store_json(PARENT / (key + ".json"), values)
        receipt["data"][key] = digest(q.original_path(key))
        print(key, len(values), receipt["rankings"][key], flush=True)
    store_json(PARENT / "receipt.json", receipt)
    q.prepare_fit(q.settings())


def verify_inputs(plan):
    info = read(QUESTIONS / "fit.json")
    receipt = PARENT / "receipt.json"
    record = read(receipt)
    if (
        record["lineage"] != identity(plan)
        or record["parity"] != digest(PARENT / "parity.json")
        or info["config"] != digest(CONFIG)
        or info["parent"] != digest(receipt)
        or set(info["inputs"]) != {"train", "validation", "play"}
    ):
        raise ValueError("Changed ranking provenance")
    for key, r in info["inputs"].items():
        if (
            record["data"][key] != digest(q.original_path(key))
            or record["rankings"][key] != digest(PARENT / (key + ".json"))
            or digest(QUESTIONS / r["file"]) != r["sha256"]
        ):
            raise ValueError("Missing or changed revision inputs")
    return info


def split_files(league=False):
    result = {
        "train": [(QUESTIONS / "train.parquet", "train")],
        "validation": [(QUESTIONS / "validation.parquet", "validation")],
    }
    if league:
        result["play"] = [(QUESTIONS / f"play-{k}.parquet", "train") for k in STEPS]
    return result


def prepare(model, plan, path, codec):
    if plan.args.reserve_gb < 0:
        raise ValueError("Negative disk reserve")
    boundaries.prepare(
        model,
        plan.spec.depth,
        plan.budget,
        path,
        plan.args.cache,
        reserve=plan.args.reserve_gb * GB,
        codec=codec,
    )


def cache(plan):
    verify_inputs(plan)
    model = plan.load()
    codec = Encoding(plan.name)
    for files in split_files().values():
        for path, _ in files:
            prepare(model, plan, path, codec)


def intact(plan):
    """Attach a restorable readout and attention adapters without releasing the prefix."""
    model = plan.load()
    readout = Readout.load(plan.args.features / plan.name)
    if not torch.equal(model.projection.weight[readout.tokens.to("cuda")].cpu(), readout.base):
        raise ValueError("Output head and model do not match")
    decoder = Decoder(model, plan.spec, load_head(readout, 1.0, plan.origin), readout.tokens)
    return model, decoder


def draw(rows, scores, cfg):
    """Per-history inverse-CDF draws, independent of native GPU batch ordering."""
    if not torch.isfinite(scores).all():
        raise ValueError("Invalid sampling logits")
    choices = []
    temperature = cfg["trajectory"]["temperature"]
    if not 0 < temperature < 100:
        raise ValueError("Invalid temperature")
    raw = scores.detach().double().cpu() / temperature
    for ex, logits in zip(rows, raw, strict=True):
        u = random.Random(seed(f"{cfg['seed']}/sample/{ex.id}")).random()
        p = logits[[ACTION_ID[k] for k in ex.actions]].softmax(0)
        cdf = p.cumsum(0)
        j = min(int((cdf <= u).sum()), len(p) - 1)
        choices.append(
            dict(
                id=ex.id,
                code=ex.actions[j],
                uniform=u,
                lower=float(cdf[j - 1]) if j else 0.0,
                probability=float(p[j]),
            )
        )
    return choices


@torch.no_grad()
def collect_league(plan):
    verify_inputs(plan)
    local = local_plan(plan)
    holdout.stage(local, "sft")
    checkpoint = local.root() / "sft/best.safetensors"
    cfg = local.settings
    parents = q.pick_play(q.originals("play"), cfg)
    states = read(PARENT / "play.json")
    sequence = {ex.id: (states[ex.id][0],) for ex in parents}
    model, decoder = intact(plan)
    codec = Encoding(plan.name)
    steps = []
    for k in STEPS:
        path = QUESTIONS / f"play-{k}.parquet"
        rows = [State(ex, sequence[ex.id], q.visible(ex, cfg)).example() for ex in parents]
        sha = q.store_rows(path, rows)
        for adapter in decoder.adapters.values():
            adapter.B.zero_()
        prepare(model, plan, path, codec)
        datasets = plan.open([(path, "train")])
        checks = boundaries.parity(decoder, datasets, all_batches=True)
        parity = store_json(ROOT / f"league-parity-{k}.json", checks)
        item = dict(step=k, sha256=sha, rows=len(rows), parity=parity)
        if k < max(STEPS):
            decoder.restore(load_file(checkpoint))
            scores, _ = lesson.RevisionMix(datasets, "cuda").predict(decoder)
            choices = draw(rows, scores, cfg)
            item["draws"] = store_json(ROOT / f"league-draws-{k}.json", choices)
            for ex, move in zip(parents, choices, strict=True):
                sequence[ex.id] += (move["code"],)
        print("League", item, flush=True)
        steps.append(item)
    store_json(QUESTIONS / "play.json", dict(origin=digest(checkpoint), steps=steps, settings=cfg))
    verify_league(local)


def verify_league(local):
    recipe = read(QUESTIONS / "play.json")
    parents = q.pick_play(q.originals("play"), local.settings)
    ranking = read(PARENT / "play.json")
    codes = {ex.id: (ranking[ex.id][0],) for ex in parents}
    if (
        recipe["origin"] != digest(local.root() / "sft/best.safetensors")
        or recipe["settings"] != local.settings
    ):
        raise ValueError("Different sampling policy")
    for k, item in zip(STEPS, recipe["steps"], strict=True):
        path = QUESTIONS / f"play-{k}.parquet"
        if (
            item["step"] != k
            or item["rows"] != len(parents)
            or digest(path) != item["sha256"]
            or item["parity"] != digest(ROOT / f"league-parity-{k}.json")
        ):
            raise ValueError("League samples changed")
        rows = list(examples([path]))
        for ex, row in zip(parents, rows, strict=True):
            meta = json.loads(row.details)
            if (
                meta["parent"] != ex.id
                or tuple(meta["codes"]) != codes[ex.id]
                or meta["visible"] != q.visible(ex, local.settings)
            ):
                raise ValueError("Different behavior policy history")
        if k == max(STEPS):
            continue
        draws = ROOT / f"league-draws-{k}.json"
        if item["draws"] != digest(draws):
            raise ValueError("Changed league sampling record")
        for ex, row, action in zip(parents, rows, read(draws), strict=True):
            u = random.Random(seed(f"{local.settings['seed']}/sample/{row.id}")).random()
            if (
                action["id"] != row.id
                or action["code"] not in row.actions
                or u != action["uniform"]
                or not 0 <= action["lower"] <= u < action["lower"] + action["probability"] + 1e-14
                or not 0 < action["probability"] <= 1
            ):
                raise ValueError("Inconsistent league draw")
            codes[ex.id] += (action["code"],)


def recipe(plan, phase, inputs):
    local = local_plan(plan)
    info = identity(plan)
    return dict(
        **info,
        phase=phase,
        inputs=inputs,
        fit=digest(QUESTIONS / "fit.json"),
        origin=info["checkpoint"]
        if phase == "sft"
        else digest(local.root() / "sft/best.safetensors"),
        league=digest(QUESTIONS / "play.json") if phase == "rl" else None,
    )


def lock(plan, *, create=False):
    verify_inputs(plan)
    local = local_plan(plan)
    verify_league(local)
    records = {}
    curves = {}
    for phase in ("sft", "rl"):
        meta, curve = holdout.stage(local, phase)
        if meta != recipe(plan, phase, meta["inputs"]):
            raise ValueError("Changed revision study recipe")
        records[phase] = meta
        curves[phase] = curve
    if set(records["rl"]["inputs"]) != {"train", "validation", "play"} or records["sft"][
        "inputs"
    ] != {k: v for k, v in records["rl"]["inputs"].items() if k != "play"}:
        raise ValueError("Revision training inputs changed")
    recommended, choices = holdout.choose(curves["sft"], curves["rl"])
    result = dict(
        format=q.VERSION,
        model=plan.name,
        revision=records["sft"]["revision"],
        parent=records["sft"]["parent"],
        source=records["sft"]["origin"],
        training={p: digest(local.root() / p / "result.json") for p in records},
        selection=local.settings["selection"],
        recommended=recommended,
        alternatives=choices,
    )
    if create and not LOCK.exists():
        store_json(LOCK, result)
    if read(LOCK) != result:
        raise ValueError("Different selected checkpoint")
    return result


def fit(plan, phase):
    if LOCK.exists() or phase not in ("sft", "rl"):
        raise ValueError("Expected an unfinished revision experiment")
    verify_inputs(plan)
    local = local_plan(plan)
    _, base = source(plan)
    if phase == "rl":
        holdout.stage(local, "sft")
        verify_league(local)
        base = local.root() / "sft/best.safetensors"
    ds = {k: plan.open(v) for k, v in split_files(phase == "rl").items()}
    data = {k: lesson.RevisionMix(group, "cuda") for k, group in ds.items()}
    play = data.get("play")
    check_disjoint(data["train"], data["validation"], play)
    if play and {json.loads(r.details)["parent"] for r in data["train"].rows} & {
        json.loads(r.details)["parent"] for r in play.rows
    }:
        raise ValueError("Source prompt repeated between supervision and self-play")
    score = lesson.Score(data["validation"].rows, q.originals("validation"))
    referee = (
        Referee(play, lesson.games(play.rows, q.pick_play(q.originals("play"), local.settings)))
        if play
        else None
    )
    folder = local.root() / phase
    spec = recipe(plan, phase, {k: v.info for k, v in data.items()})
    key = progress.initialize(folder, spec)
    if not (folder / "result.json").exists():
        decoder = plan.decoder(plan.load(), ds["train"])
        checks = boundaries.parity(
            decoder, [d for group in ds.values() for d in group], all_batches=True
        )
        store_json(ROOT / f"{phase}-parity.json", checks)
        print(
            "Replayed",
            len(checks),
            "batches. Max error",
            max(v["relative_error"] for v in checks),
            flush=True,
        )
        decoder.restore(load_file(base))
        engine = Engine(decoder, local.settings, phase, data["train"], play, referee=referee)
        result = runner.optimize(engine, data["validation"], score, folder, key, save_every=12)
        print(phase, result["score"], result["duels"], flush=True)
    holdout.stage(local, phase)
    if phase == "rl":
        print(lock(plan, create=True), flush=True)
