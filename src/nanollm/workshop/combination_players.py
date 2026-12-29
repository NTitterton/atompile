"""Predict from the two-phase probe records. No response table enters this process."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch

from atompile import combination_actions as plays
from atompile.fetch import atomic_json, digest

from . import combination_fit as f
from . import pattern_players as p

b, q, enc = f.b, plays.q, f.enc
PICKS = {key: Path(f"reports/combination-choices-{key}.json") for key in q.ORDERS}
LOGITS = {key: Path(f"reports/combination-logits-{key}.json.gz") for key in q.ORDERS}


def source():
    return {
        **p.source(),
        **f.source(),
        **b.a.modules(p, plays, f),
        __name__: digest(Path(__file__)),
    }


def sealed(order, observations):
    if order not in q.ORDERS:
        raise ValueError("Unknown answer layout")
    book = b.sweep.verify_file(b.OBS, observations)
    if (
        set(book["frozen"]) != set(q.ORDERS)
        or book["plan"] != digest(b.PLAN)
        or book["raw"] != digest(b.PROBES)
        or book["source"] != b.source()
        or len(book["controls"]) != plays.N
    ):
        raise ValueError("Missing observations or uncommitted model")
    for key, pin in book["frozen"].items():
        if digest(f.OUTPUT[key]) != pin:
            raise ValueError("Changed a model after seeing the probes")
    history = b.sweep.verify_file(f.OUTPUT[order], book["frozen"][order])
    run = history["run"]
    fixed = b.settings()["lineage"]
    if (
        history["version"] != "combination-fit-1"
        or history["order"] != order
        or history["study"] != b.PIN
        or history["audit"] != digest(Path(f.audit.__file__))
        or history["protocol"] != b.a.PIN
        or history["ledger"] != b.sweep.LEDGER
        or history["training"] != fixed["training"]
        or history["teacher"] != fixed["targets"]
        or history["feedback"] != digest(b.REPORT)
        or history["markers"] != digest(f.query.TOKENS)
        or any(
            run[k] != history[k]
            for k in (
                "feedback",
                "markers",
                "order",
                "protocol",
                "ledger",
                "study",
                "training",
                "teacher",
            )
        )
        or run["source"] != f.source()
        or set(run["seeds"]) != set(map(str, p.r.SEEDS))
        or history["rows"] != 1024
        or sum(v["steps"] for v in history["checks"].values()) != 3072
        or run["prefix_plan"] != b.sweep.verify_file(f.query.TOKENS, history["markers"])[order]
    ):
        raise ValueError("Inconsistent training receipt")
    plan = dict(
        version="combination-choices-1",
        order=order,
        study=b.PIN,
        observations=observations,
        inputs=book["plan"],
        models=book["frozen"],
        questions=plays.N,
        source=source(),
    )
    return history, plan


def prepare(training, seal, ck, exhaustive=False):
    order = training["order"]
    codec, batch, context, columns = f.query.prepare("test", order, seal, ck, exhaustive=exhaustive)
    original = training["run"]["prefix_plan"]
    if (
        len(batch.ids) != plays.N
        or context["mode"] != "test"
        or original["mode"] != "train"
        or set(context) != set(original)
        or any(
            context[k] != original[k]
            for k in context
            if k not in ("feedback", "mode", "columns", "tokens")
        )
        or any(
            context["tokens"][k] != original["tokens"][k]
            for k in ("offsets", "suffix", "vocabulary", "width")
        )
        or context["feedback"] != seal
        or original["feedback"] != training["feedback"]
    ):
        raise ValueError("Mismatched prompts, markers or tokenizer")
    return codec, batch, context, columns


def predict(models, output, ck, order, seal, *, reserve, guard):
    history, plan = sealed(order, seal)
    run = history["run"]
    if models.is_symlink() or output.is_symlink() or models.resolve() == output.resolve():
        raise ValueError("Require two separate real directories")
    with p.league.lock(models, verify=True), p.league.lock(output, verify=False):
        if any(output.iterdir()) or f.fit.read(models / "fit.json") != run:
            raise ValueError("Use the original weights and a fresh output directory")
        p.cache.budget(output, reserve, 4_000_000)
        trainer = f.fit.read(models / "plan.json")
        if any(run[k] != v for k, v in trainer.items()):
            raise ValueError("Mismatched training plan")
        for seed in p.r.SEEDS:
            f.confirm(
                models / str(seed), run["seeds"][str(seed)], seed, trainer, run["prefix"]["sha256"]
            )
        loader = enc.common.factors(models, run)
        codec, batch, context, _ = prepare(history, seal, ck, exhaustive=True)
        with p.blocks.Guard(mib=p.fit.CAP_MIB, reserve=p.fit.RESERVE, local=guard) as check:
            net = p.blocks.Weights(p.backbone.checkpoint("gpt-oss", ck))
            start = time.monotonic()
            states, info = enc.common.features(net, batch, context, check)
            raw = p.play(net, codec, states, check, loader)
            resources = p.blocks.stats()
            duration = time.monotonic() - start
        target = output / "scores.safetensors"
        p.save(raw, target)
        atomic_json(
            output / "run.json",
            dict(**plan, prefix=info, scores=digest(target), resources=resources, seconds=duration),
        )


def read_once(folder, plan, context):
    with p.league.lock(folder, verify=True):
        if folder.is_symlink() or any(k.is_symlink() for k in folder.iterdir()):
            raise ValueError("Unexpected linked files")
        saved = p.fit.read(folder / "run.json")
        target = folder / "scores.safetensors"
        if (
            any(saved[k] != v for k, v in plan.items())
            or saved["prefix"]["plan"] != context
            or saved["scores"] != digest(target)
        ):
            raise ValueError("Changed inference input or scores")
        data = p.fit.fit.reader(target)
    if set(data) != set(plays.p.PLAYERS) or any(t.dtype != torch.float32 for t in data.values()):
        raise ValueError("Missing players or incompatible precision")
    return saved, {k: v.numpy() for k, v in data.items()}


def compare(runs):
    (first, x), (second, y) = runs
    if (
        any(first["prefix"][k] != second["prefix"][k] for k in ("plan", "sha256", "torch", "cuda"))
        or set(x) != set(y)
        or any(
            x[k].shape != y[k].shape or x[k].dtype != y[k].dtype or x[k].tobytes() != y[k].tobytes()
            for k in x
        )
    ):
        raise ValueError("The independent runs did not reproduce")
    return {k: v.tolist() for k, v in x.items()}


def verify_scores(raw, probes, order, columns):
    # Independently compare the CPU scatter (decoder) with the rule used by training.
    z = plays.physical(raw, probes, order)
    for key, got in z.items():
        x = plays.p.values(key, raw[key], len(probes))
        if key in plays.a.TESTERS:
            back = x
        else:
            prior = x[:, :64].reshape(-1, 16, 4)
            physical = np.take_along_axis(prior, columns, axis=2).reshape(-1, 64)
            back = np.column_stack((physical, x[:, 64:]))
        if not np.array_equal(got, back):
            raise ValueError("Different physical cut order")
    return plays.p.decode(z, len(probes))[0]


def proposals(folders, ck, order, seal):
    if len(set(path.resolve() for path in folders)) != 2 or len(folders) != 2:
        raise ValueError("Need two separate forward passes")
    history, plan = sealed(order, seal)
    _, _, context, columns = prepare(history, seal, ck)
    runs = [read_once(folder, plan, context) for folder in folders]
    data = compare(runs)
    probes = b.observations("test", seal)
    picks = verify_scores(data, probes, order, columns)
    note = dict(**plan, payload=b.a.stamp(data), runs=[x for x, _ in runs], picks=picks)
    return note, data


def record(folders, ck, order, seal, verify):
    note, data = proposals(folders, ck, order, seal)
    p.record(note, data, verify, picks=PICKS[order], logits=LOGITS[order])
    return digest(PICKS[order])


def locked(order, pin, seal):
    _, expected = sealed(order, seal)
    note = b.sweep.verify_file(PICKS[order], pin)
    raw = p.read_logits(LOGITS[order])
    if (
        any(note[k] != v for k, v in expected.items())
        or note["payload"] != b.a.stamp(raw)
        or len(note["runs"]) != 2
        or any(run[k] != v for run in note["runs"] for k, v in expected.items())
    ):
        raise ValueError("Changed score archive or order")
    first, second = (run["prefix"] for run in note["runs"])
    probes = b.observations("test", seal)
    columns = f.query.mapping(probes, order)
    if (
        any(first[k] != second[k] for k in ("plan", "sha256", "torch", "cuda"))
        or first["plan"]["columns"] != b.a.stamp(columns.tolist())
        or first["plan"]["feedback"] != seal
        or first["plan"]["order"] != order
        or first["plan"]["mode"] != "test"
        or verify_scores(raw, probes, order, columns) != note["picks"]
    ):
        raise ValueError("Changed paired inference or submitted actions")
    return note, raw
