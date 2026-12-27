"""Conditional behavior cloning for six autoregressive, physically graded fields."""

from __future__ import annotations

import json
import math
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from safetensors import safe_open
from torch.nn import functional as F

from atompile.fetch import digest
from nanollm.gears.tournament import fingerprint, save
from nanollm.posttrain import optimize, progress, text
from nanollm.rival import game, program

from . import cache, examples, head, study

HERE = Path(__file__)


def open_parts(root, training, codec):
    sets = {"train": [], "validation": []}
    stamps = {}
    for seed, arm in examples.units():
        for index, entry in enumerate(cache.unit(root, training, codec, seed, arm)):
            data = entry["origin"]
            split = data["group"]["split"]
            path = cache.file_for(root, seed, arm, index)
            stamps[path.relative_to(root).as_posix()] = digest(path / "receipt.json")
            sets[split].extend((path, i, key) for i, key in enumerate(data["ids"]))
    for split, items in sets.items():
        expected = (
            len(study.settings()["examples"][split])
            * 4
            * game.settings()["training"]["rounds"]
            * len(game.openings())
        )
        if len(items) != expected or len({key for _, _, key in items}) != expected:
            raise ValueError("Repeated or incomplete dataset")
    if {v[2] for v in sets["train"]}.intersection(v[2] for v in sets["validation"]):
        raise ValueError("Leaking trajectory group")
    return sets, stamps


def read(items, device):
    # Materialize only these rows, then release the memory maps.
    sources = {}
    for i, (path, index, _) in enumerate(items):
        sources.setdefault(path, []).append((i, index))
    lengths = torch.empty(len(items), dtype=torch.long)
    labels = torch.empty((len(items), head.N_FIELDS), dtype=torch.long)
    x = torch.zeros(
        len(items), study.settings()["examples"]["length_limit"], 2880, dtype=torch.bfloat16
    )
    for path, rows in sources.items():
        with safe_open(path / "states.safetensors", framework="pt", device="cpu") as src:
            source = src.get_tensor("hidden")
            counts = src.get_tensor("lengths")
            answer = src.get_tensor("labels")
            for i, j in rows:
                lengths[i] = counts[j]
                labels[i] = answer[j]
                x[i, : int(lengths[i])].copy_(source[j, : int(lengths[i])])
            del source, counts, answer
    width = math.ceil(int(lengths.max()) / 16) * 16
    return x[:, :width].contiguous().to(device), lengths.to(device), labels.to(device)


def losses(logits, labels):
    if logits.ndim != 3 or logits.shape[1:] != (6, 61) or labels.shape != logits.shape[:2]:
        raise ValueError("Expected a conditional distribution for each field")
    loss = F.cross_entropy(logits.transpose(1, 2), labels, reduction="none")
    if not torch.isfinite(loss).all():
        raise ValueError("Invalid label or prediction")
    return loss


def chunks(seq, n):
    return [seq[i : i + n] for i in range(0, len(seq), n)]


def order(n, settings):
    def permutation(epoch):
        rng = np.random.default_rng([settings["seed"], epoch])
        return chunks(rng.permutation(n).tolist(), settings["batch"])

    return [permutation(i) for i in range(settings["epochs"])]


def optimize_for(editor, cfg):
    return optimize.optimizer_for(
        editor, dict(lr=cfg["attention_lr"], head_lr=cfg["output_lr"], decay=cfg["decay"])
    )


def advance(engine, rows, number, check, *, reader=read):
    editor = engine.decoder
    cfg = engine.cfg
    warmup = min(cfg["warmup"], max(0, engine.total - 1))
    rate = optimize.schedule(number, engine.total, warmup / engine.total)
    for group, name in zip(
        engine.optimizer.param_groups, ("attention_lr", "output_lr"), strict=True
    ):
        group["lr"] = rate * cfg[name]
    engine.optimizer.zero_grad(set_to_none=True)
    tokens = 0
    avg = 0.0
    for micro in chunks(rows, cfg["microbatch"]):
        check()
        x, lengths, labels = reader(micro, editor.tokens.device)
        cost = losses(editor.multi(x, lengths), labels).sum() / (len(rows) * head.N_FIELDS)
        cost.backward()
        avg += float(cost.detach())
        tokens += int(lengths.sum())
        del x, lengths, labels, cost
    norm = torch.nn.utils.clip_grad_norm_(editor.trained(), cfg["clip"], error_if_nonfinite=True)
    engine.optimizer.step()
    return dict(loss=avg, norm=float(norm), examples=len(rows), tokens=tokens)


@torch.no_grad()
def evaluate(model, data, cfg, check, *, reader=read):
    hit = torch.zeros(head.N_FIELDS, dtype=torch.long)
    complete = tokens = 0
    sums = torch.zeros(head.N_FIELDS, dtype=torch.float64)
    for micro in chunks(data, cfg["microbatch"]):
        check()
        x, lengths, targets = reader(micro, model.tokens.device)
        logits = model.multi(x, lengths)
        sums += losses(logits, targets).double().sum(0).cpu()
        right = (logits.argmax(-1) == targets).cpu()
        hit += right.sum(0)
        complete += int(right.all(1).sum())
        tokens += int(lengths.sum())
    return dict(
        examples=len(data),
        tokens=tokens,
        nll=float(sums.mean() / len(data)),
        fields={
            k: dict(correct=int(a), nll=float(b / len(data)))
            for k, a, b in zip(program.FIELDS, hit, sums, strict=True)
        },
        complete=complete,
    )


def record_epoch(folder, engine, epoch, updates, check, reader):
    validation = evaluate(engine.decoder, engine.validation, engine.cfg, check, reader=reader)
    path = folder / f"epoch-{epoch}.safetensors"
    engine.decoder.checkpoint(path)
    train = None
    if updates:
        n = sum(v["examples"] for v in updates)
        train = dict(
            updates=len(updates),
            examples=n,
            tokens=sum(v["tokens"] for v in updates),
            mean_loss=sum(v["examples"] * v["loss"] for v in updates) / n,
            max_gradient=max(v["norm"] for v in updates),
        )
    print(
        epoch, "train", train, "validation", validation["nll"], validation["complete"], flush=True
    )
    return dict(epoch=epoch, train=train, validation=validation, sha256=digest(path))


def best(history):
    if len(history) <= 1:
        raise ValueError("No trained checkpoint")
    return min(history[1:], key=lambda v: (v["validation"]["nll"], v["epoch"]))


def train(folder, editor, cfg, sets, stamps, check, *, reader=read, rehearsal=False):
    folder.mkdir(parents=True, exist_ok=True)
    steps = order(len(sets["train"]), cfg)
    engine = SimpleNamespace(
        decoder=editor,
        cfg=cfg,
        steps=steps,
        phase="sft",
        total=sum(map(len, steps)),
        validation=sets["validation"],
        optimizer=optimize_for(editor, cfg),
    )
    recipe = dict(
        cache=stamps,
        source=study.identity([cache, head, optimize, progress, text]),
        script=digest(HERE),
        config=cfg,
        spec=asdict(editor.spec),
        torch=str(torch.__version__),
        classes=editor.tokens.tolist(),
        parameters=sum(p.numel() for p in editor.trained()),
        rehearsal=rehearsal,
        order=fingerprint(steps),
    )
    seal = progress.initialize(folder, recipe)
    if (folder / "latest.json").exists():
        history, updates, _ = progress.resume(engine, folder, seal)
        print("Resumed", len(history) - 1, len(updates), flush=True)
    else:
        updates = []
        history = [record_epoch(folder, engine, 0, [], check, reader)]
        progress.checkpoint(engine, folder, seal, history, updates, [])
    for epoch in range(len(history) - 1, len(steps)):
        batch = steps[epoch]
        for j in range(len(updates), len(batch)):
            rows = [sets["train"][i] for i in batch[j]]
            number = sum(map(len, steps[:epoch])) + j
            updates.append(advance(engine, rows, number, check, reader=reader))
            if len(updates) % 12 == 0:
                print("Step", number + 1, "of", engine.total, flush=True)
                progress.checkpoint(engine, folder, seal, history, updates, [])
        history.append(record_epoch(folder, engine, epoch + 1, updates, check, reader))
        updates = []
        progress.checkpoint(engine, folder, seal, history, updates, [])
    result = dict(
        recipe=seal,
        selected=best(history),
        epochs=history,
        parameters=recipe["parameters"],
        updates=engine.total,
        protocol=study.PIN,
        rehearsal=rehearsal,
    )
    save(folder / "supervised.json", result)
    return result


def chosen(folder):
    path = folder / "supervised.json"
    metrics = json.loads(path.read_bytes())
    meta = json.loads((folder / "recipe.json").read_bytes())
    if (
        metrics["recipe"] != digest(folder / "recipe.json")
        or metrics["protocol"] != study.PIN
        or metrics["rehearsal"]
        or meta["rehearsal"]
        or meta["config"] != study.settings()["supervise"]
        or meta["script"] != digest(HERE)
        or meta["source"] != study.identity([cache, head, optimize, progress, text])
        or len(metrics["epochs"]) != study.settings()["supervise"]["epochs"] + 1
        or metrics["selected"] != best(metrics["epochs"])
    ):
        raise ValueError("Unexpected supervised run")
    for row in metrics["epochs"]:
        if digest(folder / f"epoch-{row['epoch']}.safetensors") != row["sha256"]:
            raise ValueError("Wrong saved factors")
    return folder / f"epoch-{metrics['selected']['epoch']}.safetensors"
