"""Apply a mask only to the five mechanical losses, keeping all diagnosis gradients."""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors.torch import load_file

from atompile.fetch import digest
from nanollm.gears.tournament import fingerprint, save
from nanollm.posttrain import encode, optimize, progress
from nanollm.rival import league, program

from . import credit, head, study, supervised

MASK_DIGEST = "5a6fde7ba82cd11133ead792305e46958a22990848805c620e4208f8650f2991"


def masks():
    credit.sources()
    if digest(credit.MASKS) != MASK_DIGEST:
        raise ValueError("Expected the public selection of training decisions")
    record = league.restore(credit.MASKS)
    cfg = credit.settings()["train"]
    for k in credit.NAMES[:2]:
        keep = set(record[k])
        if record["protocol"] != credit.PIN or len(keep) != cfg["keep"] or not keep <= credit.ids():
            raise ValueError("Unexpected repair mask")
    return record


def original(root):
    folder = root / "supervised"
    supervised.chosen(folder)
    if digest(folder / "supervised.json") != credit.settings()["inputs"]["repair-supervised"]:
        raise ValueError("Changed reference trajectory")
    return json.loads((folder / "recipe.json").read_bytes())


def inputs(root, rivals, codec, record):
    # Regenerate the original prompts, validate the full cache and match every train ID.
    raw = original(root)
    data, parts = supervised.open_parts(root / "cache", rivals / "training", codec)
    if raw["cache"] != parts or {item[2] for item in data["train"]} != credit.ids():
        raise ValueError("Unpaired repair observations")
    labels = {}
    batches = {}
    for path, i, k in data["train"]:
        if path not in batches:
            batches[path] = load_labels(path)
        labels[k] = str(program.Edit(*batches[path][i]))
    if fingerprint(labels) != record["commands"]:
        raise ValueError("Cached commands differ from the physically executed actions")
    return data


def load_labels(path):
    from safetensors import safe_open

    with safe_open(path / "states.safetensors", framework="pt", device="cpu") as f:
        return f.get_tensor("labels").tolist()


def weighted(losses, chosen, scale):
    if (
        losses.ndim != 2
        or losses.shape != (len(chosen), head.N_FIELDS)
        or not 1 <= scale < math.inf
    ):
        raise ValueError("Expected one mask bit per decision")
    bits = losses.new_tensor(chosen)
    if bits.ndim != 1 or not ((bits == 0) | (bits == 1)).all():
        raise ValueError("Expected binary membership")
    return losses[:, 0].sum() + (losses[:, 1:].sum(1) * bits).sum() * scale


def advance(engine, rows, number, check, *, reader=supervised.read):
    editor = engine.decoder
    cfg = engine.cfg
    warm = min(cfg["warmup"], engine.total - 1)
    rate = optimize.schedule(number, engine.total, warm / engine.total)
    for group, name in zip(
        engine.optimizer.param_groups, ("attention_lr", "output_lr"), strict=True
    ):
        group["lr"] = rate * cfg[name]
    engine.optimizer.zero_grad(set_to_none=True)
    loss = tokens = kept = 0
    for micro in supervised.chunks(rows, cfg["microbatch"]):
        check()
        x, lengths, labels = reader(micro, editor.tokens.device)
        flags = [k in engine.keep for _, _, k in micro]
        cost = weighted(
            supervised.losses(editor.multi(x, lengths), labels), flags, engine.scale
        ) / (len(rows) * head.N_FIELDS)
        cost.backward()
        loss += float(cost.detach())
        tokens += int(lengths.sum())
        kept += sum(flags)
        del x, lengths, labels, cost
    norm = torch.nn.utils.clip_grad_norm_(editor.trained(), cfg["clip"], error_if_nonfinite=True)
    engine.optimizer.step()
    return dict(loss=loss, norm=float(norm), examples=len(rows), tokens=tokens, kept=kept)


def recipe(arm):
    if arm not in credit.NAMES[:2]:
        raise ValueError("Unknown comparison arm")
    return dict(
        arm=arm,
        masks=MASK_DIGEST,
        protocol=credit.PIN,
        source=study.identity([credit, head, supervised, progress, encode, optimize]),
        script=digest(Path(__file__)),
        reference=credit.settings()["inputs"]["repair-supervised"],
    )


def run(folder, engine, train, protocol, check, *, reader=supervised.read, interrupt=None):
    folder.mkdir(exist_ok=True, parents=True)
    stamp = progress.initialize(folder, protocol)

    def record(index, updates):
        row = supervised.record_epoch(folder, engine, index, updates, check, reader)
        if index:
            kept = sum(v["kept"] for v in updates)
            if kept != len(engine.keep):
                raise ValueError("Changed training budget")
            row["train"]["participating"] = kept
        return row

    if (folder / "latest.json").exists():
        history, updates, _ = progress.resume(engine, folder, stamp)
    else:
        history, updates = [record(0, [])], []
        progress.checkpoint(engine, folder, stamp, history, updates, [])
    for e in range(len(history) - 1, len(engine.steps)):
        for j in range(len(updates), len(engine.steps[e])):
            number = sum(map(len, engine.steps[:e])) + j
            micro = [train[i] for i in engine.steps[e][j]]
            updates.append(advance(engine, micro, number, check, reader=reader))
            if len(updates) % 12 == 0 or interrupt == number + 1:
                progress.checkpoint(engine, folder, stamp, history, updates, [])
                print(protocol["arm"], "update", number + 1, flush=True)
                if interrupt == number + 1:
                    return None
        history.append(record(e + 1, updates))
        updates = []
        progress.checkpoint(engine, folder, stamp, history, updates, [])
    result = dict(
        recipe=stamp,
        epochs=history,
        protocol=protocol,
        updates=engine.total,
        adapter=history[-1]["sha256"],
    )
    save(folder / "fit.json", result)
    return result


def fit(root, out, arm, net, codec, data, record, check):
    cfg = study.settings()["supervise"]
    torch.manual_seed(cfg["seed"])
    editor = head.build(net, codec, head.Tuning(**study.settings()["tuning"]))
    # Identical initialization plus the original training order and optimizer.
    editor.restore(load_file(root / "supervised/epoch-0.safetensors"))
    steps = supervised.order(len(data["train"]), cfg)
    if fingerprint(steps) != original(root)["order"]:
        raise ValueError("Different teaching order")
    keep = set(record[arm])
    engine = SimpleNamespace(
        decoder=editor,
        cfg=cfg,
        phase="sft",
        steps=steps,
        total=sum(map(len, steps)),
        optimizer=supervised.optimize_for(editor, cfg),
        keep=keep,
        scale=len(data["train"]) / len(keep),
        validation=data["validation"],
    )
    return run(out / arm, engine, data["train"], recipe(arm), check)


def chosen(root, out, arm):
    folder = out / arm
    original(root)
    spec = recipe(arm)
    doc = json.loads((folder / "fit.json").read_bytes())
    meta = json.loads((folder / "recipe.json").read_bytes())
    rows = doc["epochs"]
    cfg = credit.settings()["train"]
    orig = json.loads((root / "supervised/supervised.json").read_bytes())
    if (
        spec != meta
        or doc["protocol"] != spec
        or doc["recipe"] != digest(folder / "recipe.json")
        or len(rows) != len(orig["epochs"])
        or rows[0] != orig["epochs"][0]
        or doc["updates"] != orig["updates"]
        or rows[-1]["sha256"] != doc["adapter"]
    ):
        raise ValueError("Unexpected filtered model")
    for i, v in enumerate(rows):
        if v["epoch"] != i or v["sha256"] != digest(folder / f"epoch-{i}.safetensors"):
            raise ValueError("Changed filtered factors")
        if i and (
            v["train"]["participating"] != cfg["keep"]
            or any(
                v["train"][k] != orig["epochs"][i]["train"][k]
                for k in ("updates", "examples", "tokens")
            )
            or v["validation"]["examples"] != orig["epochs"][i]["validation"]["examples"]
        ):
            raise ValueError("Different examples seen")
    return folder / f"epoch-{len(rows) - 1}.safetensors"
