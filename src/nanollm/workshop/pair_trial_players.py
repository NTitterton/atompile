"""Commit the one-trial policies using only test probes and training responses."""

from __future__ import annotations

import gzip
import json
import time
from pathlib import Path

import numpy as np
import torch

from atompile import pair_moves as decoder
from atompile.fetch import atomic_json, digest

from . import pair_trial_audit as audit

f, g, b, p = audit.f, audit.g, audit.b, audit.r
PICKS = Path("reports/pair-trial-choices.json")
LOGITS = Path("reports/pair-trial-logits.json.gz")
LIMIT = 22_000_000


def source():
    return {
        **f.source(),
        **b.a.modules(audit, decoder, decoder.a, p),
        __name__: digest(Path(__file__)),
    }


def sealed(pin):
    info = b.sweep.verify_file(f.REPORT, pin)
    run = info["run"]
    spec = f.labels.settings()
    tokens = b.sweep.verify_file(f.query.TOKENS, info["markers"])
    if (
        info["version"] != "pair-trial-fit-1"
        or info["audit"] != digest(Path(audit.__file__))
        or info["protocol"] != f.labels.PIN
        or info["training"] != digest(f.labels.TRAIN)
        or info["feedback"] != spec["feedback"]
        or info["rows"] != 1024
        or any(info[k] != run[k] for k in ("protocol", "training", "feedback", "markers"))
        or run["source"] != f.source()
        or run["prefix_plan"] != tokens["train"]
        or set(info["checks"]) != set(map(str, p.SEEDS))
        or set(run["seeds"]) != set(info["checks"])
        or any(h["steps"] != 1024 or h["max_mean_error"] > 1e-8 for h in info["checks"].values())
    ):
        raise ValueError("Different models, training or prefix")
    plan = dict(
        version="pair-trial-choices-1",
        protocol=f.labels.PIN,
        questions=decoder.N,
        observations=spec["observations"],
        models=pin,
        training=info["training"],
        markers=info["markers"],
        source=source(),
    )
    return run, plan


def model_loader(path, record):
    if (
        any(k.is_symlink() for k in path.iterdir())
        or f.fit.read(path / "fit.json") != record
        or digest(path / "base.safetensors") != record["base"]
    ):
        raise ValueError("Wrong model files")
    plan = f.fit.read(path / "plan.json")
    if any(record[k] != v for k, v in plan.items()):
        raise ValueError("Wrong training task")
    for s in f.r.SEEDS:
        f.confirm(path / str(s), record["seeds"][str(s)], s, plan, record["prefix"]["sha256"])
    return f.r.enc.common.factors(path, record)


@torch.no_grad()
def play(net, codec, states, check, loader):
    torch.manual_seed(p.SEEDS[0])
    player = f.Player(net, codec)
    scores = {}
    for name in decoder.PLAYERS:
        check(force=True)
        if name != "base":
            role, seed = name.split("-")
            player.use(loader(int(seed), role))
        z, _ = f.fit.score(net, player, states, check)
        if name != "base":
            z = z[:, f.N :] if name in decoder.a.TESTERS else z[:, : f.N]
        scores[name] = z.contiguous().cpu()
        print("submitted", name, len(z), flush=True)
    decoder.validate({k: v.numpy() for k, v in scores.items()}, decoder.N)
    return scores


def predict(models, output, ck, pin, *, reserve, guard):
    run, plan = sealed(pin)
    if models.is_symlink() or output.is_symlink() or models.resolve() == output.resolve():
        raise ValueError("Distinct real folders required")
    with p.league.lock(models, verify=True), p.league.lock(output, verify=False):
        if any(output.iterdir()):
            raise ValueError("Expected fresh prediction directory")
        p.cache.budget(output, reserve, 12_000_000)
        loader = model_loader(models, run)
        codec, batch, context = f.query.checked("test", plan["markers"], ck)
        with p.blocks.Guard(mib=p.fit.CAP_MIB, reserve=p.fit.RESERVE, local=guard) as check:
            net = p.blocks.Weights(p.backbone.checkpoint("gpt-oss", ck))
            start = time.monotonic()
            states, note = p.enc.common.features(net, batch, context, check)
            result = play(net, codec, states, check, loader)
            resources = p.blocks.stats()
            duration = time.monotonic() - start
        out = output / "scores.safetensors"
        p.save(result, out)
        atomic_json(
            output / "run.json",
            dict(**plan, prefix=note, scores=digest(out), resources=resources, seconds=duration),
        )


def read_once(path, plan, context):
    with p.league.lock(path, verify=True):
        if path.is_symlink() or any(k.is_symlink() for k in path.iterdir()):
            raise ValueError("Unexpected symbolic links")
        run = p.fit.read(path / "run.json")
        src = path / "scores.safetensors"
        if (
            any(run[k] != v for k, v in plan.items())
            or run["prefix"]["plan"] != context
            or digest(src) != run["scores"]
        ):
            raise ValueError("Changed predictions")
        items = p.fit.fit.reader(src)
    if set(items) != set(decoder.PLAYERS) or any(v.dtype != torch.float32 for v in items.values()):
        raise ValueError("Expected all players in float precision")
    return run, {k: x.numpy() for k, x in items.items()}


def decode(plan, values, path):
    """The training lookup stores only the 1,024 training rows."""
    probes = f.labels.feedback("test")
    actual = f.labels.training(path, plan["training"])
    blocked = b.t.excluded()
    lib = f.labels.library(actual, f.labels.feedback("train"), blocked)
    picks, probs = decoder.decode(values, probes, blocked, lib)
    menus = audit.decoder(probes)
    prior = g.prior(np.stack([z.max(1) for z, _ in menus]), 2)
    neutral = torch.tensor(values["base"][:, : f.N])
    for key in decoder.a.DESIGNERS:
        delta = torch.tensor(values[key][:, : f.N]) - neutral
        z = f.logits(delta, torch.from_numpy(prior)).numpy()
        if audit.actions(z, menus).tolist() != picks["actions"][key]:
            raise ValueError("Training decoder disagrees")
    return picks, probs, probes


def load():
    if LOGITS.is_symlink() or not LOGITS.is_file() or LOGITS.stat().st_size > LIMIT:
        raise ValueError("Invalid score file")
    with gzip.open(LOGITS, "rb") as src:
        raw = src.read(LIMIT + 1)
    if len(raw) > LIMIT:
        raise ValueError("Too many scores")
    data = json.loads(raw)
    if b.a.WRITE(data) != raw:
        raise ValueError("Unexpected score format")
    return data


def record(paths, ck, pin, labels, verify):
    if len(paths) != 2 or paths[0].resolve() == paths[1].resolve():
        raise ValueError("Need two independent submissions")
    _, plan = sealed(pin)
    _, _, context = f.query.checked("test", plan["markers"], ck)
    runs = [read_once(path, plan, context) for path in paths]
    (first, x), (second, y) = runs
    data = decoder.pack(x)
    if (
        any(first["prefix"][k] != second["prefix"][k] for k in ("plan", "sha256", "torch", "cuda"))
        or decoder.pack(y) != data
        or first["scores"] != second["scores"]
    ):
        raise ValueError("Different scores or prefixes")
    picks, _, _ = decode(plan, x, labels)
    body = b.a.WRITE(data)
    if len(body) > LIMIT or PICKS.is_symlink() or LOGITS.is_symlink():
        raise ValueError("Unexpected score destination")
    if not verify:
        if PICKS.exists() or LOGITS.exists():
            raise ValueError("Use a fresh directory")
        b.a.scan.write_once(LOGITS, gzip.compress(body, compresslevel=6, mtime=0), False)
    if load() != data:
        raise ValueError("Different archived scores")
    note = dict(**plan, runs=[first, second], payload=digest(LOGITS), picks=picks)
    p.league.ensure(PICKS, note, verify=verify)
    return digest(PICKS)


def locked(pin, labels):
    note = b.sweep.verify_file(PICKS, pin)
    _, plan = sealed(note["models"])
    if (
        len(note["runs"]) != 2
        or note["payload"] != digest(LOGITS)
        or any(note[k] != v or any(row[k] != v for row in note["runs"]) for k, v in plan.items())
    ):
        raise ValueError("Different submissions")
    first, second = [row["prefix"] for row in note["runs"]]
    context = b.sweep.verify_file(f.query.TOKENS, plan["markers"])["test"]
    picks, probs, probes = decode(plan, decoder.unpack(load()), labels)
    if (
        any(first[k] != second[k] for k in ("plan", "sha256", "torch", "cuda"))
        or first["plan"] != context
        or context["feedback"] != plan["observations"]
        or note["runs"][0]["scores"] != note["runs"][1]["scores"]
        or picks != note["picks"]
    ):
        raise ValueError("Different scores, prompts or decisions")
    return note, probs, probes
