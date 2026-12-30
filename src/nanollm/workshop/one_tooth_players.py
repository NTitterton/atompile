"""Two layouts of One Tooth, both submitted before any test corrections are scored."""

from __future__ import annotations

import gzip
import json
import time
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch

from atompile import one_tooth_actions as decoder
from atompile.fetch import atomic_json, digest

from . import combination_players as probes
from . import one_tooth_audit as audit

f, g, b, p = audit.f, audit.g, audit.b, probes.p
PICKS = Path("reports/one-tooth-choices.json")
LOGITS = Path("reports/one-tooth-logits.json.gz")
LIMIT = 24_000_000


def source():
    return {
        **f.source(),
        **b.a.modules(audit, decoder, decoder.pc, p, probes),
        __name__: digest(Path(__file__)),
    }


def sealed(pins, seal):
    if len(pins) != 2 or len(set(pins)) != 2:
        raise ValueError("Expected two different sets of trained models")
    other, _ = probes.sealed("ranked", seal)
    saved = {}
    labels = digest(f.labels.TRAIN)
    teacher = f.labels.training(labels)[2]
    for mode, pin in zip(g.MODES, pins, strict=True):
        info = b.sweep.verify_file(f.REPORTS[mode], pin)
        run = info["run"]
        if (
            info["version"] != "one-tooth-fit-1"
            or info["audit"] != digest(Path(audit.__file__))
            or info["mode"] != mode
            or info["order"] != "ranked"
            or info["protocol"] != f.labels.PIN
            or info["training"] != labels
            or info["rows"] != f.labels.N
            or info["feedback"] != other["feedback"]
            or info["markers"] != other["markers"]
            or any(
                info[k] != run[k]
                for k in ("mode", "order", "protocol", "training", "feedback", "markers")
            )
            or run["source"] != f.source()
            or set(info["checks"]) != set(map(str, f.r.SEEDS))
            or set(run["seeds"]) != set(info["checks"])
            or any(
                h["steps"] != 1024 or h["max_mean_error"] > 1e-8 for h in info["checks"].values()
            )
            or run["prefix_plan"] != other["run"]["prefix_plan"]
            or run["prefix"] != other["run"]["prefix"]
        ):
            raise ValueError("Different models, plan or replay")
        saved[mode] = info
    if saved["plain"]["run"]["base"] != saved["guided"]["run"]["base"]:
        raise ValueError("Incompatible unmodified models")
    plan = dict(
        version="one-tooth-choices-1",
        protocol=f.labels.PIN,
        questions=decoder.N,
        order="ranked",
        observations=seal,
        models=dict(zip(g.MODES, pins, strict=True)),
        training=labels,
        neighbors=[int(teacher[b.nearest(item)]) for item in decoder.q.TEST],
        source=source(),
    )
    return saved, plan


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


def predict(models, output, ck, pins, seal, *, reserve, guard):
    saved, plan = sealed(pins, seal)
    if (
        len(models) != 2
        or any(k.is_symlink() for k in [*models, output])
        or len({k.resolve() for k in [*models, output]}) != 3
    ):
        raise ValueError("Need distinct real model and output folders")
    with ExitStack() as stack:
        stack.enter_context(p.league.lock(output, verify=False))
        if any(output.iterdir()):
            raise ValueError("Use a fresh output")
        p.cache.budget(output, reserve, 8_000_000)
        loaders = {}
        for mode, path in zip(g.MODES, models, strict=True):
            stack.enter_context(p.league.lock(path, verify=True))
            loaders[mode] = model_loader(path, saved[mode]["run"])
        codec, batch, context, _ = probes.prepare(saved["plain"], seal, ck, exhaustive=True)
        with p.blocks.Guard(mib=p.fit.CAP_MIB, reserve=p.fit.RESERVE, local=guard) as check:
            net = p.blocks.Weights(p.backbone.checkpoint("gpt-oss", ck))
            start = time.monotonic()
            states, note = p.enc.common.features(net, batch, context, check)
            result = {}
            for mode, loader in loaders.items():
                scores = p.play(net, codec, states, check, loader)
                result.update({mode + "/" + k: x for k, x in scores.items()})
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
        raise ValueError("Expected two full sets of float scores")
    return run, {k: x.numpy() for k, x in items.items()}


def decode(plan, raw):
    obs = b.observations("test", plan["observations"])
    blocked = b.t.excluded()
    picks, probs = decoder.decode(raw, obs, blocked, plan["neighbors"])
    # Check NumPy decisions against the PyTorch training decoder.
    estimates = np.stack([g.guess(row, blocked)[0] for row in obs])
    for mode in g.MODES:
        offsets = torch.from_numpy(g.prior(mode, estimates, 2))
        neutral = torch.tensor(raw[mode + "/base"], dtype=torch.float32)[:, :64]
        for key in decoder.a.DESIGNERS:
            name = mode + "/" + key
            score = torch.tensor(raw[name], dtype=torch.float32)[:, :64]
            if f.logits(score - neutral, offsets).argmax(1).tolist() != picks["actions"][name]:
                raise ValueError("Different decisions in the trainer and public decoder")
    return picks, probs, obs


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


def record(paths, ck, pins, seal, verify):
    if len(paths) != 2 or paths[0].resolve() == paths[1].resolve():
        raise ValueError("Supply separate readouts")
    saved, plan = sealed(pins, seal)
    _, _, context, _ = probes.prepare(saved["plain"], seal, ck)
    runs = [read_once(path, plan, context) for path in paths]
    data = probes.compare(runs)
    picks, _, _ = decode(plan, data)
    body = b.a.WRITE(data)
    if len(body) > LIMIT or PICKS.is_symlink() or LOGITS.is_symlink():
        raise ValueError("Oversized or invalid score path")
    if not verify:
        if PICKS.exists() or LOGITS.exists():
            raise ValueError("Use fresh output files")
        b.a.scan.write_once(LOGITS, gzip.compress(body, compresslevel=6, mtime=0), False)
    if load() != data:
        raise ValueError("Different archived logits")
    note = dict(**plan, runs=[x for x, _ in runs], payload=digest(LOGITS), picks=picks)
    p.league.ensure(PICKS, note, verify=verify)
    return digest(PICKS)


def locked(pin, seal):
    note = b.sweep.verify_file(PICKS, pin)
    _, plan = sealed([note["models"][k] for k in g.MODES], seal)
    if (
        len(note["runs"]) != 2
        or note["payload"] != digest(LOGITS)
        or any(note[k] != v or any(row[k] != v for row in note["runs"]) for k, v in plan.items())
    ):
        raise ValueError("Changed public commitments")
    first, second = [row["prefix"] for row in note["runs"]]
    picks, probs, obs = decode(plan, load())
    if (
        any(first[k] != second[k] for k in ("plan", "sha256", "torch", "cuda"))
        or first["plan"]["order"] != "ranked"
        or first["plan"]["mode"] != "test"
        or first["plan"]["feedback"] != seal
        or first["plan"]["columns"] != b.a.stamp(f.query.mapping(obs, "ranked").tolist())
        or note["runs"][0]["scores"] != note["runs"][1]["scores"]
        or picks != note["picks"]
    ):
        raise ValueError("Different scores, prompts or decoded decisions")
    return note, probs, obs
