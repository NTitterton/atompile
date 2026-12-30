"""Run both sets of adapters against the same observations, before grading."""

from __future__ import annotations

import time
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch

from atompile import feedback_moves as moves
from atompile.fetch import atomic_json, digest

from . import feedback_audit as audit
from . import feedback_inputs as inputs
from . import pair_trial_players as old

r, fit, f, b = old.p, old.f.fit, old.f, old.b
q, grid = inputs.q, inputs.m
PICKS = Path("reports/load-feedback-choices.json")
LIMIT = 35_000_000


def source():
    return {
        **audit.driver.source(),
        **inputs.source(),
        **b.a.modules(audit, old, old.audit, inputs, moves, moves.old, moves.a),
        __name__: digest(Path(__file__)),
    }


def sealed(pin, tokens):
    cfg = grid.settings()
    original = cfg["prior"]["fit"]
    first, _ = old.sealed(original)
    info = b.sweep.verify_file(audit.driver.REPORT, pin)
    run = info["run"]
    audit.matching(run)
    prompts = b.sweep.verify_file(inputs.TOKENS, tokens)
    if (
        info["version"] != "load-feedback-fit-1"
        or info["audit"] != digest(Path(audit.__file__))
        or info["objectives"] != digest(Path(old.audit.__file__))
        or info["rows"] != 1024
        or run["training"] != cfg["prior"]["training"]
        or run["prefix_plan"] != b.sweep.verify_file(q.TOKENS, info["markers"])
        or any(
            info[k] != run[k] for k in ("protocol", "original", "training", "feedback", "markers")
        )
        or set(info["checks"]) != set(map(str, r.SEEDS))
        or any(h["steps"] != 1024 or h["max_mean_error"] > 1e-8 for h in info["checks"].values())
        or set(prompts) != set(moves.VIEWS)
        or any(
            z["feedback"] != digest(inputs.REPORT)
            or z["mode"] != "test"
            or z["tokens"]["rows"] != moves.N
            or z["protocol"] != grid.PIN
            or z["informed"] != (k == "informed")
            for k, z in prompts.items()
        )
    ):
        raise ValueError("Changed training run or decision inputs")
    plan = dict(
        version="load-feedback-choices-1",
        protocol=grid.PIN,
        placements=q.PLAN,
        questions=moves.N,
        training=info["training"],
        observations=digest(inputs.REPORT),
        tokens=tokens,
        original=original,
        models=pin,
        source=source(),
    )
    return dict(plain=first, informed=run), plan, prompts


@torch.no_grad()
def play(net, codec, states, check, loaders, prompt):
    """Share the frozen reference for exactly these 960 inputs."""
    torch.manual_seed(r.SEEDS[0])
    if set(loaders) != set(moves.VIEWS) or len(states) != moves.N:
        raise ValueError("Need both sets of players and the full grid")
    model = f.Player(net, codec)
    result = {}
    for weight in moves.VIEWS:
        for name in moves.old.PLAYERS:
            if name == "base":
                if weight == moves.VIEWS[1]:
                    continue
                label = "base"
            else:
                role, seed = name.split("-")
                model.use(loaders[weight](int(seed), role))
                label = moves.key(weight, prompt, name)
            check(force=True)
            z, _ = fit.score(net, model, states, check)
            if name != "base":
                z = z[:, f.N :] if name in moves.a.TESTERS else z[:, : f.N]
            result[label] = z.contiguous().cpu()
            print("scored", prompt, label, len(z), flush=True)
    moves.signature({k: x.numpy() for k, x in result.items()}, prompt)
    return result


def predict(models, output, ck, pin, tokens, prompt, *, reserve, guard):
    records, plan, prompts = sealed(pin, tokens)
    folders = [*models.values(), output]
    if (
        set(models) != set(moves.VIEWS)
        or prompt not in moves.VIEWS
        or any(p.is_symlink() for p in folders)
        or len(set(p.resolve() for p in folders)) != 3
        or any(p.resolve() in k.resolve().parents for p in folders for k in folders)
    ):
        raise ValueError("Need three distinct real folders")
    with ExitStack() as locks:
        loaders = {}
        for weight, p in models.items():
            locks.enter_context(r.league.lock(p, verify=True))
            loaders[weight] = old.model_loader(p, records[weight])
        locks.enter_context(r.league.lock(output, verify=False))
        if any(output.iterdir()):
            raise ValueError("Use an empty output directory")
        r.cache.budget(output, reserve, LIMIT)
        rows = inputs.observations(plan["observations"])
        codec, batch, context = inputs.context(ck, rows, plan["observations"], prompt)
        if context != prompts[prompt]:
            raise ValueError("Different test prompts")
        with r.blocks.Guard(mib=fit.CAP_MIB, reserve=fit.RESERVE, local=guard) as check:
            start = time.monotonic()
            net = r.blocks.Weights(r.backbone.checkpoint("gpt-oss", ck))
            hidden, note = q.extract(net, batch, context, check)
            states = fit.States(hidden.cuda(), batch.lengths.cuda())
            outputs = play(net, codec, states, check, loaders, prompt)
            seconds = time.monotonic() - start
            resources = r.blocks.stats()
        file = output / "scores.safetensors"
        r.save(outputs, file)
        atomic_json(
            output / "run.json",
            dict(
                plan=plan,
                prompt=prompt,
                prefix=note,
                scores=digest(file),
                seconds=seconds,
                resources=resources,
            ),
        )


def validate_runs(runs, plan, prompts):
    if set(runs) != set(moves.VIEWS):
        raise ValueError("Incomplete presentations")
    for key, pair in runs.items():
        if len(pair) != 2:
            raise ValueError("Expected two runs per presentation")
        a, d = pair
        if (
            any(
                item["plan"] != plan
                or item["prompt"] != key
                or item["prefix"]["plan"] != prompts[key]
                for item in pair
            )
            or any(a["prefix"][k] != d["prefix"][k] for k in ("sha256", "torch", "cuda"))
            or a["scores"] != d["scores"]
        ):
            raise ValueError("Changed prompts, prefix or outputs")
    left, right = [runs[k][0]["prefix"] for k in moves.VIEWS]
    if (
        left["sha256"] == right["sha256"]
        or left["cuda"] != right["cuda"]
        or left["torch"] != right["torch"]
    ):
        raise ValueError("Duplicated treatment or changed numerical stack")


def load(root, prompt):
    path = root / prompt
    file = path / "scores.safetensors"
    with r.league.lock(path, verify=True):
        if (
            root.is_symlink()
            or path.is_symlink()
            or any(x.is_symlink() for x in path.iterdir())
            or not file.is_file()
            or file.stat().st_size > LIMIT
        ):
            raise ValueError("Unexpected score folder")
        info = fit.read(path / "run.json")
        if info["prompt"] != prompt or info["scores"] != digest(file):
            raise ValueError("Different scores or presentation")
        data = {k: v.numpy() for k, v in fit.fit.reader(file).items()}
    moves.signature(data, prompt)
    return info, data


def training(path, pin):
    blocked = b.t.excluded()
    actual = f.labels.training(path, pin)
    return blocked, f.labels.library(actual, f.labels.feedback("train"), blocked)


def cross_check(values, probes, picks):
    """Re-run the training decoder on every view and compare tie breaking."""
    menus = old.audit.decoder(probes)
    prior = torch.from_numpy(moves.g.prior(np.stack([v.max(1) for v, _ in menus]), 2))
    for weight, view in moves.CROSSES:
        raw = values[view]
        base = torch.tensor(raw["base"][:, : f.N])
        for name in moves.a.DESIGNERS:
            k = moves.key(weight, view, name) if name != "base" else "base"
            delta = torch.tensor(raw[k][:, : f.N]) - base
            z = f.logits(delta, prior).numpy()
            choices = picks["actions"][k if k != "base" else "additive"]
            if old.audit.actions(z, menus).tolist() != choices:
                raise ValueError("Training implementation disagrees")
    return True


def record(paths, pin, tokens, labels, *, verify):
    if len(paths) != 2 or paths[0].resolve() == paths[1].resolve():
        raise ValueError("Expected independent runs")
    _, plan, prompts = sealed(pin, tokens)
    runs, values = {}, {}
    for key in moves.VIEWS:
        first, x = load(paths[0], key)
        second, y = load(paths[1], key)
        if moves.signature(x, key) != moves.signature(y, key):
            raise ValueError("Different score arrays")
        runs[key] = [first, second]
        values[key] = x
    validate_runs(runs, plan, prompts)
    probes = inputs.observations(plan["observations"])
    blocked, library = training(labels, plan["training"])
    picks = moves.decode(values, probes, blocked, library)
    cross_check(values, probes, picks)
    moves.verify(picks, probes, blocked, library)
    result = dict(**plan, runs=runs, picks=picks)
    r.league.ensure(PICKS, result, verify=verify)
    print(PICKS, digest(PICKS), picks["logits"], flush=True)


def locked(pin, labels):
    note = b.sweep.verify_file(PICKS, pin)
    _, plan, prompts = sealed(note["models"], note["tokens"])
    if any(note[k] != v for k, v in plan.items()):
        raise ValueError("Different decision inputs")
    validate_runs(note["runs"], plan, prompts)
    probes = inputs.observations(plan["observations"])
    blocked, library = training(labels, plan["training"])
    probs = moves.verify(note["picks"], probes, blocked, library)
    return note, probs, probes
