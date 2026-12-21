"""Validation-based supervised and self-play training on cached decoder inputs."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import torch
from safetensors.torch import load_file

from atompile.fetch import atomic_json, digest

from . import progress
from .benchmark import Benchmark
from .boundaries import parity
from .mix import Mix, validate_mixture
from .optimize import Engine, epoch_summary
from .trial import code_digest


def fingerprint():
    h = hashlib.sha256(code_digest().encode())
    root = Path(__file__).parent
    for name in (
        "benchmark",
        "boundaries",
        "continuation",
        "decoder",
        "mix",
        "optimize",
        "validity",
        "progress",
        "runner",
        "moving_arena",
        "../gears/kinetic",
    ):
        h.update(name.encode())
        h.update((root / f"{name}.py").read_bytes())
    return h.hexdigest()


def source_for(plan, phase):
    if phase == "sft":
        return plan.origin
    if phase == "rl":
        folder = plan.root() / "sft"
        result = json.loads((folder / "result.json").read_bytes())
        if (
            result["model"] != plan.name
            or result["phase"] != "sft"
            or digest(folder / "recipe.json") != result["recipe"]
            or digest(folder / "best.safetensors") != result["best"]["sha256"]
        ):
            raise ValueError("Invalid starting adapter")
        return folder / "best.safetensors"
    raise ValueError("Invalid phase")


def recipe(plan, phase, train, validation, play):
    return dict(
        code=fingerprint(),
        model=plan.name,
        phase=phase,
        settings=plan.settings,
        comparison=digest(plan.args.comparison),
        origin=digest(source_for(plan, phase)),
        train=train.info,
        validation=validation.info,
        play=play.info,
        torch=str(torch.__version__),
    )


def measure(decoder, valid, score, run, epoch):
    tick = time.monotonic()
    result, predictions = score.summarize(*valid.predict(decoder), predictions=True)
    path = run / f"epoch-{epoch}.safetensors"
    decoder.checkpoint(path)
    out = run / f"validation-{epoch}.json"
    atomic_json(out, predictions)
    print(
        f"Epoch {epoch} validation {result['score']:.6f}",
        {k: round(v, 5) for k, v in result["components"].items()},
        flush=True,
    )
    return dict(
        epoch=epoch,
        validation=result,
        sha256=digest(path),
        predictions=digest(out),
        validation_seconds=round(time.monotonic() - tick, 3),
    )


def finish(engine, history, run, key):
    best = max(history, key=lambda e: e["validation"]["score"])
    src = run / f"epoch-{best['epoch']}.safetensors"
    if digest(src) != best["sha256"] or best["predictions"] != digest(
        run / f"validation-{best['epoch']}.json"
    ):
        raise ValueError("Best snapshot changed")
    # Preserve the exact bytes of the chosen adapter, including its folded feature scale.
    path = run / "best.safetensors"
    temp = path.with_suffix(".partial")
    temp.write_bytes(src.read_bytes())
    temp.replace(path)
    engine.decoder.restore(load_file(path))
    result = dict(
        recipe=key,
        model=engine.decoder.name,
        phase=engine.phase,
        parameters=sum(p.numel() for p in engine.decoder.trained()),
        best=best,
        score=best["validation"]["score"],
        initial=history[0]["validation"]["score"],
        best_update=max(history[1:], key=lambda e: e["validation"]["score"])["epoch"],
        epochs=len(history) - 1,
        updates=engine.total,
        train_seconds=sum(h["training"]["seconds"] for h in history[1:]),
        tokens=sum(h["training"]["tokens"] for h in history[1:]),
        duels=sum(h["training"].get("duels", 0) for h in history[1:]),
        peak_allocated_gb=torch.cuda.max_memory_allocated() / 1e9
        if torch.cuda.is_available()
        else None,
        history_sha256=digest(run / "curve.json"),
        cloud_usd=0,
    )
    atomic_json(run / "result.json", result)
    print("Selected", engine.phase, best["epoch"], result["score"], flush=True)
    return result


def optimize(engine, valid, score, run, key, save_every=24, max_updates=None):
    decoder = engine.decoder
    if (run / "latest.json").exists():
        history, partial, league = progress.resume(engine, run, key)
    else:
        history = [measure(decoder, valid, score, run, 0)]
        partial, league = [], []
        progress.checkpoint(engine, run, key, history, partial, league)
    atomic_json(run / "curve.json", history)
    first = len(history) - 1
    index = sum(map(len, engine.steps[:first])) + len(partial)
    remaining = max_updates
    print(f"{engine.phase} at step {index}/{engine.total}", flush=True)
    for e in range(first, len(engine.steps)):
        stages = engine.steps[e]
        if engine.phase == "rl" and not partial:
            print(f"Capturing opponent {e}", flush=True)
            league.append(progress.opponent(engine, run))
        for step in stages[len(partial) :]:
            tick = time.monotonic()
            metrics = engine.advance(step, index)
            metrics["seconds"] = time.monotonic() - tick
            partial.append(metrics)
            index += 1
            if index == 1 or index % 8 == 0:
                summary = epoch_summary(partial[-8:])
                print(
                    f"{engine.phase} {index}/{engine.total} epoch {e + 1} "
                    f"{len(partial)}/{len(stages)} {summary['tokens'] / summary['seconds']:.0f} tok/s "
                    f"loss {summary['loss']:.4f} norm {summary['grad_norm']:.4f}",
                    flush=True,
                )
            if remaining is not None:
                remaining -= 1
            if index % save_every == 0 or remaining == 0:
                progress.checkpoint(engine, run, key, history, partial, league)
            if remaining == 0:
                print("Paused after requested update limit", flush=True)
                return None
        measurement = measure(decoder, valid, score, run, e + 1)
        history.append(dict(**measurement, training=epoch_summary(partial)))
        partial = []
        progress.checkpoint(engine, run, key, history, partial, league)
        atomic_json(run / "curve.json", history)
    return finish(engine, history, run, key)


def run_training(plan, phases, save_every, max_updates):
    if (plan.root() / "locked.json").exists():
        raise ValueError("A final checkpoint has already been selected for this run")
    if save_every < 1 or max_updates is not None and max_updates < 1:
        raise ValueError("Invalid save interval or update limit")
    if max_updates is not None and len(phases) != 1:
        raise ValueError("Use an update limit with one stage at a time")
    train, ds = Mix.read(plan, "train")
    valid, vds = Mix.read(plan, "validation")
    play, pds = Mix.read(plan, "play")
    validate_mixture(train, valid, play)
    print(f"Training {len(train)}, validation {len(valid)}, games {len(play)}", flush=True)
    score = Benchmark(valid.rows, plan.settings["selection"])
    decoder = plan.decoder(plan.load(), ds)
    checks = parity(decoder, ds + vds + pds)
    atomic_json(plan.root() / "parity.json", checks)
    print("Replay max relative error", max(c["relative_error"] for c in checks), flush=True)
    for phase in phases:
        folder = plan.root() / phase
        settings = recipe(plan, phase, train, valid, play)
        key = progress.initialize(folder, settings)
        if phase == "rl":
            previous = json.loads((plan.root() / "sft/recipe.json").read_bytes())
            if any(settings[k] != v for k, v in previous.items() if k not in ("origin", "phase")):
                raise ValueError("Supervised training used a different release, code or mixture")
            decoder.restore(load_file(source_for(plan, phase)))
        engine = Engine(decoder, plan.settings, phase, train, play)
        result = optimize(engine, valid, score, folder, key, save_every, max_updates)
        if result is None:
            return
        del engine
        torch.cuda.empty_cache()
