"""Read all paired continuations on the fresh drawings before measuring any of them."""

from __future__ import annotations

from pathlib import Path

from atompile import reward_choices as study
from atompile.fetch import digest

from . import paired_queries as engine
from . import reward_fit as trainer
from .indexed_fields import write_once

p, d, r = study.p, study.d, study.r
CLI = Path("scripts/workshop/reward_choices.py")


def inputs(ck):
    cfg = r.settings()
    deps = cfg["sources"]
    source, _, _, base, _ = engine.trained.inputs(deps[str(p.TASKS)], deps[str(p.FIT)])
    codec, tokenizer = engine.enc.common.encoder(ck)
    if base["plan"]["tokenizer"] != tokenizer or codec.revision != p.REVISION:
        raise ValueError("Different original encoding")
    return codec, tokenizer, source, base


def prompt_info(pin, rows, codec, tokenizer, reverse=False):
    batches = {
        j: plan
        for j, _, plan in engine.enc.chunks(
            codec, tokenizer, rows, "test", reverse=reverse, exhaustive=True
        )
    }
    if (
        set(batches) != {0, 1}
        or sum(plan["tokens"]["tokens"] for plan in batches.values()) != r.M * p.USED
    ):
        raise ValueError("Different question count or token width")
    return dict(
        version="reward-tokens-1",
        questions=pin,
        prompts=d.stamp(rows),
        protocol=r.PIN,
        groups=[batches[0], batches[1]],
        tokens=r.M * p.USED,
        queries=r.M * 16,
        encoder=digest(Path(__file__)),
    )


def tokens(pin, ck, reverse, reserve):
    rows = r.fresh(pin)
    codec, tokenizer, _, _ = inputs(ck)
    doc = prompt_info(pin, rows, codec, tokenizer, reverse)
    if study.TOKEN.is_symlink() or study.TOKEN.exists() != reverse:
        raise ValueError("Use tokens to prepare, then rebuild to verify")
    if not reverse:
        engine.run.cache.budget(study.TOKEN.parent, reserve, d.LIMIT)
    write_once(study.TOKEN, d.encode(doc), reverse)
    print(study.TOKEN, digest(study.TOKEN), doc["tokens"], doc["queries"], flush=True)


def setup(pin, code, fit, parent, folder, ck):
    rows = r.fresh(pin)
    codec, tokenizer, source, base = inputs(ck)
    ticket = d.read(study.TOKEN, code)
    if ticket != prompt_info(pin, rows, codec, tokenizer):
        raise ValueError("Different tokenized prompts")
    model = study.recorded(fit)
    if model["plan"]["source"] != trainer.provenance():
        raise ValueError("Unexpected game implementation")
    weights = study.members(base, model)
    all_files = engine.trained.weights(parent, base)
    paths = {k: all_files[k] for k in weights if k in all_files}
    for seed in p.SEEDS:
        for variant in r.LAYERS:
            name = f"designer-{variant}-{seed}"
            file = trainer.folder(folder, seed, variant) / "designer.safetensors"
            paths[name] = ("designer", file, weights[name])
    if (
        set(paths) != set(study.PLAYERS) - {"base"}
        or {k: v[2] for k, v in paths.items()} != weights
    ):
        raise ValueError("Different players")
    job = dict(
        protocol=r.PIN,
        questions=pin,
        fit=fit,
        tokens=code,
        source=digest(Path(study.__file__)),
        weights=weights,
        code={
            **source["code"],
            **engine.sources(),
            "script": digest(CLI),
            __name__: digest(Path(__file__)),
        },
    )
    batches = {
        i: (batch, plan) for i, batch, plan in engine.enc.chunks(codec, tokenizer, rows, "test")
    }
    return job, ticket["groups"], study.PLAYERS, paths, codec, batches.__getitem__
