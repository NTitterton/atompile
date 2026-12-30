"""Repeat all models on the test and example prompts before opening any repair outcomes."""

from __future__ import annotations

import gzip
import time
from pathlib import Path

import numpy as np

from atompile import launch_choices as choices
from atompile.fetch import atomic_json, digest
from nanollm.posttrain import backbone
from nanollm.posttrain.encode import save
from nanollm.rival import league

from . import blocks, cache
from . import launch_audit as audit
from . import pattern_players as original

r, fit = audit.run, audit.fit
enc, game, io = r.enc, r.game, r.enc.io
PICKS = io.PICKS
LOGITS = Path("reports/launch-scores.json.gz")
LIMIT = 4_000_000


def source():
    return {
        **r.source(),
        **enc.old.a.modules(choices, choices.raw, audit, audit.checks, original),
        __name__: digest(Path(__file__)),
    }


def sealed(pin):
    if r.FIT.is_symlink() or digest(r.FIT) != pin:
        raise ValueError("Supply the frozen training record")
    report = io.search.load(r.FIT)
    if (
        report["version"] != "launch-fit-1"
        or report["audit"] != digest(Path(audit.__file__))
        or report["checks_code"] != digest(Path(audit.checks.__file__))
        or report["run"]["source"] != r.source()
        or report["rules"] != io.PIN
        or report["tokens"] != digest(enc.TOKENS)
        or report["plan"] != digest(io.PLAN)
        or report["training"] != digest(io.OUT["inputs"])
        or any(
            report[k] != report["run"][k]
            for k in ("rules", "plan", "training", "tokens", "teacher")
        )
        or set(report["run"]["seeds"]) != set(map(str, r.SEEDS))
        or report["rows"] != game.TRAIN
    ):
        raise ValueError("Different training run or receipt")
    return report


def plan(pin, training):
    return dict(
        version="launch-picks-1",
        rules=io.PIN,
        plan=training["plan"],
        tokens=training["tokens"],
        inputs=training["training"],
        fit=pin,
        questions=choices.N,
        source=source(),
    )


def prepare(training, ck):
    data, codec, batch, context = enc.checked(ck, "test", training["tokens"])
    original_plan = training["run"]["prefix_plan"]
    words = choices.batch(data[0])
    if (
        len(batch.ids) != choices.N
        or context["mode"] != "test"
        or original_plan["mode"] != "train"
        or any(context[k] != original_plan[k] for k in context if k not in ("mode", "tokens"))
        or any(
            context["tokens"][k] != original_plan["tokens"][k]
            for k in ("offsets", "suffix", "vocabulary", "width")
        )
        or not np.array_equal(choices.inputs(words), r.columns(words))
    ):
        raise ValueError("Mismatched queries, legal actions, checkpoint or tokenizer")
    return codec, batch, context


def predict(models, output, ck, pin, *, guard=False, reserve=10):
    training = sealed(pin)
    metadata = plan(pin, training)
    if output.is_symlink() or models.is_symlink() or output.resolve() == models.resolve():
        raise ValueError("Separate real folders required")
    with league.lock(models, verify=True), league.lock(output, verify=False):
        if any(output.iterdir()) or fit.read(models / "fit.json") != training["run"]:
            raise ValueError("Expect matching weights and fresh output")
        cache.budget(output, reserve, 4_000_000)
        for seed in r.SEEDS:
            r.confirm(
                models / str(seed),
                training["run"]["seeds"][str(seed)],
                seed,
                training["training"],
                training["run"]["prefix"]["sha256"],
            )
        loader = enc.old.common.factors(models, training["run"])
        codec, batch, context = prepare(training, ck)
        with blocks.Guard(mib=fit.CAP_MIB, reserve=fit.RESERVE, local=guard) as check:
            net = blocks.Weights(backbone.checkpoint("gpt-oss", ck))
            start = time.monotonic()
            states, info = enc.old.common.features(net, batch, context, check)
            outputs = original.play(net, codec, states, check, loader)
            metrics = blocks.stats()
            seconds = time.monotonic() - start
        file = output / "scores.safetensors"
        save(outputs, file)
        atomic_json(
            output / "run.json",
            dict(
                **metadata,
                prefix=info,
                scores=digest(file),
                seconds=seconds,
                resources=metrics,
            ),
        )


def previous(output, expected, context):
    with league.lock(output, verify=True):
        if (
            output.is_symlink()
            or any(f.is_symlink() for f in output.iterdir())
            or {k.name for k in output.iterdir()} != {"run.json", "scores.safetensors"}
        ):
            raise ValueError("Unexpected launch submission directory")
        recorded = fit.read(output / "run.json")
        file = output / "scores.safetensors"
        if (
            any(recorded[k] != v for k, v in expected.items())
            or recorded["prefix"]["plan"] != context
            or digest(file) != recorded["scores"]
        ):
            raise ValueError("Changed player or input")
        data = {k: t.tolist() for k, t in fit.fit.reader(file).items()}
        return recorded, data


def match(first, second):
    top, raw = first
    again, other = second
    if top["prefix"]["sha256"] != again["prefix"]["sha256"] or io.encode(raw) != io.encode(other):
        raise ValueError("Disagreement in prefix activations or raw scores")
    return raw


def pack(pin, ck, output, repeat, *, verify=False, reserve=10):
    if output.resolve() == repeat.resolve():
        raise ValueError("Two independent replay folders required")
    if any(x.is_symlink() or x.exists() != verify for x in (PICKS, LOGITS)):
        raise ValueError("Use fresh paths for a new commitment")
    training = sealed(pin)
    expected = plan(pin, training)
    (_, _, context) = prepare(training, ck)
    runs = [previous(folder, expected, context) for folder in (output, repeat)]
    data = match(*runs)
    panel, doc, _ = enc.inputs(training["plan"], training["training"])
    picks, _ = choices.propose(panel, doc, data)
    raw = io.encode(data)
    if len(raw) > LIMIT:
        raise ValueError("Oversized launch predictions")
    cache.budget(LOGITS.parent, reserve, 2 * LIMIT)
    if not verify:
        io.search.src.write_once(LOGITS, gzip.compress(raw, mtime=0), False)
    if io.encode(io.search.raw(LOGITS, LIMIT)) != raw:
        raise ValueError("Different stored predictions")
    note = dict(
        **expected,
        picks=picks,
        runs=[v[0] for v in runs],
        payload=game.stamp(data),
        archive=digest(LOGITS),
    )
    choices.verify(note, panel, doc, data)
    io.search.src.write_once(PICKS, io.encode(note), verify)
    print(PICKS, digest(PICKS), note["questions"], picks["logits"], flush=True)


def locked(pin):
    if PICKS.is_symlink() or digest(PICKS) != pin:
        raise ValueError("Different launch commitments")
    note = io.search.load(PICKS)
    training = sealed(note["fit"])
    expected = plan(note["fit"], training)
    if (
        len(note["runs"]) != 2
        or any(any(obj[k] != v for k, v in expected.items()) for obj in [note, *note["runs"]])
        or note["archive"] != digest(LOGITS)
    ):
        raise ValueError("Expected two complete prediction passes")
    token = io.search.load(enc.TOKENS)["groups"]["test"]
    first, second = [v["prefix"] for v in note["runs"]]
    if first["plan"] != token or second["plan"] != token or first["sha256"] != second["sha256"]:
        raise ValueError("Mismatched prefix receipts")
    inputs = enc.inputs(note["plan"], note["inputs"])
    data = io.search.raw(LOGITS, LIMIT)
    logp = choices.verify(note, inputs[0], inputs[1], data)
    return note, inputs, logp
