"""Commit every Whole Pattern submission and score before evaluating test gears."""

from __future__ import annotations

import gzip
import json
import time
from pathlib import Path

import torch

from atompile import pattern_choices as choices
from atompile.fetch import atomic_json, digest
from nanollm.posttrain import backbone
from nanollm.posttrain.encode import save
from nanollm.rival import league

from . import blocks, cache
from . import pattern_audit as audit

r, t, fit = audit.run, audit.t, audit.fit
enc, a = r.enc, r.a
PICKS = t.sweeps.f.PICKS
LOGITS = Path("reports/pattern-logits.json.gz")
LIMIT = 12_000_000


def source():
    return {**r.source(), **t.a.modules(choices, audit), __name__: digest(Path(__file__))}


def sealed(pin):
    report = t.sweeps.verify_file(r.FIT, pin)
    if (
        report["version"] != "pattern-fit-1"
        or report["audit"] != digest(Path(audit.__file__))
        or report["run"]["source"] != r.source()
        or report["protocol"] != t.a.PIN
        or report["ledger"] != t.sweeps.LEDGER
        or report["training"] != digest(t.sweeps.f.REPORTS["train"])
        or report["teacher"] != digest(t.REPORT)
        or any(report[k] != report["run"][k] for k in ("protocol", "ledger", "training", "teacher"))
        or set(report["run"]["seeds"]) != set(map(str, r.SEEDS))
        or report["rows"] != 1024
    ):
        raise ValueError("Expected the published and audited training record")
    return report


def plan(pin, training):
    return dict(
        version="pattern-choices-1",
        spec=t.a.PIN,
        ledger=t.sweeps.LEDGER,
        training=training["training"],
        teacher=training["teacher"],
        fit=pin,
        questions=choices.N,
        source=source(),
    )


def prepare(training, ck, exhaustive=False):
    codec, batch, context = enc.prepare("test", ck, exhaustive=exhaustive)
    original = training["run"]["prefix_plan"]
    if (
        len(batch.ids) != choices.N
        or context["mode"] != "test"
        or original["mode"] != "train"
        or any(context[k] != original[k] for k in context if k not in ("mode", "tokens"))
        or any(
            context["tokens"][k] != original["tokens"][k]
            for k in ("offsets", "suffix", "vocabulary", "width")
        )
    ):
        raise ValueError("Mismatched queries, tokenizer or checkpoint")
    return codec, batch, context


@torch.no_grad()
def play(net, codec, states, check, loader):
    torch.manual_seed(r.SEEDS[0])
    player = r.Player(net, codec)
    outputs = {}
    for name in choices.PLAYERS:
        check(force=True)
        if name != "base":
            role, seed = name.split("-")
            player.use(loader(int(seed), role))
        z, _ = fit.score(net, player, states, check)
        if name != "base":
            z = z[:, 64:] if name in a.TESTERS else z[:, :64]
        outputs[name] = z.contiguous().cpu()
        print("submitted", name, len(z), flush=True)
    choices.decode({k: v.numpy() for k, v in outputs.items()}, len(states))
    return outputs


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
        loader = enc.common.factors(models, training["run"])
        codec, batch, context = prepare(training, ck, True)
        with blocks.Guard(mib=fit.CAP_MIB, reserve=fit.RESERVE, local=guard) as check:
            net = blocks.Weights(backbone.checkpoint("gpt-oss", ck))
            start = time.monotonic()
            states, info = enc.common.features(net, batch, context, check)
            outputs = play(net, codec, states, check, loader)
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


def proposals(output, ck, pin):
    training = sealed(pin)
    expected = plan(pin, training)
    _, _, context = prepare(training, ck)
    with league.lock(output, verify=True):
        if output.is_symlink() or any(f.is_symlink() for f in output.iterdir()):
            raise ValueError("Invalid submission path")
        recorded = fit.read(output / "run.json")
        file = output / "scores.safetensors"
        if (
            any(recorded[k] != v for k, v in expected.items())
            or recorded["prefix"]["plan"] != context
            or recorded["scores"] != digest(file)
        ):
            raise ValueError("Changed inference batch or predictions")
        data = {k: v.tolist() for k, v in fit.fit.reader(file).items()}
    teacher = t.restore(training["teacher"])
    picks, _ = choices.decode(data, choices.N)
    note = dict(
        **expected, payload=t.a.stamp(data), run=recorded, picks=picks, controls=teacher["controls"]
    )
    choices.verify(note, data, teacher)
    return note, data


def read_logits(path):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > LIMIT:
        raise ValueError("Unexpected prediction file")
    with gzip.open(path, "rb") as stream:
        blob = stream.read(LIMIT + 1)
    if len(blob) > LIMIT:
        raise ValueError("Too many logits")
    data = json.loads(blob)
    if t.a.WRITE(data) != blob:
        raise ValueError("Expected canonical logits")
    return data


def record(note, data, verify, *, picks=PICKS, logits=LOGITS):
    if (
        picks.is_symlink()
        or logits.is_symlink()
        or picks.resolve() == logits.resolve()
        or note["payload"] != t.a.stamp(data)
    ):
        raise ValueError("Bad proposal path or payload")
    if not verify and not logits.exists():
        raw = t.a.WRITE(data)
        if len(raw) > LIMIT:
            raise ValueError("Oversized logits")
        with logits.open("xb") as f:
            f.write(gzip.compress(raw, mtime=0))
    if read_logits(logits) != data:
        raise ValueError("Unexpected readouts")
    league.ensure(picks, note, verify=verify)


def locked(pin):
    note = t.sweeps.verify_file(PICKS, pin)
    training = sealed(note["fit"])
    data = read_logits(LOGITS)
    expected = plan(note["fit"], training)
    if (
        any(note[k] != v or note["run"][k] != v for k, v in expected.items())
        or t.a.stamp(data) != note["payload"]
    ):
        raise ValueError("Changed choices or sources")
    teacher = t.restore(training["teacher"])
    return note, data, choices.verify(note, data, teacher)
