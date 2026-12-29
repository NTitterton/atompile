"""Seal both presentations, controls and independent GPU repeats before evaluation."""

from __future__ import annotations

import gzip
import json
import time
from pathlib import Path

import torch

from atompile import exchange_choices as choices
from atompile.fetch import atomic_json, digest
from nanollm.posttrain import backbone
from nanollm.posttrain.encode import save
from nanollm.rival import league

from . import blocks, cache
from . import exchange_audit as audit

r, t, enc, api = audit.run, audit.t, audit.enc, audit.api
j, fit = r.jobs, r.fit
STAGES = ("record", "repeat")
LIMIT = 36_000_000


def sealed(pin):
    if not pin or digest(r.FIT) != pin:
        raise ValueError("Need the published fit digest")
    note = fit.read(r.FIT)
    if (
        note["version"] != "exchange-fit-1"
        or note["protocol"] != api.SPEC
        or note["training"] != digest(j.REPORTS["train"])
        or note["tokens"] != digest(enc.RECEIPT)
        or note["inventory"] != digest(j.g.PLAN)
        or note["audit"] != digest(Path(audit.__file__))
        or note["run"]["source"] != r.source()
        or set(note["run"]["seeds"]) != set(map(str, t.SEEDS))
        or any(note[k] != note["run"][k] for k in ("protocol", "training", "tokens", "inventory"))
    ):
        raise ValueError("Unexpected fitted players or inputs")
    return note


def metadata(pin, training):
    return dict(
        version="exchange-choices-1",
        protocol=api.SPEC,
        inventory=training["inventory"],
        training=training["training"],
        tokens=training["tokens"],
        fit=pin,
        source={
            **r.source(),
            choices.__name__: digest(Path(choices.__file__)),
            audit.__name__: digest(Path(audit.__file__)),
            __name__: digest(Path(__file__)),
        },
    )


@torch.no_grad()
def play(net, codec, states, check, loader):
    torch.manual_seed(t.SEEDS[0])
    player = r.Player(net, codec)
    answers = {}
    for name in choices.PLAYERS:
        check(force=True)
        role = "base"
        if name != "base":
            role, seed = name.split("-")
            player.use(loader(int(seed), role))
        answers[name] = r.score(player, states, check, role=role, chunk=1).contiguous().cpu()
        print("submitted", name, len(states), flush=True)
    return answers


def forward(net, codec, batch, plan, check, loader):
    if (
        plan["mode"] not in t.VIEWS
        or plan["final_batch"] != 1
        or plan["microbatch"] != 1
        or plan["batch"] != 1
    ):
        raise ValueError("Need one independent request at a time")
    first = time.monotonic()
    hidden, receipt = enc.extract(net, batch, plan, check)
    states = fit.States(hidden.cuda(), batch.lengths.cuda())
    data = play(net, codec, states, check, loader)
    return data, dict(prefix=receipt, seconds=time.monotonic() - first, resources=blocks.stats())


def predict(root, phase, ck, pin, *, reserve=10, guard=False):
    training = sealed(pin)
    info = metadata(pin, training)
    if phase not in STAGES:
        raise ValueError("Wrong inference pass")
    models = root / "models"
    output = root / ("answers-" + phase)
    if root.is_symlink() or output.is_symlink() or models.is_symlink():
        raise ValueError("Expected private work folders")
    with league.lock(models, verify=True), league.lock(output, verify=False):
        if any(output.iterdir()) or fit.read(models / "fit.json") != training["run"]:
            raise ValueError("Use a fresh prediction folder and matching weights")
        cache.budget(output, reserve, 24_000_000)
        for seed in t.SEEDS:
            r.confirm(
                models / str(seed),
                training["run"]["seeds"][str(seed)],
                seed,
                training["training"],
                training["run"]["prefix"]["sha256"],
            )
        loader = enc.common.factors(models, training["run"])
        with blocks.Guard(mib=fit.CAP_MIB, reserve=fit.RESERVE, local=guard) as check:
            net = blocks.Weights(backbone.checkpoint("gpt-oss", ck))
            summary = {}
            for view in t.VIEWS:
                codec, batch, plan = enc.checked(
                    view, ck, training["inventory"], training["tokens"]
                )
                data, note = forward(net, codec, batch, plan, check, loader)
                path = output / (view + ".safetensors")
                save(data, path)
                summary[view] = dict(**note, sha256=digest(path))
                print(phase, view, note["seconds"], flush=True)
        atomic_json(output / "run.json", dict(**info, phase=phase, orders=summary))


def load_pass(root, phase, info, rows):
    expected = fit.read(enc.RECEIPT)["orders"]
    if phase not in STAGES:
        raise ValueError("Unexpected prediction pass")
    output = root / ("answers-" + phase)
    with league.lock(output, verify=True):
        if output.is_symlink() or any(p.is_symlink() for p in output.iterdir()):
            raise ValueError("Unexpected path")
        run = fit.read(output / "run.json")
        if (
            run["phase"] != phase
            or set(run["orders"]) != set(t.VIEWS)
            or any(run[k] != v for k, v in info.items())
        ):
            raise ValueError("Unexpected prediction inputs")
        data = {}
        for view in t.VIEWS:
            note = run["orders"][view]
            path = output / (view + ".safetensors")
            if (
                note["prefix"]["plan"] != expected[view]
                or path.stat().st_size > 6_000_000
                or note["sha256"] != digest(path)
            ):
                raise ValueError("Mismatched predictions or query inventory")
            data[view] = choices.compact(
                {k: v.numpy() for k, v in fit.fit.reader(path).items()}, rows
            )
    return run["orders"], data


def compare_runs(outputs):
    if set(outputs) != set(STAGES):
        raise ValueError("Incomplete predictions")
    first, data = outputs["record"]
    repeat, again = outputs["repeat"]
    if api.canonical(data) != api.canonical(again) or any(
        first[view]["prefix"][k] != repeat[view]["prefix"][k]
        for view in t.VIEWS
        for k in ("sha256", "plan", "torch", "cuda")
    ):
        raise ValueError("Different scores or states on repeat")
    return data


def evaluate(root, pin):
    training = sealed(pin)
    info = metadata(pin, training)
    rows = [r for _, r in j.g.read(training["inventory"])["test"]]
    results = {phase: load_pass(root, phase, info, rows) for phase in STAGES}
    answers = compare_runs(results)
    old = j.load(root, "train", training["training"], training["inventory"])
    decision, _ = choices.from_training(
        answers, rows, [r for _, r, _ in old], [m for _, _, m in old]
    )
    notes = {k: v[0] for k, v in results.items()}
    return dict(**info, runs=notes, **decision), answers, rows


def read_raw(path):
    if path.is_symlink() or path.stat().st_size > LIMIT:
        raise ValueError("Unexpected answer path")
    with gzip.open(path, "rb") as stream:
        raw = stream.read(LIMIT + 1)
    if len(raw) > LIMIT:
        raise ValueError("Oversized predictions")
    data = json.loads(raw)
    if api.canonical(data) != raw:
        raise ValueError("Noncanonical predictions")
    return data


def publish(root, pin, *, verify=False, reserve=10):
    doc, raw, rows = evaluate(root, pin)
    if j.LOGITS.is_symlink() or j.DECISIONS.is_symlink():
        raise ValueError("Invalid publication path")
    if not verify:
        cache.budget(j.LOGITS.parent, reserve, LIMIT + 4_000_000)
        payload = api.canonical(raw)
        if len(payload) > LIMIT or j.DECISIONS.exists():
            raise ValueError("Oversized predictions or finished proposal")
        if not j.LOGITS.exists():
            j.g.atomic(j.LOGITS, gzip.compress(payload, compresslevel=6, mtime=0))
    doc["logits"] = digest(j.LOGITS)
    public = read_raw(j.LOGITS)
    choices.verify(doc, public, rows)
    league.ensure(j.DECISIONS, doc, verify=verify)
    seal = digest(j.DECISIONS)
    j.deployment(seal, doc["inventory"], rows)
    return seal, doc["diagnostics"]


def locked(pin):
    if digest(j.DECISIONS) != pin:
        raise ValueError("Changed submissions")
    note = fit.read(j.DECISIONS)
    trained = sealed(note["fit"])
    if any(note[k] != v for k, v in metadata(note["fit"], trained).items()):
        raise ValueError("Different fitted players or proposal code")
    cases = j.g.read(note["inventory"])["test"]
    rows = [row for _, row in cases]
    j.deployment(pin, note["inventory"], rows)
    raw = read_raw(j.LOGITS)
    attacks = choices.verify(note, raw, rows)
    return note, raw, cases, attacks
