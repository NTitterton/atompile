"""Run an adaptive edit sequence and replay the complete sequence in a second order."""

from __future__ import annotations

import gzip
import hashlib
import time
from pathlib import Path

import torch

from atompile import eight_choices as spec
from atompile.fetch import atomic_json, digest
from nanollm.rival import league

from . import brake_players as trained
from .indexed_fields import write_once

run, enc = trained.run, trained.enc
d, e, p = spec.d, spec.e, spec.p
BLOCK = 220_000


def inputs(plan, fit):
    original = e.locked(plan)
    tasks = e.settings()["sources"][str(p.TASKS)]
    base, board, _, training, _ = trained.inputs(tasks, fit)
    job = dict(
        protocol=e.PIN,
        plan=plan,
        tasks=tasks,
        fit=fit,
        code={**base["code"], **spec.sources(), __name__: digest(Path(__file__))},
    )
    return job, original, board, training


@torch.no_grad()
def replay(player, states, check, reverse):
    """Keep each final batch intact, including the last batch of eight."""
    if len(states) != e.N or e.N % p.GROUP != 8:
        raise ValueError("Wrong last-block batch")
    pieces = {}
    for i in spec.batch_order(reverse):
        check()
        z = player(*states.take(slice(i, i + p.GROUP)))
        if (
            z.shape != (min(e.N - i, p.GROUP), spec.FEATURES)
            or z.dtype != torch.float32
            or not torch.isfinite(z).all()
        ):
            raise ValueError("Invalid final scores")
        pieces[i] = z
    return torch.cat([pieces[i] for i in spec.batch_order(False)]).contiguous().cpu()


def paths(root, k, reverse):
    return root / (k + ".safetensors"), root / (
        k + ("-reverse" if reverse else "-forward") + ".json"
    )


def read(root, job, k, reverse):
    path, record = paths(root, k, reverse)
    if (
        path.is_symlink()
        or record.is_symlink()
        or path.stat().st_size > BLOCK
        or record.stat().st_size > 50_000
    ):
        raise ValueError("Unexpected score files")
    note = run.fit.read(record)
    if (
        note["job"] != job
        or note["key"] != k
        or note["tensor"] != digest(path)
        or note["order"] != list(spec.DESIGNERS[::-1] if reverse else spec.DESIGNERS)
        or note["batch_offsets"] != spec.batch_order(reverse)
    ):
        raise ValueError("Different input plan or traversal")
    raw = spec.pack({k: a.numpy() for k, a in run.fit.fit.reader(path).items()})
    if d.stamp(raw) != note["scores"]:
        raise ValueError("Changed saved logits")
    return raw, note


def contexts(codec, tokenizer, queries, exhaustive):
    # The 'repeat' partition supplies exactly one 120-row batch layout.
    ((i, tokens, plan),) = enc.chunks(codec, tokenizer, queries, "repeat", exhaustive=exhaustive)
    if i != 0 or plan["drafts"] != d.stamp(queries):
        raise ValueError("Mismatched prompt group")
    return tokens, plan


def encoder(ck, training):
    codec, tokenizer = enc.common.encoder(ck)
    if tokenizer != training["plan"]["tokenizer"] or codec.revision != training["plan"]["revision"]:
        raise ValueError("Tokenizer differs from training")
    return codec, tokenizer


def evaluate_group(root, k, job, batch, net, player, files, check, reverse):
    path, record = paths(root, k, reverse)
    tokens, plan = batch
    if record.exists():
        raw, note = read(root, job, k, reverse)
        if note["prefix"]["plan"] != plan:
            raise ValueError("Different prompt inputs on resume")
        if reverse:
            old, peer = read(root, job, k, False)
            if (
                old != raw
                or peer["prefix"]["sha256"] != note["prefix"]["sha256"]
                or peer["prefix"]["plan"] != plan
            ):
                raise ValueError("Different replay on resume")
        return raw
    start = time.monotonic()
    states, prefix = enc.common.features(net, tokens, plan, check)
    order = spec.DESIGNERS[::-1] if reverse else spec.DESIGNERS
    values = {}
    for name in order:
        check()
        if name == "base":
            trained.shared.zero(player)
        else:
            role, file, pin = files[name]
            if role != "designer":
                raise ValueError("An inspector cannot design a rim")
            run.prior.restore(file, pin, player)
        values[name] = replay(player, states, check, reverse)
    raw = spec.pack({k: a.numpy() for k, a in values.items()})
    if reverse:
        prior, peer = read(root, job, k, False)
        if (
            prior != raw
            or peer["prefix"]["sha256"] != prefix["sha256"]
            or peer["prefix"]["plan"] != plan
        ):
            raise ValueError("Second traversal produced different features or scores")
    pin = run.prior.write_tensor(path, values)
    item = dict(
        job=job,
        key=k,
        order=list(order),
        batch_offsets=spec.batch_order(reverse),
        scores=d.stamp(raw),
        tensor=pin,
        prefix=prefix,
        seconds=time.monotonic() - start,
    )
    atomic_json(record, item)
    read(root, job, k, reverse)
    print(k, "reverse" if reverse else "forward", item["seconds"], pin, flush=True)
    return raw


def predict(root, models, ck, settings, *, reverse=False, reserve=10, guard=False):
    job, original, board, training = settings
    if (
        root.is_symlink()
        or models.is_symlink()
        or root.resolve().is_relative_to(models.resolve())
        or models.resolve().is_relative_to(root.resolve())
    ):
        raise ValueError("Separate model and response folders")
    with league.lock(root, verify=False), league.lock(models, verify=True):
        if any(f.is_symlink() for f in root.iterdir()):
            raise ValueError("Unexpected response link")
        files = trained.weights(models, training)
        run.cache.budget(root, reserve, e.GROUPS * (BLOCK + 100_000))
        league.ensure(root / "plan.json", job, verify=reverse)
        if reverse:
            for pair in spec.groups(False):
                read(root, job, spec.key(*pair), False)
        elif any(paths(root, spec.key(*pair), True)[1].exists() for pair in spec.groups(True)):
            raise ValueError("Reverse traversal already started")
        codec, tokenizer = encoder(ck, training)
        with run.blocks.Guard(mib=run.fit.CAP_MIB, reserve=run.fit.RESERVE, local=guard) as check:
            net = run.blocks.Weights(run.backbone.checkpoint("gpt-oss", ck))
            torch.manual_seed(p.SEEDS[0])
            player = run.Player(net, codec)

            def evaluate(turn, who, queries):
                batch = contexts(codec, tokenizer, queries, False)
                return evaluate_group(
                    root, spec.key(turn, who), job, batch, net, player, files, check, reverse
                )

            result = spec.simulate(original, board["model"], evaluate, reverse)
            league.ensure(root / "choices.json", result, verify=reverse)
            print(d.stamp(result), result["unique_model_prompts"], flush=True)


def collect(root, job):
    if (
        root.is_symlink()
        or any(f.is_symlink() for f in root.iterdir())
        or run.fit.read(root / "plan.json") != job
    ):
        raise ValueError("Unrecognized work folder")
    raw = {}
    reports = [[], []]
    for reverse in (False, True):
        for pair in spec.groups(reverse):
            k = spec.key(*pair)
            values, note = read(root, job, k, reverse)
            if reverse and raw[k] != values:
                raise ValueError("Different scores in reverse")
            raw[k] = values
            reports[int(reverse)].append(note)
    return raw, reports, run.fit.read(root / "choices.json")


def verify_contexts(ck, original, training, doc):
    codec, tokenizer = encoder(ck, training)
    for block, (turn, who) in zip(doc["checks"][0], spec.groups(False), strict=True):
        player = "league" if who == spec.FIRST else who
        queries = e.queries(original, doc["frames"][player][turn], turn, player)
        _, plan = contexts(codec, tokenizer, queries, True)
        if plan != block["prefix"]["plan"]:
            raise ValueError("Stored contexts differ from full encoding")
    print("checked", doc["questions"] * p.COLS, "marker boundaries", flush=True)


def record(root, ck, settings, *, verify, reserve=10):
    job, original, board, training = settings
    if any(f.is_symlink() or f.exists() != verify for f in (e.ANSWERS, e.TAPE)):
        raise ValueError("Record fresh choices or verify the published ones")
    with league.lock(root, verify=True):
        raw, parts, result = collect(root, job)
    body = d.encode(raw)
    if len(body) > spec.LIMIT:
        raise ValueError("Unexpected score volume")
    if not verify:
        run.cache.budget(e.ANSWERS.parent, reserve, spec.LIMIT + spec.REPORT)
        data = gzip.compress(body, compresslevel=3, mtime=0)
        pin = hashlib.sha256(data).hexdigest()
    else:
        pin = digest(e.TAPE)
    doc = spec.receipt(job, original, board, training, raw, parts, pin)
    if d.encode(
        {k: doc[k] for k in ("actions", "frames", "evidence", "unique_model_prompts")}
    ) != d.encode(result):
        raise ValueError("Feedback trajectories changed on replay")
    packed = d.encode(doc)
    if len(packed) > spec.REPORT:
        raise ValueError("Unexpected report volume")
    if verify:
        verify_contexts(ck, original, training, doc)
    else:
        write_once(e.TAPE, data, False)
    if d.read(e.TAPE, pin, spec.LIMIT, packed=True) != raw:
        raise ValueError("Changed scores")
    write_once(e.ANSWERS, packed, verify)
    check(digest(e.ANSWERS))


def check(pin):
    doc, _ = spec.locked(pin, deep=True)
    job = doc["job"]
    if inputs(job["plan"], job["fit"])[0] != job:
        raise ValueError("Changed inference code")
    print(
        pin,
        doc["decisions"],
        doc["questions"],
        doc["unique_model_prompts"],
        doc["scores"],
        flush=True,
    )
