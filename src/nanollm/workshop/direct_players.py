"""Collect and replay unaltered public AtomBench prompts with local GPT-OSS or Inkling."""

from __future__ import annotations

import gzip
import hashlib
import json
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch

from atompile import direct_players as cpu
from atompile.fetch import atomic_json, digest
from nanollm.posttrain import backbone
from nanollm.rival import league

from . import blocks, cache
from . import direct_gpt as gpt
from . import direct_prompts as enc
from . import inkling_compact as ink

d = cpu.d
BLOCK_LIMIT = 6000000


def runtime(model):
    return dict(
        code={
            **(gpt.implementation() if model == "gpt-oss" else ink.source()),
            **{m.__name__: digest(Path(m.__file__)) for m in (enc, enc.text, cpu, d, league)},
            "runner": digest(Path(__file__)),
            "script": digest(Path("scripts/workshop/direct_players.py")),
        },
        platform=dict(
            cuda=torch.version.cuda,
            **{
                k: version(k)
                for k in ("transformers", "tokenizers", "torch", "triton", "safetensors")
            },
        ),
    )


def inputs(args, job):
    model = job["model"]
    codec, spec = enc.encoder(model, args.checkpoints)
    tokens = cpu.read(d.TOKENS, cpu.TOKENS, 131072)
    source = tokens["sources"]
    if (
        spec != job["checkpoint"]
        or source["encoder"] != digest(Path(enc.__file__))
        or source["tokenizers"] != version("tokenizers")
        or tokens["script"] != digest(Path("scripts/workshop/direct_prompts.py"))
    ):
        raise ValueError("Changed checkpoint or encoder")
    data = d.e.evidence(args.archive, sha256=d.ARCHIVE)
    cfg = d.settings()
    paths = {}
    if model == "gpt-oss":
        for split in d.e.EVENTS:
            paths[split] = gpt.bind(cfg, job, split, args.models, args.preserve)
    elif cpu.read(cpu.PROOF, job["proof"], 50000)["source"] != ink.source():
        raise ValueError("Different compact runtime")
    return cfg, codec, data, paths


def block_path(root, name, reverse):
    return root / ("repeat" if reverse else "first") / (name + ".json.gz")


def row(job, platform, split, i, a, b, stored, seconds, reverse):
    return dict(
        name=cpu.part_name(split, i),
        job=d.stamp(job),
        runtime=d.stamp(platform),
        rows=b - a,
        reverse=reverse,
        seconds=seconds,
        inputs=cpu.prompt_digest(split, a, b),
        players=list(stored),
        scores={k: v["sha256"] for k, v in stored.items()},
        digest=d.stamp(stored),
    )


def read_block(root, job, platform, part, reverse):
    k, i, a, b = part
    name = cpu.part_name(k, i)
    path = block_path(root, name, reverse)
    if path.is_symlink() or not path.is_file() or path.stat().st_size > BLOCK_LIMIT:
        raise ValueError("Different score file " + name)
    with gzip.open(path, "rb") as f:
        raw = f.read(BLOCK_LIMIT + 1)
    if len(raw) > BLOCK_LIMIT:
        raise ValueError("Oversized score group")
    v = json.loads(raw)
    if v["sha256"] != league.tournament.fingerprint(v["data"]):
        raise ValueError("Score file changed")
    item, stored = v["data"]["item"], v["data"]["values"]
    if set(item["players"]) != set(stored):
        raise ValueError("Missing models")
    ordered = {key: stored[key] for key in item["players"]}
    if (
        item != row(job, platform, k, i, a, b, ordered, item["seconds"], reverse)
        or not np.isfinite(item["seconds"])
        or item["seconds"] <= 0
    ):
        raise ValueError("Different inference plan")
    return item, stored


def score_inkling(model, tokens, a, b, check):
    indices = torch.from_numpy(tokens.labels).cuda()
    result = []
    for i in range(a, b):
        check()
        x = torch.from_numpy(tokens.ids[i, : tokens.lengths[i]]).unsqueeze(0).cuda()
        query = torch.from_numpy(tokens.positions[i]).cuda()
        body = model.hidden(x)
        z = model.logits(body[0].index_select(0, query).contiguous()).index_select(-1, indices)
        if z.dtype != torch.float32:
            raise ValueError("Unexpected Inkling output")
        result.append(z)
    return dict(base=torch.stack(result).contiguous().cpu().numpy())


def check_gpt(ck):
    folder = backbone.checkpoint("gpt-oss", ck)
    for key, v in backbone.metadata("gpt-oss")["files"].items():
        path = folder / key
        mode, h = v["checksum"].split(":")
        if mode == "sha256":
            current = digest(path)
        elif mode == "blob" and v["bytes"] < 2_000_000:
            raw = path.read_bytes()
            current = hashlib.sha1(
                f"blob {len(raw)}\x00".encode() + raw, usedforsecurity=False
            ).hexdigest()
        else:
            raise ValueError("Unexpected model file")
        if current != h:
            raise ValueError("Changed model bytes")


def measure(job, platform, inputs, net, check, ns):
    model = job["model"]
    cfg, codec, data, paths = inputs
    note = cpu.prompt(model)
    prev = None
    seq = cpu.parts(model)
    reverse = ns.action == "repeat"
    new = 0
    for part in seq[:: -1 if reverse else 1]:
        k, i, a, b = part
        name = cpu.part_name(k, i)
        keys = d.players(cfg, k, model)[:: -1 if reverse else 1]
        dest = block_path(ns.root, name, reverse)
        if dest.is_symlink() or dest.parent.is_symlink():
            raise ValueError("Use a regular score folder")
        if dest.exists():
            read_block(ns.root, job, platform, part, reverse)
            continue
        cache.budget(ns.root, ns.reserve_gb, BLOCK_LIMIT)
        if prev != k:
            rows = d.e.questions(data, k)
            tokens = enc.tokens(codec, k, rows)
            if tokens.note != note["tasks"][k]:
                raise ValueError("Different public question tokens")
            prev = k
        check(force=True)
        torch.cuda.synchronize()
        then = time.monotonic()
        if model == "gpt-oss":
            values = gpt.forward(net, tokens, paths[k], keys, a, b, check)
        else:
            values = score_inkling(net, tokens, a, b, check)
        torch.cuda.synchronize()
        elapsed = time.monotonic() - then
        table = cpu.compress(k, rows[a:b], keys, values)
        del values
        if reverse and table != read_block(ns.root, job, platform, part, False)[1]:
            raise ValueError("Different repeated logits for " + name)
        meta = row(job, platform, k, i, a, b, table, elapsed, reverse)
        league.store(dest, dict(item=meta, values=table))
        if read_block(ns.root, job, platform, part, reverse) != (meta, table):
            raise ValueError("Different saved rows")
        print(ns.action, name, a, b, round(elapsed, 2), meta["digest"], flush=True)
        new += 1
        if new == ns.count:
            break


@torch.no_grad()
def play(args, job):
    model = job["model"]
    context = inputs(args, job)
    cfg, codec, data, _ = context
    impl = runtime(model)
    if args.action == "inputs":
        note = cpu.prompt(model)
        for k in d.e.EVENTS:
            t = enc.tokens(codec, k, d.e.questions(data, k))
            if t.note != note["tasks"][k]:
                raise ValueError("Different tokens or questions")
        print(model, len(job["weights"]), cfg["prompts"], d.stamp(job), d.stamp(impl))
        return
    engine = gpt if model == "gpt-oss" else ink
    if args.root.is_symlink():
        raise ValueError("Use a regular folder")
    with league.lock(args.root, verify=False):
        if args.action == "repeat":
            for part in cpu.parts(model):
                read_block(args.root, job, impl, part, False)
        torch.manual_seed(d.SEED)
        start = time.monotonic()
        with blocks.Guard(
            mib=engine.CAP, reserve=engine.RESERVE, local=args.guard_service
        ) as check:
            if model == "gpt-oss":
                check_gpt(args.checkpoints)
                net = gpt.model(args.checkpoints, codec)
            else:
                net, _ = ink.load(args.checkpoints, check)
            torch.cuda.synchronize()
            print("Loaded", model, round(time.monotonic() - start, 2), flush=True)
            measure(job, impl, context, net, check, args)
            check(force=True)
            print("End", model, args.action, blocks.stats(), flush=True)


def collect(root, job, impl):
    runs = []
    values = {}
    for order in (False, True):
        seq = []
        for part in cpu.parts(job["model"])[:: -1 if order else 1]:
            row_, data = read_block(root, job, impl, part, order)
            if order and values[row_["name"]] != data:
                raise ValueError("Missing exact repeat")
            values[row_["name"]] = data
            seq.append(row_)
        runs.append(seq)
    return values, runs


def assemble(job, platform, values, runs, questions):
    model = job["model"]
    cfg = d.settings()
    info = cpu.prompt(model)["total"]
    raw = d.e.files.encode(values)
    if len(raw) > cpu.LIMIT:
        raise ValueError("Too many predictions")
    archive = gzip.compress(raw, compresslevel=5, mtime=0)
    outputs = 10 if model == "gpt-oss" else 1
    report = dict(
        version="direct-responses-1",
        job=job,
        runtime=platform,
        runs=runs,
        prompts=info["rows"],
        scores=info["scores"] * outputs,
        sets=outputs,
        tokens=info["tokens"],
        archive=hashlib.sha256(archive).hexdigest(),
        submissions=cpu.checks(cfg, model, questions, values),
    )
    return report, archive


def finish(args, job):
    model = job["model"]
    path, archive = cpu.names(model)
    record = args.action == "record"
    data = d.e.evidence(args.archive, sha256=d.ARCHIVE)

    def questions(split):
        return d.e.questions(data, split)

    if args.action == "check":
        saved = cpu.replay(model, args.sha256, questions)
        if saved["job"] != job:
            raise ValueError("Different player roster")
    else:
        if args.root.is_symlink():
            raise ValueError("Expected a regular score folder")
        platform = runtime(model)
        with league.lock(args.root, verify=True):
            values, runs = collect(args.root, job, platform)
        report, raw = assemble(job, platform, values, runs, questions)
        cpu.verify(model, report, values)
        if record:
            if any(p.exists() or p.is_symlink() for p in (path, archive)):
                raise ValueError("Use new report paths")
            cache.budget(path.parent, args.reserve_gb, len(raw) + 1500000)
            with archive.open("xb") as f:
                f.write(raw)
            atomic_json(path, report)
        saved = cpu.replay(model, digest(path), questions)
        if saved != report:
            raise ValueError("Score replay failed")
    print(digest(path), saved["prompts"], saved["scores"])
