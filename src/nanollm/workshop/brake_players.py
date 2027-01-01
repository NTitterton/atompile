"""Replay the training scores, then lock two orders of all held-out design decisions."""

from __future__ import annotations

import gzip
import hashlib
import time
from pathlib import Path

import torch

from atompile import brake_choices as game
from atompile.fetch import atomic_json, digest
from nanollm.rival import league

from . import brake_fit as run
from . import inspection_players as shared
from .indexed_fields import write_once

p, enc = game.p, run.enc
BLOCK_BYTES = 1_350_000
VOTE_BYTES = 9_000_000
sequence = game.sequence
d = p.d


def inputs(plan, fit):
    board, drafts, training, prompts = game.experiment(plan, fit)
    if training["plan"]["source"] != run.source():
        raise ValueError("Use the audited training code")
    job = dict(
        protocol=p.PIN,
        plan=plan,
        fit=fit,
        code={
            __name__: digest(Path(__file__)),
            shared.__name__: digest(Path(shared.__file__)),
            **game.source(),
        },
    )
    return job, board, drafts, training, prompts


def weights(root, training):
    if root.is_symlink() or not root.is_dir():
        raise ValueError("Expected a local adapter folder")
    files = {}
    for role, phase, seed in game.MODELS:
        parent = run.folder(root, seed, phase)
        path = parent / (role + ".safetensors")
        pin = training["run"]["seeds"][str(seed)][phase]["adapters"][role]
        if parent.is_symlink() or path.is_symlink() or digest(path) != pin:
            raise ValueError("Changed designer or inspector adapter")
        files[f"{role}-{phase}-{seed}"] = (role, path, pin)
    return files


@torch.no_grad()
def readouts(player, files, states, check, reverse):
    out = {}
    for name in p.names(reverse):
        check()
        if name == "base":
            shared.zero(player)
            role = game.ROLES[0]
        else:
            role, path, pin = files[name]
            run.prior.restore(path, pin, player)
        out[name] = run.final(player, states, check, role).contiguous().cpu()
    return out


def paths(root, case, j, reverse):
    if type(j) is not int or (case, j) not in sequence(reverse):
        raise ValueError("Unregistered observation or group")
    key = f"{case}-{j}"
    return root / (key + ".safetensors"), root / (
        key + ("-reverse" if reverse else "-forward") + ".json"
    )


def from_disk(root, job, case, j, reverse):
    path, record = paths(root, case, j, reverse)
    if (
        path.is_symlink()
        or record.is_symlink()
        or path.stat().st_size > BLOCK_BYTES
        or record.stat().st_size > 50000
    ):
        raise ValueError("Invalid block files")
    note = run.fit.read(record)
    if (
        note["job"] != job
        or note["part"] != j
        or note["case"] != case
        or note["order"] != list(p.names(reverse))
        or note["tensor"] != digest(path)
        or note["prefix"]["plan"]["mode"] != case
        or note["prefix"]["plan"]["part"] != j
    ):
        raise ValueError("Different inference plan")
    raw = game.pack({k: v.numpy() for k, v in run.fit.fit.reader(path).items()}, case, j)
    if d.stamp(raw) != note["scores"]:
        raise ValueError("Different raw readouts")
    return raw, note


def predict(root, models, ck, settings, *, reverse=False, reserve=10, guard=False):
    job, _, drafts, training, prompts = settings
    if (
        root.is_symlink()
        or models.is_symlink()
        or root.resolve() == models.resolve()
        or root.resolve().is_relative_to(models.resolve())
        or models.resolve().is_relative_to(root.resolve())
    ):
        raise ValueError("Separate prediction and adapter folders")
    with league.lock(root, verify=False), league.lock(models, verify=True):
        if any(f.is_symlink() for f in root.iterdir()):
            raise ValueError("Unexpected prediction link")
        files = weights(models, training)
        run.cache.budget(root, reserve, 0 if reverse else len(sequence(False)) * BLOCK_BYTES)
        league.ensure(root / "plan.json", job, verify=reverse)
        if reverse:
            for mode, k in sequence(False):
                from_disk(root, job, mode, k, False)
        elif any(paths(root, c, k, True)[1].exists() for c, k in sequence(True)):
            raise ValueError("Forward traversal already complete")
        codec, tokenizer = enc.common.encoder(ck)
        if (
            tokenizer != training["plan"]["tokenizer"]
            or codec.revision != training["plan"]["revision"]
        ):
            raise ValueError("Unregistered tokenizer")
        with run.blocks.Guard(mib=run.fit.CAP_MIB, reserve=run.fit.RESERVE, local=guard) as check:
            net = run.blocks.Weights(run.backbone.checkpoint("gpt-oss", ck))
            torch.manual_seed(p.SEEDS[0])
            player = run.Player(net, codec)
            for case in ("repeat", "test") if reverse else d.PANELS:
                blocks = enc.chunks(codec, tokenizer, drafts[case], case, reverse=reverse)
                for i, tokens, plan in blocks:
                    if plan != prompts["groups"][case][str(i)]:
                        raise ValueError("Changed test prompts")
                    path, record = paths(root, case, i, reverse)
                    if record.exists():
                        _, note = from_disk(root, job, case, i, reverse)
                        if note["prefix"]["plan"] != plan:
                            raise ValueError("Changed prompt order on resume")
                        continue
                    start = time.monotonic()
                    states, prefix = enc.common.features(net, tokens, plan, check)
                    values = readouts(player, files, states, check, reverse)
                    raw = game.pack({k: v.numpy() for k, v in values.items()}, case, i)
                    if case == "train":
                        if training["run"]["job"]["activation"][str(i)] != prefix["sha256"]:
                            raise ValueError("Changed training activation")
                        verify_training(i, models, training, values)
                    if reverse:
                        original, note = from_disk(root, job, case, i, False)
                        if (
                            note["prefix"]["sha256"] != prefix["sha256"]
                            or note["prefix"]["plan"] != plan
                            or raw != original
                        ):
                            raise ValueError("Changed prefix or scores on reversed traversal")
                    pin = run.prior.write_tensor(path, values)
                    item = dict(
                        job=job,
                        part=i,
                        case=case,
                        order=list(p.names(reverse)),
                        scores=d.stamp(raw),
                        tensor=pin,
                        prefix=prefix,
                        seconds=time.monotonic() - start,
                    )
                    atomic_json(record, item)
                    from_disk(root, job, case, i, reverse)
                    print(
                        case,
                        i,
                        "reverse" if reverse else "forward",
                        item["seconds"],
                        pin,
                        flush=True,
                    )
                    del states, values, raw


def training_file(path, pin, field):
    if path.is_symlink() or not path.is_file() or digest(path) != pin:
        raise ValueError("Rebuild from the original training score file")
    data = run.fit.fit.reader(path)
    if (
        set(data) != {field}
        or data[field].shape != (p.TRAIN, p.COLS * 4)
        or data[field].dtype != torch.float32
    ):
        raise ValueError("Invalid historical score tensor")
    return data[field]


def verify_training(i, root, training, values):
    """Every candidate in the vote must match its own original evaluation group."""
    section = p.sections("train")[i]
    trace = training["run"]
    base = training_file(root / "base.safetensors", trace["job"]["neutral"], "base")
    if not torch.equal(torch.cat([values["base"]] * 2, dim=1), base[section]):
        raise ValueError("The unmodified model changed")
    for seed in p.SEEDS:
        for phase in p.STAGES:
            loc = run.folder(root, seed, phase) / "result.safetensors"
            old = training_file(loc, trace["seeds"][str(seed)][phase]["result"], "pair")
            scores = torch.cat([values[f"{role}-{phase}-{seed}"] for role in p.ROLES], dim=1)
            if not torch.equal(old[section], scores):
                raise ValueError("Different training scores for " + phase)


def collect(root, job):
    archive = {}
    reports = [[], []]
    if (
        root.is_symlink()
        or (root / "plan.json").is_symlink()
        or run.fit.read(root / "plan.json") != job
    ):
        raise ValueError("Unexpected inference root")
    for reverse in (False, True):
        for case, j in sequence(reverse):
            raw, note = from_disk(root, job, case, j, reverse)
            name = game.key(case, j)
            if reverse and archive[name] != raw:
                raise ValueError("Different evaluation scores in reverse")
            archive[name] = raw
            reports[int(reverse)].append(note)
    return archive, reports


def record(root, ck, settings, *, verify, reserve=10):
    job, board, drafts, training, prompts = settings
    if any(f.is_symlink() or f.exists() != verify for f in (p.PRED, p.RAW)):
        raise ValueError("Record fresh choices or verify the published ones")
    with league.lock(root, verify=True):
        raw, parts = collect(root, job)
    if verify:
        actual = enc.tokenize(board["design"], ck, reverse=True, exhaustive=True)
        if prompts != actual:
            raise ValueError("The tokenizer changed")
    body = d.encode(raw)
    if len(body) > game.LIMIT:
        raise ValueError("Too many scores")
    if not verify:
        run.cache.budget(p.PRED.parent, reserve, game.LIMIT + VOTE_BYTES)
        data = gzip.compress(body, compresslevel=3, mtime=0)
        pin = hashlib.sha256(data).hexdigest()
    else:
        pin = digest(p.RAW)
    doc = game.receipt(job, board, drafts, training, prompts, raw, parts, pin)
    packed = d.encode(doc)
    if len(packed) > VOTE_BYTES:
        raise ValueError("Oversized response report")
    if not verify:
        write_once(p.RAW, data, False)
    if d.read(p.RAW, pin, game.LIMIT, packed=True) != raw:
        raise ValueError("Changed raw scores")
    write_once(p.PRED, packed, verify)
    check(job["plan"], digest(p.PRED))


def check(plan, picks):
    doc, _ = game.verify(plan, picks)
    if doc["job"] != inputs(plan, doc["job"]["fit"])[0]:
        raise ValueError("The inference code has changed")
    print(picks, doc["scores"], doc["checked"], doc["selected"], flush=True)
