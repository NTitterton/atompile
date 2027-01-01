"""Read repair and diameter scores in both orders without the test labels."""

from __future__ import annotations

import gzip
import time
from pathlib import Path

import torch

from atompile import support_decisions as game
from atompile.fetch import atomic_json, digest
from nanollm.rival import league

from . import inspection_players as shared
from . import support_fit as run

p, enc = game.p, run.enc
BLOCK_BYTES = 695_000
VOTE_BYTES = 1_000_000


def sequence(job, reverse):
    groups = range(len(job["counts"]))
    return tuple(("test", i) for i in (reversed(groups) if reverse else groups))


def inputs(plan, fit):
    board, training, prompts = game.experiment(plan, fit)
    if training["plan"]["source"] != run.source() or tuple(
        (s.stop - s.start) * 4 for s in enc.partition(len(board["test"]))
    ) != game.sizes(len(board["test"])):
        raise ValueError("Use the audited fit and exact evaluation partition")
    job = dict(
        protocol=p.PIN,
        plan=plan,
        training=fit,
        counts=list(game.sizes(len(board["test"]))),
        code={
            __name__: digest(Path(__file__)),
            shared.__name__: digest(Path(shared.__file__)),
            **game.source(),
        },
    )
    return job, board, training, prompts


def weights(root, training):
    if root.is_symlink() or not root.is_dir():
        raise ValueError("Expected a local adapter folder")
    files = {}
    for role, phase, seed in game.MODELS:
        parent = run.folder(root, seed, phase)
        path = parent / (role + ".safetensors")
        pin = training["run"]["seeds"][str(seed)][phase]["adapters"][role]
        if parent.is_symlink() or path.is_symlink() or digest(path) != pin:
            raise ValueError("Different adapter for support menus")
        files[f"{role}-{phase}-{seed}"] = (path, pin)
    return files


@torch.no_grad()
def readouts(player, files, states, check, reverse):
    out = {}
    for name in game.order(reverse):
        check()
        if name == "base":
            shared.zero(player)
        else:
            path, pin = files[name]
            run.prior.restore(path, pin, player)
        out[name] = run.final(player, states, check).contiguous().cpu()
    return out


def paths(root, case, j, reverse):
    if case != "test" or type(j) is not int or not 0 <= j < len(game.sizes(p.CAPS["test"] * 2)):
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
        or note["order"] != game.order(reverse)
        or note["tensor"] != digest(path)
        or note["prefix"]["plan"]["mode"] != case
        or note["prefix"]["plan"]["part"] != j
    ):
        raise ValueError("Different inference plan")
    raw = game.pack({k: v.numpy() for k, v in run.fit.fit.reader(path).items()}, job["counts"][j])
    if game.stamp(raw) != note["scores"]:
        raise ValueError("Different raw readouts")
    return raw, note


def predict(root, models, ck, settings, *, reverse=False, reserve=10, guard=False):
    job, board, training, prompts = settings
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
        run.cache.budget(root, reserve, 0 if reverse else len(sequence(job, False)) * BLOCK_BYTES)
        league.ensure(root / "plan.json", job, verify=reverse)
        if reverse:
            for mode, k in sequence(job, False):
                from_disk(root, job, mode, k, False)
        elif any(paths(root, c, k, True)[1].exists() for c, k in sequence(job, False)):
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
            for case in ("test",):
                blocks = enc.chunks(codec, tokenizer, board["test"], case, reverse=reverse)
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
                    raw = game.pack({k: v.numpy() for k, v in values.items()}, job["counts"][i])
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
                        order=game.order(reverse),
                        scores=game.stamp(raw),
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


def collect(root, job, prompts):
    archive = {}
    reports = [[], []]
    if root.is_symlink() or run.fit.read(root / "plan.json") != job:
        raise ValueError("Wrong prediction root")
    for reverse in (False, True):
        for case, j in sequence(job, reverse):
            raw, note = from_disk(root, job, case, j, reverse)
            if reverse and raw != archive[str(j)]:
                raise ValueError("Changed inference records")
            archive[str(j)] = raw
            reports[int(reverse)].append(note)
    game.validate_runs(job, reports, archive, prompts)
    return archive, reports


def record(root, ck, settings, *, verify, reserve=10):
    job, board, training, prompts = settings
    if any(f.is_symlink() or f.exists() != verify for f in (p.PICKS, p.RAW)):
        raise ValueError("Record fresh submissions or verify existing ones")
    with league.lock(root, verify=True):
        raw, parts = collect(root, job, prompts)
    if verify:
        codec, tokenizer = enc.common.encoder(ck)
        if tokenizer != training["plan"]["tokenizer"]:
            raise ValueError("Changed tokenizer")
        for i, _, plan in enc.chunks(
            codec, tokenizer, board["test"], "test", reverse=True, exhaustive=True
        ):
            if plan != prompts["groups"]["test"][str(i)]:
                raise ValueError("Changed test prompts")
    body = p.encode(raw)
    if len(body) > game.LIMIT:
        raise ValueError("Unexpected archive size")
    if not verify:
        run.cache.budget(p.PICKS.parent, reserve, game.LIMIT + VOTE_BYTES)
        with p.RAW.open("xb") as stream:
            stream.write(gzip.compress(body, compresslevel=3, mtime=0))
    pin = digest(p.RAW)
    if game.read_archive(pin) != raw:
        raise ValueError("Different scores on disk")
    doc = dict(
        version="support-choices-1",
        job=job,
        archive=pin,
        runs=parts,
        scores=game.total(board),
        reader=game.source(),
        decisions=game.summary(board, raw),
    )
    packed = p.encode(doc)
    if len(packed) > VOTE_BYTES:
        raise ValueError("Unexpected submission size")
    if not verify:
        with p.PICKS.open("xb") as f:
            f.write(packed)
    if p.PICKS.read_bytes() != packed:
        raise ValueError("Changed prediction file")
    check(job["plan"], digest(p.PICKS))


def check(plan, picks):
    board, votes = game.verify(plan, picks)
    print(
        picks,
        len(board["test"]),
        game.total(board),
        len(votes["restoration"]),
        len(votes["diameter"]),
    )
