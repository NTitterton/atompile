"""Replay fixed groups of digit queries in two orders, preserving batch membership."""

from __future__ import annotations

import gzip
import time
from contextlib import ExitStack
from pathlib import Path

import torch

from atompile import paired_queries as paired
from atompile.fetch import atomic_json, digest

from . import brake_players as trained
from .indexed_fields import write_once

d, p = paired.d, paired.p
run, league, enc = trained.run, trained.league, trained.enc


def sources():
    return {
        **run.source(),
        **{m.__name__: digest(Path(m.__file__)) for m in (paired, trained, trained.shared)},
        __name__: digest(Path(__file__)),
    }


def paths(root, index, reverse):
    if root.is_symlink() or type(index) is not int or not 0 <= index < 12:
        raise ValueError("Unexpected score group")
    key = ("reverse" if reverse else "forward") + f"-{index}"
    return root / (key + ".json.gz"), root / (key + ".json")


def get(root, job, groups, players, index, reverse):
    path, record = paths(root, index, reverse)
    if any(
        v.is_symlink() or not v.is_file() or v.stat().st_size > cap
        for v, cap in ((path, paired.BLOCK), (record, 75_000))
    ):
        raise ValueError("Unexpected response files")
    ticket = run.fit.read(record)
    raw = d.read(path, ticket["payload"], paired.BLOCK, packed=True)
    paired.validate(job, index, reverse, raw, ticket, players, groups[index])
    return raw, ticket


@torch.no_grad()
def final(player, states, check, reverse):
    pieces = {}
    for i in paired.offsets(len(states), reverse):
        check()
        x = player(*states.take(slice(i, i + p.GROUP)))
        if (
            x.dtype != torch.float32
            or x.shape != (p.GROUP, paired.WIDTH)
            or not torch.isfinite(x).all()
        ):
            raise ValueError("Unexpected digit scores")
        pieces[i] = x
    return torch.cat([pieces[j] for j in sorted(pieces)]).contiguous().cpu().numpy()


def evaluate(root, job, groups, players, files, batch, index, reverse, net, player, check):
    path, record = paths(root, index, reverse)
    tokens, plan = batch
    if plan != groups[index] or len(tokens.ids) != plan["tokens"]["rows"]:
        raise ValueError("Different prompt tokens or group size")
    earlier = get(root, job, groups, players, index, False) if reverse else None
    if not record.exists():
        start = time.monotonic()
        states, note = enc.common.features(net, tokens, plan, check)
        values = {}
        for key in paired.order(players, reverse):
            if key == "base":
                trained.shared.zero(player)
            else:
                role, source, pin = files[key]
                if (
                    role not in p.ROLES
                    or not key.startswith(role + "-")
                    or pin != job["weights"][key]
                ):
                    raise ValueError("Unexpected checkpoint for this player")
                run.prior.restore(source, pin, player)
            values[key] = final(player, states, check, reverse)
        raw = paired.pack(values, players, len(states))
        if earlier and (earlier[0] != raw or earlier[1]["prefix"]["sha256"] != note["sha256"]):
            raise ValueError("Scores or prefix changed between traversals")
        if path.is_symlink():
            raise ValueError("Unexpected score link")
        if path.exists():
            if d.read(path, digest(path), paired.BLOCK, packed=True) != raw:
                raise ValueError("Unfinished readout changed")
        else:
            write_once(path, gzip.compress(d.encode(raw), compresslevel=6, mtime=0), False)
        ticket = dict(
            job=d.stamp(job),
            index=index,
            reverse=reverse,
            players=paired.order(players, reverse),
            batches=paired.offsets(len(states), reverse),
            scores=d.stamp(raw),
            prefix=note,
            payload=digest(path),
            seconds=time.monotonic() - start,
        )
        atomic_json(record, ticket)
    actual = get(root, job, groups, players, index, reverse)
    if earlier and (
        actual[0] != earlier[0] or actual[1]["prefix"]["sha256"] != earlier[1]["prefix"]["sha256"]
    ):
        raise ValueError("Mismatched readouts after reload")
    print(
        index,
        "reverse" if reverse else "forward",
        actual[1]["seconds"],
        actual[1]["scores"],
        flush=True,
    )


def predict(root, models, ck, context, *, reverse=False, reserve=10, guard=False):
    job, groups, players, files, codec, make = context
    roots = [root, *models]
    if any(v.is_symlink() for v in roots) or any(
        a != b and (roots[a].resolve().is_relative_to(roots[b].resolve()))
        for a in range(len(roots))
        for b in range(len(roots))
    ):
        raise ValueError("Separate prediction and training folders required")
    if set(files) != set(players) - {"base"} or set(job["weights"]) != set(files):
        raise ValueError("Different set of players")
    with ExitStack() as stack:
        stack.enter_context(league.lock(root, verify=False))
        for directory in models:
            stack.enter_context(league.lock(directory, verify=True))
        if any(f.is_symlink() for f in root.iterdir()):
            raise ValueError("Linked response file")
        for name, (_, file, pin) in files.items():
            if (
                file.is_symlink()
                or file.parent.is_symlink()
                or digest(file) != pin
                or job["weights"][name] != pin
                or not any(file.resolve().is_relative_to(folder.resolve()) for folder in models)
            ):
                raise ValueError("Unverified weights")
        run.cache.budget(root, reserve, (paired.BLOCK + 100_000) * len(groups))
        league.ensure(root / "plan.json", job, verify=reverse)
        ids = paired.sequence(len(groups), reverse)
        if reverse:
            for i in ids:
                get(root, job, groups, players, i, False)
        elif any(paths(root, i, True)[1].exists() for i in ids):
            raise ValueError("Reverse readouts already present")
        with run.blocks.Guard(mib=run.fit.CAP_MIB, reserve=run.fit.RESERVE, local=guard) as check:
            net = run.blocks.Weights(run.backbone.checkpoint("gpt-oss", ck))
            torch.manual_seed(p.SEEDS[0])
            player = run.Player(net, codec)
            for i in ids:
                evaluate(root, job, groups, players, files, make(i), i, reverse, net, player, check)


def collect(root, job, groups, players):
    with league.lock(root, verify=True):
        if (
            root.is_symlink()
            or any(f.is_symlink() for f in root.iterdir())
            or run.fit.read(root / "plan.json") != job
        ):
            raise ValueError("Different prediction run")
        raw = {}
        checks = {}
        for reverse, name in enumerate(("forward", "reverse")):
            notes = {}
            for i in paired.sequence(len(groups), bool(reverse)):
                values, report = get(root, job, groups, players, i, bool(reverse))
                if reverse and values != raw[str(i)]:
                    raise ValueError("Score order mismatch")
                raw[str(i)] = values
                notes[str(i)] = report
            checks[name] = notes
        paired.verify(job, groups, players, raw, checks)
    return raw, checks


def record(root, context, report, tape, build, verify, reserve):
    if any(disk.is_symlink() or disk.exists() != verify for disk in (report, tape)):
        raise ValueError("Record with fresh paths or verify the existing pair")
    job, groups, players = context[:3]
    raw, checks = collect(root, job, groups, players)
    packed = d.encode(raw)
    if len(packed) > paired.LIMIT:
        raise ValueError("Score archive exceeds byte allowance")
    if not verify:
        run.cache.budget(tape.parent, reserve, paired.LIMIT + d.LIMIT)
        write_once(tape, gzip.compress(packed, compresslevel=6, mtime=0), False)
    sha = digest(tape)
    if d.read(tape, sha, paired.LIMIT, packed=True) != raw:
        raise ValueError("Different exported score tape")
    doc = build(job, groups, raw, checks, sha)
    if len(d.encode(doc)) > d.LIMIT:
        raise ValueError("Excessive receipt")
    write_once(report, d.encode(doc), verify)
    print(report, digest(report), sha, flush=True)
