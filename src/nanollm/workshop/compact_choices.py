"""Keep the Separate Cuts prompt and weights, with a compact key list for every marker."""

from __future__ import annotations

import gzip
import time
from contextlib import ExitStack

import torch

from atompile import compact_choices as study
from atompile.fetch import atomic_json, digest

from . import branch_attention as kernel
from . import marker_arithmetic as probe
from . import separate_choices as before
from .indexed_fields import write_once

run, league, trained = before.run, before.league, before.trained
paired, p, d = study.paired, study.p, study.d
paths, get, final, record = before.paths, before.get, before.final, before.record
enc = before.enc
cache, prefix, common, blocks = enc.cache, enc.prefix, enc.common, enc.blocks


def setup(ck, models, pin, arithmetic):
    expected = study.require(arithmetic, pin)
    if probe.source() != expected:
        raise ValueError("Use the same model runtime as the arithmetic check")
    old, *context = before.setup(ck, models, pin)
    job = dict(**old, **study.files_used(), arithmetic=arithmetic, runtime=expected)
    study.check_job(job, d.read(study.s.FIT, pin))
    return (job, *context)


def restored(hidden, view):
    if view not in study.s.VIEWS or hidden.ndim != 3 or hidden.shape[1] != p.WIDTH:
        raise ValueError("Use one packed context for each example")
    if view != "reversed":
        return hidden
    n, _, depth = hidden.shape
    rows = hidden[:, p.BASE : p.USED].reshape(n, p.COLS, p.STRIDE, depth)
    return torch.cat((hidden[:, : p.BASE], rows.flip(1).flatten(1, 2), hidden[:, p.USED :]), dim=1)


@torch.no_grad()
def prefill(net, ids, check, *, batch):
    """Keep only one frozen decoder layer on the GPU, just as in cache.prefill."""
    if batch != p.MICRO or ids.ndim != 2 or ids.shape[1] != p.WIDTH or len(ids) % batch:
        raise ValueError("Wrong prefix shape")
    check(force=True)
    x = cache.embed(net, ids)
    if x.shape != (*ids.shape, net.config.hidden_size) or not torch.isfinite(x[:1]).all():
        raise ValueError("Different input embeddings")
    groups = cache.microbatches(len(x), batch)
    for index in range(net.config.num_hidden_layers - 1):
        check(force=True)
        layer = net.layer(index)
        for group in groups:
            check()
            hidden = x[group].cuda()
            result = kernel.block(net, layer, hidden)
            if not torch.isfinite(result).all():
                raise ValueError(f"Nonfinite hidden state in block {index}")
            x[group].copy_(result)
            del hidden, result
        del layer
    return x


@torch.no_grad()
def extract(net, tokens, plan, check):
    t = time.monotonic()
    if net.config.num_hidden_layers != 36 or net.config.hidden_size != prefix.DEPTH:
        raise ValueError("Unexpected GPT-OSS architecture")
    hidden = prefill(net, tokens.ids, check, batch=plan["microbatch"])
    prefix.validate(hidden, len(tokens.ids))
    note = dict(
        plan=plan,
        aligned=common.raw_digest(restored(hidden, plan["view"])),
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        sha256=common.raw_digest(hidden),
        seconds=time.monotonic() - t,
        resources=blocks.stats(),
    )
    print("prefix", plan["mode"], note["sha256"], note["seconds"], flush=True)
    return hidden, note


def evaluate(root, job, groups, players, files, batch, index, reverse, net, player, check):
    path, record = paths(root, index, reverse)
    tokens, plan = batch
    if plan != groups[index] or len(tokens.ids) != plan["tokens"]["rows"]:
        raise ValueError("Different prompt tokens or group size")
    earlier = get(root, job, groups, players, index, False) if reverse else None
    if not record.exists():
        start = time.monotonic()
        hidden, note = extract(net, tokens, plan, check)
        states = run.fit.States(hidden.cuda(), tokens.lengths.cuda())
        del hidden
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
        if earlier and (
            earlier[0] != raw
            or any(earlier[1]["prefix"][k] != note[k] for k in ("sha256", "aligned"))
        ):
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
        actual[0] != earlier[0]
        or any(actual[1]["prefix"][k] != earlier[1]["prefix"][k] for k in ("sha256", "aligned"))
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
            player = kernel.Player(net, codec)
            for i in ids:
                evaluate(root, job, groups, players, files, make(i), i, reverse, net, player, check)
