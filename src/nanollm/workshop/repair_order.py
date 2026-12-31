"""Run registered ensembles at the next installed drawing without any new outcomes."""

from __future__ import annotations

import gzip
import hashlib
import time
from pathlib import Path

import torch

from atompile.fetch import atomic_json, digest
from nanollm.posttrain import backbone
from nanollm.posttrain.encode import save
from nanollm.rival import league

from . import blocks, cache
from . import centered_loss as audit
from . import neighbor_players as old
from . import repair_series as t

r, fit, enc = audit.run, old.fit, old.enc
x, order, g = t.x, t.order, t.g
a = enc.old.a
s = t.search


def source():
    return {
        **old.source(),
        **r.source(),
        **a.modules(old, t, x, order, audit, x.ctr),
        __name__: digest(Path(__file__)),
    }


def sealed():
    t.pin(r.FIT, t.FIT_PIN)
    cfg = x.settings()
    _, previous = old.sealed(cfg["sources"][str(r.earlier.FIT)])
    new = s.load(r.FIT)
    if (
        new["version"] != "centered-fit-1"
        or new["study"] != x.PIN
        or new["audit"] != digest(Path(audit.__file__))
        or new["previous_fit"] != digest(r.earlier.FIT)
        or new["run"]["source"] != r.source()
        or any(
            new[k] != previous[k]
            for k in (
                "rules",
                "development",
                "prior",
                "tokens",
                "plan",
                "rows",
                "teacher",
                "training",
            )
        )
        or set(new["run"]["seeds"]) != set(map(str, order.SEEDS))
        or any(new["checks"][str(seed)]["steps"] != 512 for seed in order.SEEDS)
    ):
        raise ValueError("Different fitted models")
    audit.same_start(new["run"], previous["run"])
    return previous, new


def loaders(paths, studies):
    loads = {}
    for label, folder, study, code in zip(
        ("old", "new"), paths, studies, (r.earlier, r), strict=True
    ):
        if (
            any(item.is_symlink() for item in folder.iterdir())
            or fit.read(folder / "fit.json") != study["run"]
        ):
            raise ValueError("Different weights or training receipts")
        for seed in order.SEEDS:
            code.confirm(
                folder / str(seed),
                study["run"]["seeds"][str(seed)],
                seed,
                study["training"],
                study["run"]["prefix"]["sha256"],
            )
        loads[label] = enc.old.common.factors(folder, study["run"])
    return loads


def pad(batch, texts):
    """Tokenize distinct requests once, then repeat the first row of the last batch."""
    real = len(texts)
    padded = order.padded(texts)
    if (
        not real
        or batch.description["prompts"] != a.stamp(texts)
        or batch.ids.shape != (real, enc.old.WIDTH)
        or batch.lengths.shape != (real, enc.old.QUERY)
        or batch.description["unique"] != real
        or batch.description["longest"] != batch.description["shortest"]
    ):
        raise ValueError("Different tokenized inputs or lengths")
    if real == len(padded):
        return batch
    n = len(padded)
    perm = torch.tensor([*range(real), *([n - order.MICRO] * (n - real))], dtype=torch.long)
    ids = batch.ids.index_select(0, perm)
    positions = batch.lengths.index_select(0, perm)
    info = dict(batch.description)
    info.update(
        prompts=a.stamp(padded),
        rows=n,
        tokens=n * info["longest"],
        bytes=info["bytes"] // real * n,
        inputs=hashlib.sha256(ids.numpy().astype("<i8", copy=False).tobytes()).hexdigest(),
        positions=a.stamp(positions.tolist()),
    )
    return enc.old.prefix.Inputs(ids, positions, info)


def context_ok(ctx, identity, texts, training):
    original = training["run"]["prefix_plan"]
    earlier = original["tokens"]
    actual = ctx["tokens"]
    if (
        ctx["mode"] != "three-repairs"
        or ctx["study"] != x.PIN
        or ctx["turn"] != identity["attempt"]
        or ctx["observed"] != identity["observed"]
        or ctx["source"] != source()
        or ctx["prompts"] != g.stamp(order.padded(texts))
        or actual["prompts"] != a.stamp(order.padded(texts))
        or ctx["words"] != g.stamp(identity["words"])
        or actual["unique"] != identity["actual"]
        or actual["rows"] != identity["padded"]
        or any(
            ctx[k] != original[k] for k in ("revision", "tokenizer", "microbatch", "final_batch")
        )
        or any(
            actual[k] != earlier[k]
            for k in ("vocabulary", "longest", "shortest", "width", "offsets", "suffix")
        )
        or actual["tokens"] != identity["padded"] * earlier["longest"]
        or ctx["final_batch"] != order.MICRO
        or actual["bytes"] != actual["rows"] * enc.old.WIDTH * enc.old.prefix.DEPTH * 2
    ):
        raise ValueError("Different registered prompts, encoding or batch structure")


def inputs(ck, identity, texts, training, *, exhaustive=False):
    if not texts:
        return None, None, None
    codec, tokenizer = enc.old.common.encoder(ck)
    batch = pad(enc.old.tokenize(texts, codec, exhaustive=exhaustive), texts)
    ctx = dict(
        mode="three-repairs",
        study=x.PIN,
        turn=identity["attempt"],
        observed=identity["observed"],
        prompts=g.stamp(order.padded(texts)),
        words=g.stamp(identity["words"]),
        tokens=batch.description,
        revision=codec.revision,
        tokenizer=tokenizer,
        source=source(),
        microbatch=enc.old.MICRO,
        final_batch=enc.settings()["batch"],
    )
    context_ok(ctx, identity, texts, training)
    return codec, batch, ctx


def evaluate(net, codec, states, check, loaders, n):
    if (
        not 1 <= n <= len(states)
        or len(states) != (n + order.MICRO - 1) // order.MICRO * order.MICRO
    ):
        raise ValueError("Wrong number of real or padded queries")
    torch.manual_seed(order.SEEDS[0])
    player = r.Player(net, codec)
    results = {}
    for name in order.SCORES:
        check(force=True)
        if name != "base":
            family, role, seed = name.split("-")
            player.use(loaders[family](int(seed), role))
        z, _ = fit.score(net, player, states, check)
        if name != "base":
            z = z[:, 64:] if role == "tester" else z[:, :64]
        results[name] = z[:n].contiguous().cpu()
        print("scored", name, n, "padded", len(z), flush=True)
    order.extract({k: v.numpy() for k, v in results.items()}, n)
    return results


def predict(a, models, identity, texts):
    paths = (a.reference, a.models)
    folders = (*paths, a.output)
    if any(v.is_symlink() for v in folders) or any(
        a.resolve().is_relative_to(b.resolve())
        for i, a in enumerate(folders)
        for j, b in enumerate(folders)
        if i != j
    ):
        raise ValueError("Separate input and output directories")
    if not texts:
        print("No new questions")
        return
    with (
        league.lock(paths[0], verify=True),
        league.lock(paths[1], verify=True),
        league.lock(a.output, verify=False),
    ):
        if any(a.output.iterdir()):
            raise ValueError("Choose a fresh prediction folder")
        cache.budget(a.output, a.reserve_gb, 8_000_000)
        load = loaders(paths, models)
        codec, batch, ctx = inputs(a.checkpoints, identity, texts, models[1])
        with blocks.Guard(mib=fit.CAP_MIB, reserve=fit.RESERVE, local=a.guard_service) as check:
            net = blocks.Weights(backbone.checkpoint("gpt-oss", a.checkpoints))
            start = time.monotonic()
            states, info = enc.old.common.features(net, batch, ctx, check)
            outputs = evaluate(net, codec, states, check, load, len(texts))
            elapsed = time.monotonic() - start
            usage = blocks.stats()
        dest = a.output / "scores.safetensors"
        save(outputs, dest)
        atomic_json(
            a.output / "run.json",
            dict(
                **identity,
                prefix=info,
                source=source(),
                scores=digest(dest),
                raw=g.stamp({k: v.tolist() for k, v in outputs.items()}),
                seconds=elapsed,
                resources=usage,
            ),
        )


def pack(a, models, state, identity, texts):
    roots = a.output, a.repeat
    out = x.nominal(a.turn, True)
    tape = x.nominal(a.turn, True, True)
    verify = a.mode == "verify"
    if (
        any(k.is_symlink() for k in roots)
        or any(u.resolve().is_relative_to(v.resolve()) for u, v in (roots, roots[::-1]))
        or any(k.is_symlink() or k.exists() != verify for k in (out, tape))
    ):
        raise ValueError("Separate the two passes and record only once")
    runs = []
    scores = {}
    if texts:
        _, _, ctx = inputs(a.checkpoints, identity, texts, models[1], exhaustive=True)
        expectation = dict(**identity, source=source())
        pair = [old.original.previous(k, expectation, ctx) for k in roots]
        scores = old.original.match(*pair)
        runs = [record for record, _ in pair]
        if any(r["raw"] != g.stamp(scores) for r in runs):
            raise ValueError("Mismatched prediction payload")
    results, _ = t.ballot(state, a.turn, scores)
    body = t.encode(scores)
    if len(body) > t.SCORES:
        raise ValueError("Oversized raw predictions")
    cache.budget(tape.parent, a.reserve_gb, 2 * t.SCORES)
    if not verify:
        s.src.write_once(tape, gzip.compress(body, mtime=0), False)
    if t.encode(s.raw(tape, t.SCORES)) != body:
        raise ValueError("Wrong predictions in archive")
    doc = dict(**identity, **results, runs=runs, logits=t.pin(tape))
    s.src.write_once(out, t.encode(doc), verify)
    return t.pin(out)


def play(a):
    models = sealed()
    state = t.resume(a.plan, a.turn - 1, a.observed)
    identity, texts = t.transaction(state, a.turn)
    if a.mode == "tokens":
        _, _, ctx = inputs(a.checkpoints, identity, texts, models[1], exhaustive=True)
        print("inputs", len(texts), identity["padded"], g.stamp(ctx), flush=True)
        return
    if a.mode == "predict":
        predict(a, models, identity, texts)
        return
    checksum = a.picks if a.mode == "check" else pack(a, models, state, identity, texts)
    if not checksum:
        raise ValueError("Need the published choices")
    job = t.submitted(state, a.turn, checksum)
    for record in job["runs"]:
        if record["source"] != source():
            raise ValueError("Different submission code")
        context_ok(record["prefix"]["plan"], identity, texts, models[1])
    print(
        x.nominal(a.turn, True),
        checksum,
        len(texts),
        job["stats"]["logits"],
        len(job["new"]),
        flush=True,
    )
