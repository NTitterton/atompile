"""A fixed challenge in the very same GPT-OSS-120B continuation used by Protected Starts."""

from __future__ import annotations

import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from atompile import one_challenge as rules
from atompile.fetch import atomic_json, digest
from nanollm.posttrain.encode import save
from nanollm.rival import league

from . import blocks, cache
from . import protected_fit as earlier

r = earlier.run
a = earlier.audit
fit = r.fit
p, g = rules.p, rules.g
read = fit.fit.reader


def training(root, run):
    if (
        root.is_symlink()
        or any(f.is_symlink() for f in root.iterdir())
        or fit.read(root / "fit.json") != run
    ):
        raise ValueError("Different original fit")
    for seed in r.SEEDS:
        r.confirm(
            root / str(seed),
            run["seeds"][str(seed)],
            seed,
            run["training"],
            run["prefix"]["sha256"],
        )
    return read(root / "base.safetensors")["base"]


def token_reference():
    rules.settings()
    return p.settings()["sources"][str(r.enc.TOKENS)]


def inputs(ck):
    data = earlier.inputs(token_reference(), ck)
    _, _, plan, _, raw, *_ = data
    baseline = fit.read(p.FIT)
    if any(baseline["run"][k] != v for k, v in plan.items()):
        raise ValueError("Changed training inputs")
    earlier.matched(baseline["run"], fit.read(r.FIT)["run"])
    changed = rules.fixed(raw)
    stamp = dict(
        version="one-challenge-training-1",
        study=rules.PIN,
        fit=digest(p.FIT),
        activations=baseline["run"]["prefix"]["sha256"],
        training=plan["training"],
        reward=g.stamp(changed.tolist()),
        condition=rules.CONDITION,
        source={
            **r.source(),
            __name__: digest(Path(__file__)),
            rules.__name__: digest(Path(rules.__file__)),
        },
    )
    return data, baseline["run"], changed, stamp


def identical(actual, expected):
    if set(actual) != set(expected) or any(
        x.dtype != expected[k].dtype
        or x.shape != expected[k].shape
        or not torch.equal(x.cpu(), expected[k].cpu())
        for k, x in actual.items()
    ):
        raise ValueError("Changed continuation under the original uniform tester")


def train_one(net, codec, source, folder, cases, fixed, seed, check, base, neutral):
    torch.manual_seed(seed)
    source = source / str(seed)
    designer = r.Player(net, codec)
    supervision = source / "supervised.safetensors"
    r.reload_weights(designer, supervision)
    scores = read(source / "scores.safetensors")
    z, _ = fit.score(net, designer, cases.states, check)
    identical({"scores": z[:, :64]}, {"scores": scores["supervised"]})
    anchor = r.adjusted(r.legal(z, cases.ids) - r.legal(neutral, cases.ids), cases.prior)
    # First use the original eight-condition payoff. Verify each batch and final weight.
    print("Uniform replay", seed, flush=True)
    _, control = r.optimize(designer, cases, seed, "direct", check, anchor=anchor, base=base)
    original = read(source / "trace.safetensors")
    identical(control, {k: v for k, v in original.items() if k.startswith("direct.")})
    identical(designer.weights(), read(source / "direct.safetensors"))
    trained, _ = fit.score(net, designer, cases.states, check)
    identical({"scores": trained[:, :64]}, {"scores": scores["direct"]})

    r.reload_weights(designer, supervision)
    print("Fixed challenger", seed, flush=True)
    history, trace = r.optimize(designer, fixed, seed, "direct", check, anchor=anchor, base=base)
    folder = folder / str(seed)
    folder.mkdir(mode=0o700)
    weights = folder / "fixed.safetensors"
    save(designer.weights(), weights)
    r.reload_weights(designer, weights)
    z, _ = fit.score(net, designer, cases.states, check)
    target = folder / "trace.safetensors"
    save(
        {**trace, "supervised": scores["supervised"], "final": z[:, :64].contiguous().cpu()}, target
    )
    return dict(
        seed=seed,
        weights=digest(weights),
        trace=digest(target),
        control=digest(source / "direct.safetensors"),
        teacher=digest(supervision),
        history=history,
        control_equal=True,
    )


def train(args, study):
    data, baseline, changed, stamp = study
    codec, batch, plan, _, raw, ids, prior, labels = data
    roots = (args.reference, args.cache, args.output)
    if any(
        x.is_symlink() or x.resolve().is_relative_to(y.resolve())
        for i, x in enumerate(roots)
        for j, y in enumerate(roots)
        if i != j
    ):
        raise ValueError("Use disjoint training, output and activation folders")
    with (
        league.lock(args.reference, verify=True),
        league.lock(args.cache, verify=True),
        league.lock(args.output, verify=False),
    ):
        if any(args.output.iterdir()):
            raise ValueError("Use an empty training path")
        cache.budget(args.output, args.reserve_gb, 24_000_000)
        frozen = training(args.reference, baseline)
        hidden, note = r.enc.read(args.cache, plan["prefix_plan"])
        if note["sha256"] != stamp["activations"]:
            raise ValueError("Wrong activations")
        atomic_json(args.output / "plan.json", stamp)
        with blocks.Guard(mib=fit.CAP_MIB, reserve=fit.RESERVE, local=args.guard_service) as check:
            net = blocks.Weights(r.backbone.checkpoint("gpt-oss", args.checkpoints))
            cases = r.Games(
                fit.States(hidden.cuda(), batch.lengths.cuda()),
                torch.as_tensor(labels, device="cuda"),
                torch.as_tensor(raw, device="cuda"),
                torch.as_tensor(ids, device="cuda"),
                torch.as_tensor(prior, device="cuda"),
            )
            fixed = replace(cases, payoff=torch.as_tensor(changed, device="cuda"))
            start = time.monotonic()
            torch.manual_seed(r.SEEDS[0])
            base = r.Player(net, codec)
            neutral, _ = fit.score(net, base, cases.states, check)
            identical({"base": neutral}, {"base": frozen})
            receipt = {}
            for seed in r.SEEDS:
                receipt[str(seed)] = train_one(
                    net,
                    codec,
                    args.reference,
                    args.output,
                    cases,
                    fixed,
                    seed,
                    check,
                    base,
                    neutral,
                )
            record = dict(
                **stamp,
                seeds=receipt,
                resources=blocks.stats(),
                seconds=time.monotonic() - start,
                control_steps=576,
                fixed_steps=576,
                parameters=fit.PARAMETERS,
            )
        atomic_json(args.output / "fit.json", record)


def replay(seed, history, trace, prior, payoff, anchor, positions, earlier_history):
    settings = r.enc.settings()
    n = len(prior)
    if (
        len(history) != settings["game_epochs"]
        or len(history) != 6
        or set(trace) != {f"direct.epoch{j}" for j in range(6)}
        or len(earlier_history) != len(history)
        or n != p.TRAIN
    ):
        raise ValueError("Missing a continuation epoch")
    err = 0.0
    for e, note in enumerate(history):
        batches = a.a.order(settings, n, seed, e, False)
        idx = batches.ravel()
        scores = a.values(trace[f"direct.epoch{e}"], (n, 96))
        diff = a.difference(scores[:, :48], scores[:, 48:])
        z = a.corrected(diff, prior[idx])
        metrics = a.replay(z, np.zeros((n, 8)), payoff[idx], anchor[idx], settings)
        del metrics["tester_loss"], metrics["tester_kl"]
        order = dict(
            epoch=e + 1,
            updates=len(batches),
            examples=n,
            order=g.stamp(batches.tolist()),
            tokens=int((positions[idx, -1] + 1).sum()),
        )
        if any(earlier_history[e][k] != v for k, v in order.items()):
            raise ValueError("Changed minibatch order")
        err = max(err, a.checks.compare(note, order, metrics, False))
    return dict(
        examples=n * len(history), steps=sum(h["updates"] for h in history), max_mean_error=err
    )


def files(root, stamp):
    if (
        root.is_symlink()
        or any(k.is_symlink() for k in root.iterdir())
        or fit.read(root / "plan.json") != stamp
    ):
        raise ValueError("Wrong continuation directory")
    receipt = fit.read(root / "fit.json")
    if (
        any(receipt[k] != v for k, v in stamp.items())
        or receipt["parameters"] != fit.PARAMETERS
        or set(receipt["seeds"]) != set(map(str, r.SEEDS))
    ):
        raise ValueError("Different continuation")
    seen = set()
    for seed in r.SEEDS:
        row = receipt["seeds"][str(seed)]
        sub = root / str(seed)
        if (
            row["seed"] != seed
            or row["control_equal"] is not True
            or row["weights"] in seen
            or row["weights"] in (row["control"], row["teacher"])
            or any(f.is_symlink() for f in sub.iterdir())
            or row["weights"] != digest(sub / "fixed.safetensors")
            or row["trace"] != digest(sub / "trace.safetensors")
        ):
            raise ValueError("Invalid, missing or unchanged checkpoint")
        seen.add(row["weights"])
    return receipt


def report(args, study):
    data, baseline, changed, stamp = study
    _, batch, _, _, _, ids, prior, gain = data
    checks = {}
    with league.lock(args.reference, verify=True), league.lock(args.output, verify=True):
        original = training(args.reference, baseline)
        neutral = np.take_along_axis(a.values(original, (p.TRAIN, 72)), ids, axis=1)

        def corrected(raw):
            legal = np.take_along_axis(a.values(raw, (p.TRAIN, 64)), ids, axis=1)
            return a.corrected(a.difference(legal, neutral), prior)

        receipt = files(args.output, stamp)
        for seed, row in receipt["seeds"].items():
            orig = baseline["seeds"][seed]
            reference = args.reference / seed
            if (
                row["control"] != orig["files"]["direct.safetensors"]
                or row["teacher"] != orig["files"]["supervised.safetensors"]
            ):
                raise ValueError("Wrong teacher or uniform replay")
            trace = read(args.output / seed / "trace.safetensors")
            start = trace.pop("supervised")
            final = corrected(trace.pop("final"))
            identical(
                {"scores": start}, {"scores": read(reference / "scores.safetensors")["supervised"]}
            )
            earlier_first = read(reference / "trace.safetensors")["direct.epoch0"][: p.GROUP]
            identical({"first": trace["direct.epoch0"][: p.GROUP]}, {"first": earlier_first})
            check = replay(
                int(seed),
                row["history"],
                trace,
                prior,
                changed,
                corrected(start),
                batch.lengths.numpy(),
                orig["history"]["direct"],
            )
            checks[seed] = dict(**check, policy=earlier.metrics(final, data[4], prior, gain))
            print(seed, checks[seed], flush=True)
    return dict(
        version="one-challenge-fit-1",
        study=rules.PIN,
        original=digest(p.FIT),
        recipe=stamp,
        run=receipt,
        checks=checks,
    )
