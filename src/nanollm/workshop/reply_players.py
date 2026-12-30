"""Check the earlier logits and run each new designer on its own prompt."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch

from atompile import reply_actions as moves
from atompile.fetch import atomic_json, digest

from . import feedback_players as prior
from . import reply_audit as audit

model, rule = audit.model, audit.rule
r, f, fit, b = prior.r, prior.f, prior.fit, prior.b
PICKS = Path("reports/best-reply-choices.json")
LIMIT = 20_000_000


def source():
    return {
        **prior.source(),
        **model.source(),
        **b.a.modules(moves, audit, prior),
        __name__: digest(Path(__file__)),
    }


def sealed(pin, controls):
    cfg = model.settings()
    previous = b.sweep.verify_file(prior.PICKS, controls)
    parents, plan, contexts = prior.sealed(cfg["earlier"]["informed"], previous["tokens"])
    if (
        any(previous[k] != v for k, v in plan.items())
        or previous["original"] != cfg["earlier"]["plain"]
    ):
        raise ValueError("Different control run")
    prior.validate_runs(previous["runs"], plan, contexts)
    prior.moves.validated(previous["picks"])
    report = b.sweep.verify_file(model.REPORT, pin)
    if (
        report["version"] != "reply-fit-1"
        or report["protocol"] != model.SPEC
        or report["audit"] != digest(Path(audit.__file__))
        or report["parents"] != digest(Path(audit.prior.__file__))
        or report["objectives"] != digest(Path(rule.__file__))
        or set(report["modes"]) != set(rule.MODES)
    ):
        raise ValueError("Different fitted designers")
    rows = {}
    for mode in rule.MODES:
        info = report["modes"][mode]
        expected = model.experiment(mode, parents[mode])
        run = info["run"]
        if (
            any(run[k] != v for k, v in expected.items())
            or run["parameters"] != fit.PARAMETERS
            or set(run["seeds"]) != set(map(str, rule.SEEDS))
            or set(info["checks"]) != set(run["seeds"])
            or any(
                x["updates"] != 768
                or x["examples"] != 12288
                or not 0 <= x["max_mean_error"] <= 1e-8
                for x in info["checks"].values()
            )
        ):
            raise ValueError("Missing optimizer audit")
        rows[mode] = run
    decision = dict(
        version="best-reply-choices-1",
        protocol=model.SPEC,
        training=plan["training"],
        questions=moves.N,
        observations=plan["observations"],
        tokens=plan["tokens"],
        models=pin,
        controls=controls,
        source=source(),
    )
    return previous, parents, rows, decision, contexts


def loader(folder, mode, reference, run):
    plan = model.experiment(mode, reference)
    if (
        folder.is_symlink()
        or any(x.is_symlink() for x in folder.iterdir())
        or fit.read(folder / "fit.json") != run
        or fit.read(folder / "plan.json") != plan
    ):
        raise ValueError("Wrong weights")
    for s in rule.SEEDS:
        model.verify_seed(folder / str(s), run["seeds"][str(s)], s, plan)
    return r.enc.common.factors(folder, run)


@torch.no_grad()
def play(net, codec, states, check, original, new, mode):
    if len(states) != moves.N or mode not in rule.MODES:
        raise ValueError("Need every request")
    torch.manual_seed(rule.SEEDS[0])
    player = f.Player(net, codec)
    z = {}

    def score(name):
        check(force=True)
        x, _ = fit.score(net, player, states, check)
        z[name] = (x if name == "base" else x[:, : rule.N]).contiguous().cpu()
        print("scored", mode, name, len(x), flush=True)

    score("base")
    for s in rule.SEEDS:
        player.use(original(s, "supervised"))
        score(moves.anchor(mode, s))
        for role in rule.ROLES:
            player.use(new(s, role))
            score(moves.key(mode, s, role))
    return z


def compare_prefix(pair, previous):
    if any(pair[k] != previous[k] for k in ("plan", "sha256", "torch", "cuda")):
        raise ValueError("Changed prefix states or encoding")


def predict(root, output, ck, pin, controls, mode, *, reserve, guard):
    earlier, parents, rows, plan, contexts = sealed(pin, controls)
    original = root / (model.PARENTS[mode] + "-models")
    trained = root / "best-reply" / mode
    dirs = [original, trained, output]
    if (
        root.is_symlink()
        or any(p.is_symlink() for p in dirs)
        or len(set(p.resolve() for p in dirs)) != 3
        or any(p.resolve() in q.resolve().parents for p in dirs for q in dirs)
    ):
        raise ValueError("Use separate real folders")
    with (
        r.league.lock(original, verify=True),
        r.league.lock(trained, verify=True),
        r.league.lock(output, verify=False),
    ):
        if any(output.iterdir()):
            raise ValueError("Expected empty output")
        r.cache.budget(output, reserve, LIMIT)
        previous = prior.old.model_loader(original, parents[mode])
        new = loader(trained, mode, parents[mode], rows[mode])
        probes = prior.inputs.observations(plan["observations"])
        codec, batch, context = prior.inputs.context(ck, probes, plan["observations"], mode)
        if context != contexts[mode]:
            raise ValueError("Different prompt")
        with r.blocks.Guard(mib=fit.CAP_MIB, reserve=fit.RESERVE, local=guard) as check:
            start = time.monotonic()
            net = r.blocks.Weights(r.backbone.checkpoint("gpt-oss", ck))
            hidden, note = prior.q.extract(net, batch, context, check)
            compare_prefix(note, earlier["runs"][mode][0]["prefix"])
            states = fit.States(hidden.cuda(), batch.lengths.cuda())
            values = play(net, codec, states, check, previous, new, mode)
            seconds = time.monotonic() - start
            resources = r.blocks.stats()
        signatures = moves.signature({k: x.numpy() for k, x in values.items()}, mode)
        if any(
            signatures[k] != earlier["picks"]["scores"][mode][k] for k in moves.references(mode)
        ):
            raise ValueError("Different reference logits")
        target = output / "scores.safetensors"
        r.save(values, target)
        atomic_json(
            output / "run.json",
            dict(
                plan=plan,
                prompt=mode,
                prefix=note,
                scores=digest(target),
                seconds=seconds,
                resources=resources,
            ),
        )


def load(root, mode):
    path = root / mode
    target = path / "scores.safetensors"
    with r.league.lock(path, verify=True):
        if (
            root.is_symlink()
            or path.is_symlink()
            or any(x.is_symlink() for x in path.iterdir())
            or not target.is_file()
            or target.stat().st_size > LIMIT
        ):
            raise ValueError("Unexpected score path")
        info = fit.read(path / "run.json")
        if info["scores"] != digest(target) or info["prompt"] != mode:
            raise ValueError("Different logits")
        raw = {k: x.numpy() for k, x in fit.fit.reader(target).items()}
    return info, raw


def validate_runs(runs, plan, contexts, earlier):
    prior.validate_runs(runs, plan, contexts)
    for mode in rule.MODES:
        compare_prefix(runs[mode][0]["prefix"], earlier["runs"][mode][0]["prefix"])


def cross_check(raw, probes, picks):
    menus = prior.old.audit.decoder(probes)
    prior_score = torch.from_numpy(moves.g.prior(np.stack([c.max(1) for c, _ in menus]), 2))
    for mode in rule.MODES:
        x = raw[mode]
        base = torch.tensor(x["base"][:, : rule.N])
        for s in rule.SEEDS:
            for role in rule.ROLES:
                k = moves.key(mode, s, role)
                z = f.logits(torch.tensor(x[k]) - base, prior_score).numpy()
                if prior.old.audit.actions(z, menus).tolist() != picks["actions"][k]:
                    raise ValueError("Training decoder disagrees")


def record(paths, pin, controls, labels, *, verify):
    if len(paths) != 2 or paths[0].resolve() == paths[1].resolve():
        raise ValueError("Use two passes")
    earlier, _, _, plan, contexts = sealed(pin, controls)
    runs, values = {}, {}
    for mode in rule.MODES:
        first, x = load(paths[0], mode)
        second, y = load(paths[1], mode)
        if moves.signature(x, mode) != moves.signature(y, mode):
            raise ValueError("Different scores")
        runs[mode] = [first, second]
        values[mode] = x
    validate_runs(runs, plan, contexts, earlier)
    probes = prior.inputs.observations(plan["observations"])
    blocked, library = prior.training(labels, plan["training"])
    picks = moves.decode(values, earlier["picks"], probes, blocked, library)
    cross_check(values, probes, picks)
    result = dict(**plan, runs=runs, picks=picks)
    r.league.ensure(PICKS, result, verify=verify)
    print(PICKS, digest(PICKS), picks["logits"], flush=True)


def locked(pin):
    note = b.sweep.verify_file(PICKS, pin)
    earlier, _, _, plan, contexts = sealed(note["models"], note["controls"])
    if any(note[k] != v for k, v in plan.items()):
        raise ValueError("Different player submissions")
    validate_runs(note["runs"], plan, contexts, earlier)
    probes = prior.inputs.observations(plan["observations"])
    moves.verify(note["picks"], earlier["picks"], probes)
    return note, earlier, probes
