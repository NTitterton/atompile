"""Train a static worst-load designer and a designer facing an exact soft best reply."""

from __future__ import annotations

import math
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from atompile import best_reply as rule
from atompile.fetch import atomic_json, digest

from . import feedback_fit as old

f, r, b, fit = old.f, old.r, old.b, old.fit
N = rule.N
SPEC = "85693db2a7a25aa77a9cda637a3a08ffb29f78d07e15ae2910a6d394700130ff"
RULES = Path("configs/best-reply.json")
REPORT = Path("reports/best-reply-fit.json")
FITS = {rule.MODES[0]: f.REPORT, rule.MODES[1]: old.REPORT}
PARENTS = {"plain": "pair-trial", "informed": "load-feedback"}


def source():
    return {**old.source(), **b.a.modules(rule, rule.incentives), __name__: digest(Path(__file__))}


def settings():
    cfg = b.sweep.verify_file(RULES, SPEC)
    rule.check(cfg)
    earlier = r.enc.settings()
    if (
        any(earlier[k] != cfg[k] for k in ("designer_kl", "tester_kl", "batch"))
        or earlier["game_epochs"] != cfg["epochs"]
        or tuple(r.SEEDS) != rule.SEEDS
        or cfg["plan"] != digest(Path("reports/load-feedback-plan.json"))
        or cfg["training_audit"] != digest(Path("reports/load-incentives-training.json"))
    ):
        raise ValueError("Unmatched protocol")
    return cfg


def prepare(mode, labels, ck):
    cfg = settings()
    if mode not in rule.MODES:
        raise ValueError("Unknown prompt")
    report = b.sweep.verify_file(FITS[mode], cfg["earlier"][mode])
    run = report["run"]
    agent = f if mode == "plain" else old
    data = agent.inputs(labels, cfg["inputs"], cfg["tokens"][mode], ck)
    if (
        any(run[k] != v for k, v in data.plan.items())
        or len(data.targets) != 1024
        or run["parameters"] != fit.PARAMETERS
        or set(run["seeds"]) != set(map(str, rule.SEEDS))
        or run["prefix"]["plan"] != data.plan["prefix_plan"]
    ):
        raise ValueError("Unexpected supervised checkpoint or training arrays")
    return data, run


def experiment(mode, run):
    cfg = settings()
    return dict(
        version="reply-training-1",
        protocol=SPEC,
        mode=mode,
        source=source(),
        reference=cfg["earlier"][mode],
        training=cfg["inputs"],
        markers=cfg["tokens"][mode],
        prefix=run["prefix"]["sha256"],
        base=run["base"],
        anchors={k: v["files"]["supervised.safetensors"] for k, v in run["seeds"].items()},
    )


def losses(z, gain, anchor, role):
    """The tester acts on a distribution over trials, with no look at a sampled action."""
    if (
        role not in rule.ROLES
        or not len(z)
        or z.shape != (len(z), N)
        or z.dtype != torch.float64
        or gain.shape != (len(z), N, 8)
        or gain.dtype != torch.int64
        or anchor.shape != z.shape
        or anchor.dtype != z.dtype
    ):
        raise ValueError("Different best reply batch")
    lp = z.log_softmax(1)
    p = lp.exp()
    kl = (p * (lp - anchor.detach().log_softmax(1))).sum(1)
    pay = gain.double() / (2 * rule.g.c.DENOM * rule.g.SCALE)
    guaranteed = (p * pay.amin(2)).sum(1)
    cost = torch.zeros_like(guaranteed)
    reward = guaranteed
    if role == "reply":
        by_load = (p[:, :, None] * pay).sum(1)
        lq = (-by_load.detach() / rule.ADV).log_softmax(1)
        reward = (by_load * lq.exp()).sum(1)
        cost = (lq.exp() * (lq + math.log(8))).sum(1)
    return dict(
        loss=-reward - rule.ADV * cost + rule.PENALTY * kl,
        reward=reward.detach(),
        guaranteed=guaranteed.detach(),
        kl=kl.detach(),
        tester_kl=cost,
    )


def optimize(designer, base, cases, seed, role, check, anchor):
    cfg = r.enc.settings()
    opt = fit.optimizer(designer, "game")
    n = len(cases.states)
    history, trace = [], {}
    count = int((cases.states.lengths[:, -1] + 1).sum())
    for epoch in range(cfg["game_epochs"]):
        order = f.a.order(cfg, n, seed, epoch, False)
        saved, norms, stats = [], [], []
        for idx in order:
            check()
            ix = torch.as_tensor(idx, device=cases.offset.device)
            args = cases.states.take(ix)
            opt.zero_grad(set_to_none=True)
            with torch.no_grad():
                neutral = base(*args)
            raw = designer(*args)[:, :N]
            z = f.logits(raw - neutral[:, :N], cases.offset[ix])
            terms = losses(z, cases.gain[ix], anchor[ix], role)
            terms["loss"].mean().backward()
            norms.append(
                torch.nn.utils.clip_grad_norm_(
                    designer.trained(), cfg["clip"], error_if_nonfinite=True
                ).detach()
            )
            opt.step()
            saved.append(torch.cat([raw.detach(), neutral], 1))
            stats.append(torch.stack(list(terms.values()), 1).detach())
        rows, metrics = torch.cat(saved), torch.cat(stats)
        if not rows.isfinite().all() or not metrics.isfinite().all():
            raise ValueError("Nonfinite update")
        trace[f"{role}.epoch{epoch}"] = rows.cpu()
        item = dict(
            epoch=epoch + 1,
            updates=len(order),
            examples=n,
            order=b.a.stamp(order.tolist()),
            tokens=count,
            norms=[float(torch.stack(norms).double().mean())],
            **dict(zip(terms, metrics.mean(0).tolist(), strict=True)),
        )
        history.append(item)
        print(seed, role, item, flush=True)
    return history, trace


def prepared_weights(folder, data, run, seed):
    saved = run["seeds"][str(seed)]
    home = folder / str(seed)
    f.confirm(home, saved, seed, data.plan, run["prefix"]["sha256"])
    file = home / "supervised.safetensors"
    rating = fit.fit.reader(home / "scores.safetensors")["supervised"]
    return file, rating


def baseline(path, run):
    folder = path / "base.safetensors"
    if path.is_symlink() or folder.is_symlink() or digest(folder) != run["base"]:
        raise ValueError("Unmatched base training scores")
    values = fit.fit.reader(folder)
    if set(values) != {"base"}:
        raise ValueError("Missing reference")
    return values["base"]


def verify_seed(path, row, seed, plan):
    names = {x + ".safetensors" for x in (*rule.ROLES, "trace", "scores")}
    if (
        path.is_symlink()
        or row["seed"] != seed
        or row["training"] != b.a.stamp(plan)
        or row["anchor"] != plan["anchors"][str(seed)]
        or {p.name for p in path.iterdir()} != names | {"receipt.json"}
        or any(p.is_symlink() for p in path.iterdir())
        or fit.read(path / "receipt.json") != row
        or set(row["files"]) != names
        or any(digest(path / file) != sha for file, sha in row["files"].items())
    ):
        raise ValueError("Different reply checkpoint")
    shapes = r.validation.drive_package.shapes()
    for role in rule.ROLES:
        weights = fit.fit.reader(path / (role + ".safetensors"))
        if (
            set(weights) != set(shapes)
            or sum(v.numel() for v in weights.values()) != fit.PARAMETERS
            or any(not r.validation.values(weights[k], s).any() for k, s in shapes.items())
        ):
            raise ValueError("Changed low-rank factors")


def seed_run(path, seed, plan, data, run, originals, net, base, neutral, cases, check):
    home = path / str(seed)
    if home.is_symlink():
        raise ValueError("Linked output")
    if home.exists():
        row = fit.read(home / "receipt.json")
        verify_seed(home, row, seed, plan)
        return row
    start, prior = prepared_weights(originals, data, run, seed)
    anchor = f.logits(prior.to(neutral.device) - neutral[:, :N], cases.offset)
    trace, ratings, history = {}, {}, {}
    with TemporaryDirectory(dir=path, prefix=".training-") as work:
        folder = Path(work) / "checkpoint"
        folder.mkdir(mode=0o700)
        for role in rule.ROLES:
            torch.manual_seed(seed)
            player = f.Player(net, data.codec)
            r.reload_weights(player, start)
            before, _ = fit.score(net, player, cases.states, check)
            if not torch.equal(prior, before[:, :N].cpu()):
                raise ValueError("Changed supervised training logits")
            history[role], times = optimize(player, base, cases, seed, role, check, anchor)
            trace.update(times)
            target = folder / (role + ".safetensors")
            r.save(player.weights(), target)
            r.reload_weights(player, target)
            z, _ = fit.score(net, player, cases.states, check)
            ratings[role] = z[:, :N].contiguous().cpu()
            del player
        r.save(trace, folder / "trace.safetensors")
        r.save(ratings, folder / "scores.safetensors")
        row = dict(
            seed=seed,
            training=b.a.stamp(plan),
            anchor=digest(start),
            history=history,
            files={p.name: digest(p) for p in sorted(folder.iterdir())},
        )
        atomic_json(folder / "receipt.json", row)
        verify_seed(folder, row, seed, plan)
        folder.rename(home)
    return row


def train(mode, folder, prepared, saved, originals, ck, *, guard, reserve):
    data, run = prepared
    plan = experiment(mode, run)
    if len({x.resolve() for x in (folder, saved, originals)}) != 3 or any(
        p.is_symlink() for p in (folder, saved, originals)
    ):
        raise ValueError("Use isolated output, prefix and parent folders")
    with (
        r.league.lock(folder, verify=False),
        r.league.lock(saved, verify=True),
        r.league.lock(originals, verify=True),
    ):
        target = folder / "fit.json"
        if target.exists() or any(p.is_symlink() for p in folder.iterdir()):
            raise ValueError("Completed run or linked files")
        r.cache.budget(folder, reserve, 225_000_000)
        r.league.ensure(folder / "plan.json", plan, verify=False)
        prefix = old.q if mode == "informed" else r.enc
        hidden, record = prefix.read(saved, data.plan["prefix_plan"])
        if record != run["prefix"]:
            raise ValueError("Different training states")
        rewards = f.g.gains(data.measured, data.incumbent)
        with r.blocks.Guard(mib=fit.CAP_MIB, reserve=fit.RESERVE, local=guard) as check:
            net = r.blocks.Weights(r.backbone.checkpoint("gpt-oss", ck))
            games = f.Games(
                fit.States(hidden.cuda(), data.batch.lengths.cuda()),
                torch.as_tensor(data.targets, device="cuda"),
                torch.as_tensor(rewards, device="cuda"),
                torch.as_tensor(data.prior, device="cuda"),
            )
            start = time.monotonic()
            torch.manual_seed(rule.SEEDS[0])
            base = f.Player(net, data.codec)
            neutral, _ = fit.score(net, base, games.states, check)
            if not torch.equal(neutral.cpu(), baseline(originals, run)):
                raise ValueError("Different frozen checkpoint output")
            seeds = {}
            for seed in rule.SEEDS:
                check(force=True)
                seeds[str(seed)] = seed_run(
                    folder, seed, plan, data, run, originals, net, base, neutral, games, check
                )
            doc = dict(
                **plan,
                seeds=seeds,
                parameters=fit.PARAMETERS,
                resources=r.blocks.stats(),
                seconds=time.monotonic() - start,
            )
        atomic_json(target, doc)
