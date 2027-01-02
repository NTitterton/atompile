"""Continue the three supervised adapter pairs on precisely matched coarse and fine games."""

from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import torch

from atompile import reward_audit as a
from atompile.fetch import atomic_json, digest

from . import brake_audit as audit
from . import brake_players as inference

r, p, run = a.r, a.p, audit.run
league, prior, fit = run.league, run.prior, run.fit
CLI = Path("scripts/workshop/reward_fit.py")


def checkpoint(root, seed):
    return run.folder(root, seed, "supervised")


def folder(root, seed, branch):
    if branch not in r.LAYERS or type(seed) is not int or seed not in p.SEEDS:
        raise ValueError("Unknown paired training branch")
    return root / f"{seed}-{branch}"


def provenance():
    return {
        **run.source(),
        **{m.__name__: digest(Path(m.__file__)) for m in (a, r, audit, inference)},
        __name__: digest(Path(__file__)),
        "cli": digest(CLI),
    }


def parents(root, previous):
    if (
        root.is_symlink()
        or digest(root / "base.safetensors") != previous["job"]["neutral"]
        or (root / "base.safetensors").is_symlink()
    ):
        raise ValueError("Changed base scores")
    inference.weights(root, {"run": previous})
    for seed in p.SEEDS:
        file = checkpoint(root, seed) / "result.safetensors"
        if (
            file.is_symlink()
            or digest(file) != previous["seeds"][str(seed)]["supervised"]["result"]
        ):
            raise ValueError("Wrong supervised score identity")


def manifest(pin, root, ck):
    spec = r.settings()
    inputs = spec["sources"]
    original = r.d.read(p.FIT, inputs[str(p.FIT)])
    plan, doc, rows, bank, codec = run.manifest(inputs[str(p.TASKS)], inputs[str(p.TOKENS)], ck)
    if r.d.encode(plan) != r.d.encode(original["plan"]):
        raise ValueError("Different parent recipe")
    parents(root, original["run"])
    panel, x, y = r.games(pin)
    chosen = panel["indices"]
    if [rows[i] for i in chosen] != panel["drawings"] or not np.array_equal(bank[chosen] * 2, x):
        raise ValueError("Different source questions")
    job = dict(
        version=a.VERSION,
        protocol=r.PIN,
        source=provenance(),
        fields=pin,
        previous=inputs[str(p.FIT)],
        examples=r.N,
        per_branch=a.UPDATES,
        presentations=a.TRACES,
        optimizer=plan["optimizer"],
        settings=spec["fit"],
        codes=r.d.stamp(panel["drawings"]),
        coarse=r.signature(x),
        fine=r.signature(y),
    )
    return job, original["run"], doc, rows, codec, chosen, {"coarse": x, "fine": y}


def optimize(states, values, models, base, check, seed, branch, cfg, anchor):
    opponent = branch.split("_")[1]
    if len(states) != r.N or values.shape != r.SHAPE or values.dtype != torch.float64:
        raise ValueError("Expected all paired cases")
    optimizers = [
        fit.optimizer(model, key) for model, key in zip(models, ("game", "tester"), strict=True)
    ]
    history = {}
    for epoch in range(r.EPOCHS):
        order = r.order(seed, epoch)
        records = {k: [] for k in ("raw", "gradients", "metrics", "norms")}
        for batch in order:
            check()
            idx = torch.as_tensor(batch, device=states.x.device)
            prompts = states.take(idx)
            with torch.no_grad():
                control = base(*prompts)
                control = torch.cat((control, control), 1)
                fixed = tuple(t[idx] for t in anchor)
            for opt in optimizers:
                opt.zero_grad(set_to_none=True)
            z = torch.cat([model(*prompts) for model in models], dim=1)
            z.retain_grad()
            rows = run.game.objectives(z, control, values[idx], cfg, opponent, anchors=fixed)
            rows[:, :2].mean(0).sum().backward()
            magnitude = [
                torch.nn.utils.clip_grad_norm_(
                    model.trained(), cfg["clip"], error_if_nonfinite=True
                )
                for model in models
            ]
            for opt in optimizers:
                opt.step()
            records["raw"].append(torch.cat((z.detach(), control), 1))
            records["gradients"].append(z.grad.detach())
            records["metrics"].append(rows.detach())
            records["norms"].append(torch.stack(magnitude).detach().unsqueeze(0))
        step = {name: torch.cat(rows).cpu() for name, rows in records.items()}
        step["order"] = torch.tensor(order, dtype=torch.int64)
        if not all(torch.isfinite(v).all() for v in step.values()):
            raise ValueError("Nonfinite training record")
        history.update({f"{epoch}.{key}": v for key, v in step.items()})
        print(
            seed,
            branch,
            epoch + 1,
            "of",
            r.EPOCHS,
            "mean score",
            float(step["metrics"][:, 2].mean()),
            flush=True,
        )
    return history


def advance(directory, seed, branch, job, states, values, base, models, anchor, cfg, check):
    home = folder(directory, seed, branch)
    if home.is_symlink():
        raise ValueError("Linked training directory")
    home.mkdir(mode=0o700, exist_ok=True)
    if any(q.is_symlink() for q in home.iterdir()):
        raise ValueError("Linked files")
    receipt = home / "receipt.json"
    if not receipt.exists():
        start = time.monotonic()
        trace = optimize(states, values, models, base, check, seed, branch, cfg, anchor)
        history = {k: v for k, v in trace.items() if not k.endswith(".raw")}
        raw = {k: v for k, v in trace.items() if k.endswith(".raw")}
        measured = run.score_pair(models, states, check)
        info = dict(
            job=job,
            phase=branch,
            seed=seed,
            adapters={
                role: prior.write_tensor(home / (role + ".safetensors"), model.weights())
                for role, model in zip(p.ROLES, models, strict=True)
            },
            trace=prior.write_tensor(home / "history.safetensors", history),
            raw=prior.write_tensor(home / "raw.safetensors", raw),
            result=prior.write_tensor(home / "result.safetensors", {"pair": measured}),
            seconds=time.monotonic() - start,
        )
        atomic_json(receipt, info)
    stage = run.complete(home, home / "raw.safetensors", job, seed, branch)
    with torch.no_grad():
        for model in models:
            for value in model.trained():
                value.zero_()
    run.load_pair(home, stage, models)
    if not torch.equal(
        run.score_pair(models, states, check).cpu(), audit.read(home / "result.safetensors")["pair"]
    ):
        raise ValueError("Changed logits after adapter reload")
    return stage


def start(parent, output, context, ck, reserve, guard):
    plan, previous, doc, rows, codec, subset, tables = context
    if (
        output.is_symlink()
        or parent.is_symlink()
        or output.resolve() == parent.resolve()
        or parent.resolve() in output.resolve().parents
        or output.resolve() in parent.resolve().parents
    ):
        raise ValueError("Keep the original checkpoints separate")
    with league.lock(parent, verify=True), league.lock(output, verify=False):
        started = time.monotonic()
        parents(parent, previous)
        run.cache.budget(output, reserve, 84_000_000)
        end = output / "fit.json"
        if end.exists() or any(t.is_symlink() for t in output.iterdir()):
            raise ValueError("Invalid folder or completed training run")
        league.ensure(output / "plan.json", plan, verify=False)
        job = digest(output / "plan.json")
        with run.blocks.Guard(mib=fit.CAP_MIB, reserve=fit.RESERVE, local=guard) as check:
            net = run.blocks.Weights(run.backbone.checkpoint("gpt-oss", ck))
            states, notes = run.activation(net, codec, rows, doc, check)
            if {k: v["sha256"] for k, v in notes.items()} != previous["job"]["activation"]:
                raise ValueError("Earlier activation did not replay")
            torch.manual_seed(p.SEEDS[0])
            base = run.Player(net, codec)
            canonical = run.final(base, states, check)
            known = audit.read(parent / "base.safetensors")["base"]
            if not torch.equal(canonical.cpu(), known):
                raise ValueError("Different original model")
            idx = torch.as_tensor(subset, device="cuda")
            practice = fit.States(*states.take(idx))
            outcomes = {}
            for seed in p.SEEDS:
                home = checkpoint(parent, seed)
                record = previous["seeds"][str(seed)]["supervised"]
                torch.manual_seed(seed)
                models = run.Player(net, codec), run.Player(net, codec)
                expected = audit.read(home / "result.safetensors")["pair"]
                ref = (expected[subset].cuda(), canonical[idx])
                stages = {}
                for branch in r.LAYERS:
                    check(force=True)
                    run.load_pair(home, record, models)
                    # The original grouping defines the fixed policy. Subsampling it
                    # before scoring could alter sparse expert routing.
                    if not torch.equal(run.score_pair(models, states, check).cpu(), expected):
                        raise ValueError("Different supervised parent")
                    kind = branch.split("_")[0]
                    values = torch.as_tensor(
                        tables[kind] / r.SCALE, device="cuda", dtype=torch.float64
                    )
                    stages[branch] = advance(
                        output,
                        seed,
                        branch,
                        job,
                        practice,
                        values,
                        base,
                        models,
                        ref,
                        plan["optimizer"],
                        check,
                    )
                outcomes[str(seed)] = stages
            info = dict(
                job=job,
                activation=previous["job"]["activation"],
                seeds=outcomes,
                seconds=time.monotonic() - started,
                resources=run.blocks.stats(),
            )
        atomic_json(end, info)
        print(end.name, digest(end), flush=True)


def replay_epoch(trace, raw, seed, branch, epoch, table, anchor, cfg):
    fields = {k: trace[f"{epoch}.{k}"] for k in ("order", "metrics", "gradients", "norms")}
    n, g = r.N, p.GROUP
    schedule = audit.array(fields["order"], (n // g, g), np.int64)
    if schedule.tolist() != r.order(seed, epoch):
        raise ValueError("Different optimizer batches")
    scores = audit.array(raw[f"{epoch}.raw"], (n, 2 * a.DIMS))
    grads = audit.array(fields["gradients"], (n, a.DIMS))
    norms = audit.array(fields["norms"], (n // g, 2))
    metrics = audit.array(fields["metrics"], (n, len(a.reference.LOSS)), np.float64)
    if np.any(norms < 0) or not np.all(norms.any(0)):
        raise ValueError("Silent player")
    diff = grad = 0.0
    for j, ids in enumerate(schedule):
        sl = slice(j * g, (j + 1) * g)
        values, control = np.hsplit(scores[sl], 2)
        expected, derivative = a.replay(
            table[ids], values, control, anchor[0][ids], anchor[1][ids], cfg, branch.split("_")[1]
        )
        diff = max(diff, float(np.abs(expected - metrics[sl]).max()))
        grad = max(grad, float(np.abs(derivative - grads[sl]).max()))
    if diff > audit.METRIC_TOL or grad > audit.GRAD_TOL:
        raise ValueError("A paired loss or digit derivative differs")
    return run.summary(epoch, fields), diff, grad


def assess(directory, job, seed, branch, coarse, fine, anchor, cfg, record):
    home = folder(directory, seed, branch)
    raw_path = home / "raw.safetensors"
    if home.is_symlink() or {v.name for v in home.iterdir()} != {
        "receipt.json",
        "result.safetensors",
        "history.safetensors",
        "raw.safetensors",
        *(role + ".safetensors" for role in p.ROLES),
    }:
        raise ValueError("Unexpected stage contents")
    info = run.complete(home, raw_path, job, seed, branch)
    if info != record or not math.isfinite(info["seconds"]) or info["seconds"] <= 0:
        raise ValueError("Changed continuation receipt")
    audit.adapters(home)
    records = audit.read(raw_path)
    trace = audit.read(home / "history.safetensors")
    outcome = audit.read(home / "result.safetensors")
    if set(outcome) != {"pair"} or len(trace) != 4 * r.EPOCHS or len(records) != r.EPOCHS:
        raise ValueError("Missing or extra stage outputs")
    score = audit.array(outcome["pair"], (r.N, a.DIMS))
    table = coarse if branch.startswith("coarse_") else fine
    history = []
    errors = []
    for i in range(r.EPOCHS):
        summary, loss, grad = replay_epoch(trace, records, seed, branch, i, table, anchor, cfg)
        history.append(summary)
        errors.append((loss, grad))
    return (
        records,
        score,
        dict(
            history=history,
            error=max(x for x, _ in errors),
            gradient_error=max(y for _, y in errors),
        ),
    )


def check_equal(baseline, records):
    for j in range(r.EPOCHS):
        key = f"{j}.raw"
        first, other = baseline[key], records[key]
        if not torch.equal(first[:, a.DIMS :], other[:, a.DIMS :]) or (
            j == 0 and not torch.equal(first[: p.GROUP], other[: p.GROUP])
        ):
            raise ValueError("Branches started from different scores or saw different batches")


def validate(parent, directory, context):
    plan, previous, doc, rows, codec, ids, bank = context
    job = digest(directory / "plan.json")
    report = fit.read(directory / "fit.json")
    if (
        fit.read(directory / "plan.json") != plan
        or report["job"] != job
        or report["activation"] != previous["job"]["activation"]
        or not math.isfinite(report["seconds"])
        or report["seconds"] <= 0
        or set(report["seeds"]) != set(map(str, p.SEEDS))
    ):
        raise ValueError("Different parent, plan or prefix")
    check_prompts(plan, doc, rows, codec)
    base = audit.scores(parent / "base.safetensors", "base")[ids]
    coarse, fine = bank["coarse"], bank["fine"]
    checks = {}
    unique = set()
    for seed in p.SEEDS:
        anchor = (audit.scores(checkpoint(parent, seed) / "result.safetensors", "pair")[ids], base)
        original = None
        if set(report["seeds"][str(seed)]) != set(r.LAYERS):
            raise ValueError("Expected matched branches")
        for branch in r.LAYERS:
            stored = report["seeds"][str(seed)][branch]
            values, _, check = assess(
                directory, job, seed, branch, coarse, fine, anchor, plan["optimizer"], stored
            )
            if original is None:
                original = values
            else:
                check_equal(original, values)
            unique.update(stored["adapters"].values())
            checks[f"{seed}-{branch}"] = check
    if len(unique) != 2 * len(checks):
        raise ValueError("Identical adapter files across branches")
    return dict(
        version=a.VERSION,
        plan=plan,
        run=report,
        checks=checks,
        adapters=len(unique),
        steps=a.UPDATES * len(checks),
        examples=a.TRACES,
        error=max(q["error"] for q in checks.values()),
        gradient_error=max(q["gradient_error"] for q in checks.values()),
    )


def check_prompts(plan, doc, rows, codec):
    groups = {
        str(i): entry for i, _, entry in run.enc.chunks(codec, doc["tokenizer"], rows, "train")
    }
    if groups != doc["groups"]["train"] or plan["protocol"] != r.PIN:
        raise ValueError("Different original prompts")
