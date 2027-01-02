"""Give both presentations the full Two Cuts training budget with identical payoffs."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch

from atompile.fetch import atomic_json, digest
from nanollm.posttrain import backbone
from nanollm.rival import league

from . import brake_audit as review
from . import brake_fit as run
from . import outer_pairs as enc

o = enc.outer
p, d = enc.p, enc.d
fit, game = run.fit, run.game
CLI = Path("scripts/workshop/outer_training.py")


def source():
    return {
        **run.source(),
        **{m.__name__: digest(Path(m.__file__)) for m in (o, o.reward, o.fine, enc, review)},
        __name__: digest(Path(__file__)),
        "cli": digest(CLI),
    }


def validate_ticket(doc, view, questions, tokenizer):
    if (
        view not in o.VIEWS
        or doc["version"] != o.VERSION
        or doc["protocol"] != o.PIN
        or doc["questions"] != questions
        or doc["tokenizer"] != tokenizer
        or set(doc["groups"]) != set(o.VIEWS)
        or doc["nonpad"] != 2 * (p.TRAIN + p.TEST) * p.USED
        or doc["markers"] != 2 * (p.TRAIN + p.TEST) * p.COLS
    ):
        raise ValueError("Incompatible input ticket")
    changes = {}
    for v in o.VIEWS:
        if set(doc["groups"][v]) != set(o.SPLITS):
            raise ValueError("Wrong partitions")
        for k in o.SPLITS:
            entries = doc["groups"][v][k]
            if set(entries) != {str(i) for i in range(len(p.PARTS[k]))}:
                raise ValueError("Unexpected groups")
            for i, n in enumerate(p.PARTS[k]):
                note = entries[str(i)]
                if (
                    note["mode"] != k
                    or note["view"] != v
                    or note["part"] != i
                    or note["protocol"] != o.PIN
                    or note["tokens"]["rows"] != n
                    or note["tokenizer"] != tokenizer
                    or note["source"][enc.__name__] != digest(Path(enc.__file__))
                ):
                    raise ValueError("Crossed input groups")
                changes[f"{k}-{i}"] = [o.BASE + o.STRIDE * j + q for j in range(16) for q in (4, 7)]
    if doc["changes"] != changes:
        raise ValueError("Different marker positions")
    return doc["groups"][view]


def manifest(view, tokens, questions, fine, ck):
    condition = o.gate(fine)
    if not condition["proceed"]:
        raise ValueError("Suspend training under the registered numerical rule")
    cfg = p.settings()
    spec = o.settings()
    tasks = spec["sources"][str(p.TASKS)]
    lesson, drafts, bank = enc.tasks.locked(tasks, deep=True)
    if (
        lesson["design"] != spec["sources"][str(d.PLAN)]
        or lesson["training"] != spec["sources"][str(d.FIT)]
    ):
        raise ValueError("Different training tables")
    doc = d.read(o.TOKENS, tokens)
    codec, tokenizer = enc.common.encoder(ck)
    groups = validate_ticket(doc, view, questions, tokenizer)
    test = o.reward.fresh(questions)
    if (
        any(
            groups["test"][str(i)]["drafts"] != d.stamp(test[part])
            for i, part in enumerate(p.sections("test"))
        )
        or codec.revision != p.REVISION
    ):
        raise ValueError("Different question list or model")
    plan = dict(
        protocol=o.PIN,
        view=view,
        condition=condition,
        inputs=tasks,
        prompts=tokens,
        questions=questions,
        design=lesson["design"],
        training=lesson["training"],
        tokenizer=tokenizer,
        revision=codec.revision,
        model="gpt-oss",
        adapter=cfg["adapter"],
        optimizer=p.hyperparameters(cfg),
        examples=p.TRAIN,
        contexts=p.TRAIN,
        roles=list(p.ROLES),
        phases=list(p.STAGES),
        metrics=list(run.cpu.LOSS),
        parameters_per_player=fit.PARAMETERS,
        source=source(),
    )
    return plan, groups, drafts["train"], bank, codec


def prompts(plan, groups, rows, codec):
    for i, tokens, entry in enc.chunks(codec, plan["tokenizer"], rows, "train", plan["view"]):
        if entry != groups["train"][str(i)]:
            raise ValueError("Training tokens do not match the locked inputs")
        yield i, tokens, entry


def preflight(context):
    plan, groups, rows, bank, codec = context
    recovered = {str(i): entry for i, _, entry in prompts(plan, groups, rows, codec)}
    if recovered != groups["train"] or bank.shape != (p.TRAIN, p.COLS, p.COLS):
        raise ValueError("Missing training groups or payoffs")
    print(plan["view"], plan["model"], bank.shape, plan["condition"], flush=True)


def activation(net, context, check):
    plan, groups, rows, _, codec = context
    x = torch.empty((p.TRAIN, p.WIDTH, enc.prefix.DEPTH), device="cuda", dtype=torch.bfloat16)
    positions = torch.empty((p.TRAIN, p.COLS), device="cuda", dtype=torch.long)
    notes = {}
    for i, tokens, entry in prompts(plan, groups, rows, codec):
        block, note = enc.common.extract(net, tokens, entry, check)
        section = p.sections("train")[i]
        x[section].copy_(block)
        positions[section].copy_(tokens.lengths)
        notes[str(i)] = note
        del block
    if set(notes) != set(groups["train"]):
        raise ValueError("Incomplete activation groups")
    return fit.States(x, positions), notes


def workdirs(path, view):
    if view not in o.VIEWS or path.is_symlink() or (path / view).is_symlink():
        raise ValueError("Use an independent directory for each presentation")
    return path / view / "players", path / view / "readouts"


def train(path, context, ck, *, reserve, guard=False):
    plan, _, _, bank, codec = context
    root, scores = workdirs(path, plan["view"])
    start = time.monotonic()
    if root.is_symlink() or scores.is_symlink() or root.resolve() == scores.resolve():
        raise ValueError("Real distinct directories required")
    with league.lock(root, verify=False), league.lock(scores, verify=False):
        run.storage(root, scores, reserve, reserve)
        result = root / "fit.json"
        if result.exists():
            raise FileExistsError("Training is complete. Use the audit command.")
        league.ensure(root / "plan.json", plan, verify=False)
        with run.blocks.Guard(mib=fit.CAP_MIB, reserve=fit.RESERVE, local=guard) as check:
            net = run.blocks.Weights(backbone.checkpoint("gpt-oss", ck))
            states, notes = activation(net, context, check)
            table = game.tensors(bank, "cuda")
            torch.manual_seed(p.SEEDS[0])
            base = run.Player(net, codec)
            canonical = run.final(base, states, check)
            base_pin = run.prior.write_tensor(root / "base.safetensors", {"base": canonical})
            job = run.prior.binding(digest(root / "plan.json"), notes, base_pin)
            outcome = {}
            for seed in p.SEEDS:
                check(force=True)
                outcome[str(seed)] = run.stages(
                    root,
                    scores,
                    job,
                    seed,
                    net,
                    codec,
                    states,
                    table,
                    base,
                    canonical,
                    check,
                    plan["optimizer"],
                )
            report = dict(
                job=job,
                parts=notes,
                seeds=outcome,
                resources=run.blocks.stats(),
                seconds=time.monotonic() - start,
            )
        atomic_json(result, report)
        print(result.name, digest(result), flush=True)


def audited(path, context):
    root, scores = workdirs(path, context[0]["view"])
    with league.lock(root, verify=True), league.lock(scores, verify=True):
        if any(v.is_symlink() or any(f.is_symlink() for f in v.iterdir()) for v in (root, scores)):
            raise ValueError("Unexpected link in training output")
        return audit(root, scores, context)


def audit(root, readouts, context):
    plan, groups, rows, bank, codec = context
    preflight(context)
    trace = run.fit.read(root / "fit.json")
    notes = trace["parts"]
    if (
        run.fit.read(root / "plan.json") != plan
        or set(notes) != set(groups["train"])
        or any(notes[k]["plan"] != entry for k, entry in groups["train"].items())
        or set(trace["seeds"]) != {str(s) for s in p.SEEDS}
    ):
        raise ValueError("Changed training plan")
    base = root / "base.safetensors"
    job = run.prior.binding(digest(root / "plan.json"), notes, digest(base))
    if trace["job"] != job:
        raise ValueError("Mismatched activations or baseline")
    neutral = review.scores(base, "base")
    if not np.array_equal(*np.split(neutral, 2, axis=1)):
        raise ValueError("Unshared base readout")
    cfg = plan["optimizer"]
    log = {}
    keys = set()
    for seed in p.SEEDS:
        records = trace["seeds"][str(seed)]
        if set(records) != set(p.STAGES):
            raise ValueError("Missing phase")
        output = {}
        anchors = None
        for phase in p.STAGES:
            entry = records[phase]
            checked, final = review.inspect_phase(
                bank, root, readouts, job, seed, phase, entry, cfg, anchors
            )
            keys.update(entry["adapters"].values())
            output[phase] = checked
            if phase == "supervised":
                anchors = final, neutral
        output["reference"] = review.consistency(root, readouts, seed, cfg)
        log[str(seed)] = output
    if len(keys) != len(p.SEEDS) * len(p.STAGES) * len(run.ROLES):
        raise ValueError("Expected distinct adapters")
    stages = [s[f] for s in log.values() for f in p.STAGES]
    return dict(
        version=o.VERSION,
        plan=plan,
        run=trace,
        audit=digest(Path(review.__file__)),
        checks=log,
        steps=sum(x["steps"] for x in stages),
        rows=sum(x["rows"] for x in stages),
        adapters=len(keys),
        error=max(x["error"] for x in stages),
        gradient_error=max(x["gradient_error"] for x in stages),
    )


def pair(results):
    if set(results) != set(o.VIEWS):
        raise ValueError("Both fits required")
    first, second = [results[k]["plan"] for k in o.VIEWS]
    if first | dict(view="visible") != second:
        raise ValueError("Mismatched game protocol")
    pins = set()
    baseline = set()
    for view, item in results.items():
        plan = item["plan"]
        if (
            plan["view"] != view
            or not plan["condition"]["proceed"]
            or plan["protocol"] != o.PIN
            or plan["parameters_per_player"] != fit.PARAMETERS
            or item["version"] != o.VERSION
            or (item["steps"], item["rows"], item["adapters"]) != (5040, 80640, 18)
            or not 0 <= item["error"] <= review.METRIC_TOL
            or not 0 <= item["gradient_error"] <= review.GRAD_TOL
        ):
            raise ValueError("Incomplete training or loss replay")
        baseline.add(item["run"]["job"]["neutral"])
        for seed in p.SEEDS:
            for phase in p.STAGES:
                record = item["run"]["seeds"][str(seed)][phase]
                pins.update(record["adapters"][role] for role in p.ROLES)
    if len(pins) != 36 or len(baseline) != 2 or not all(map(d.fingerprint, pins | baseline)):
        raise ValueError("Duplicate or missing checkpoints")
    return dict(
        version=o.VERSION,
        protocol=o.PIN,
        views=results,
        adapters=len(pins),
        steps=sum(v["steps"] for v in results.values()),
        rows=sum(v["rows"] for v in results.values()),
        condition=first["condition"],
        prompts=first["prompts"],
        questions=first["questions"],
    )
