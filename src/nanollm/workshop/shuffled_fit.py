"""Train shuffled markers and audit the derivatives in physical coordinates."""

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
from . import shuffled_cuts as enc

o = enc.policy
p, d = enc.p, enc.d
fit, game = run.fit, run.game
CLI = Path("scripts/workshop/shuffled_fit.py")


def source():
    return {
        **run.source(),
        **{m.__name__: digest(Path(m.__file__)) for m in (o, o.r, o.history, enc, review)},
        __name__: digest(Path(__file__)),
        "cli": digest(CLI),
    }


def manifest(tokens, questions, ck):
    links = o.settings()["sources"]
    original = d.read(p.FIT, links[str(p.FIT)])
    baseline, _, rows, physical, codec = run.manifest(links[str(p.TASKS)], links[str(p.TOKENS)], ck)
    if baseline != original["plan"]:
        raise ValueError("Different parent model, optimizer, data or training code")
    doc = d.read(o.TOKENS, tokens)
    if d.encode(doc) != d.encode(enc.encode_all(questions, ck, reverse=True)):
        raise ValueError("Input receipt changed")
    bank = o.table(physical)
    if d.stamp(o.task.pack(bank)) != doc["payoffs"]:
        raise ValueError("Training payoffs or marker order changed")
    plan = {
        **baseline,
        "protocol": o.PIN,
        "view": "shuffled",
        "questions": questions,
        "prompts": tokens,
        "reference": links[str(p.FIT)],
        "source": source(),
        "payoffs": doc["payoffs"],
    }
    return plan, doc["groups"], rows, bank, codec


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
    print(plan["view"], plan["model"], bank.shape, plan["payoffs"], flush=True)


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


def workdirs(path):
    if path.is_symlink():
        raise ValueError("Use an independent work directory")
    return path / "players", path / "readouts"


def train(path, context, ck, *, reserve, guard=False):
    plan, _, _, bank, codec = context
    root, scores = workdirs(path)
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
    root, scores = workdirs(path)
    with league.lock(root, verify=True), league.lock(scores, verify=True):
        if any(v.is_symlink() or any(f.is_symlink() for f in v.iterdir()) for v in (root, scores)):
            raise ValueError("Unexpected link in training output")
        return audit(root, scores, context)


def physical(z, index):
    """Read each player's displayed 0/1 logits back into physical order."""
    n = len(z)
    if (
        z.dtype != np.float32
        or z.shape != (n, 64)
        or not n
        or index.shape != (n, 2, 16)
        or index.dtype != np.int64
        or not (np.sort(index, axis=2) == np.arange(16)).all()
        or not np.isfinite(z).all()
    ):
        raise ValueError("Each row needs two players and two full permutations")
    shown = z.reshape(n, 2, 16, 2)
    out = np.empty_like(shown)
    out[np.arange(n)[:, None, None], np.arange(2)[None, :, None], index] = shown
    return out.reshape(n, 64)


def in_physical_order(values, maps):
    idx, grad, metrics, raw, base = values
    pairs = maps[idx]
    return idx, physical(grad, pairs), metrics, physical(raw, pairs), physical(base, pairs)


def second_pass(bank, root, readouts, seed, phase, record, cfg, anchors, maps):
    """Retain the original table and reorder the saved digits, including the references."""
    path = run.folder(root, seed, phase)
    trace = review.read(path / "history.safetensors")
    raw = review.read(run.folder(readouts, seed, phase).with_suffix(".safetensors"))
    ref = None if anchors is None else tuple(physical(z, maps) for z in anchors)
    checked = []
    for i, summary in enumerate(record["history"]):
        values = review.load_epoch(trace, raw, seed, phase, i, summary)
        checked.append(review.verify_epoch(in_physical_order(values, maps), bank, phase, cfg, ref))
    return dict(
        error=max(v for v, _ in checked),
        gradient_error=max(v for _, v in checked),
        epochs=len(checked),
    )


def audit(root, readouts, context):
    plan, groups, rows, bank, codec = context
    preflight(context)
    _, _, initial = o.task.locked(plan["inputs"])
    maps = o.indices("train", "shuffled")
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
            checked["physical"] = second_pass(
                initial, root, readouts, seed, phase, entry, cfg, anchors, maps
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
    result = dict(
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
    result["physical_error"] = max(x["physical"]["error"] for x in stages)
    result["physical_gradient_error"] = max(x["physical"]["gradient_error"] for x in stages)
    if (
        result["steps"] != 5040
        or result["adapters"] != 18
        or result["rows"] != 80640
        or sum(x["physical"]["epochs"] for x in stages) != 42
    ):
        raise ValueError("Incomplete shuffled comparison")
    return result
