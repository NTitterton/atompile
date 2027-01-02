"""Train both roles with isolated markers on the frozen shuffled practice set."""

from __future__ import annotations

import time
from pathlib import Path

import torch

from atompile.fetch import atomic_json, digest
from nanollm.posttrain import backbone
from nanollm.rival import league

from . import brake_audit as review
from . import brake_fit as run
from . import separate_cuts as enc
from . import shuffled_fit as baseline

o = enc.policy
p, d = enc.p, enc.d
fit, game = run.fit, run.game
CLI = Path("scripts/workshop/separate_fit.py")


prompts, preflight, workdirs = baseline.prompts, baseline.preflight, baseline.workdirs


def source():
    return {
        **enc.source(),
        baseline.__name__: digest(Path(baseline.__file__)),
        review.__name__: digest(Path(review.__file__)),
        __name__: digest(Path(__file__)),
        "separate_trainer": digest(CLI),
    }


def manifest(tokens, proof, ck):
    cfg = o.settings()["sources"]
    ticket = o.token_report(tokens)
    if ticket["source"] != enc.source():
        raise ValueError("Changed question reader or attention mask")
    if proof is not None:
        o.validate_probe(d.read(o.PROBE, proof), ticket, tokens)
    reference = d.read(o.original.FIT, cfg[str(o.original.FIT)])
    prior, groups, rows, bank, codec = baseline.manifest(ticket["original"], ticket["plan"], ck)
    # Check the earlier fit plan, never load its trained weights.
    if (
        prior != reference["plan"]
        or ticket["groups"]["train"] != groups["train"]
        or ticket["payoffs"] != prior["payoffs"]
        or prior["view"] != "shuffled"
    ):
        raise ValueError("Use the same examples, rewards, optimizer and seeds")
    plan = {
        **prior,
        "protocol": o.PIN,
        "prompts": tokens,
        "probe": proof,
        "comparison": cfg[str(o.original.FIT)],
        "source": source(),
    }
    return plan, ticket["groups"], rows, bank, codec


def confirmed(plan):
    if (
        not d.fingerprint(plan.get("probe"))
        or plan.get("protocol") != o.PIN
        or plan["source"] != source()
    ):
        raise ValueError("Check all 36 layers on practice data before training")
    ticket = o.token_report(plan["prompts"])
    o.validate_probe(d.read(o.PROBE, plan["probe"]), ticket, plan["prompts"])


def activation(net, context, check):
    plan, groups, rows, _, codec = context
    x = torch.empty((p.TRAIN, p.WIDTH, enc.prefix.DEPTH), device="cuda", dtype=torch.bfloat16)
    positions = torch.empty((p.TRAIN, p.COLS), device="cuda", dtype=torch.long)
    notes = {}
    for i, tokens, entry in prompts(plan, groups, rows, codec):
        block, note = enc.extract(net, tokens, entry, check)
        section = p.sections("train")[i]
        x[section].copy_(block)
        positions[section].copy_(tokens.lengths)
        notes[str(i)] = note
        del block
    if set(notes) != set(groups["train"]):
        raise ValueError("Incomplete activation groups")
    return fit.States(x, positions), notes


def stages(root, scores, job, seed, net, codec, states, table, base, canonical, check, cfg):
    torch.manual_seed(seed)
    models = enc.Player(net, codec), enc.Player(net, codec)
    results = {}
    anchors = None
    for phase in p.STAGES:
        if phase != "supervised":
            home = run.folder(root, seed, "supervised")
            run.load_pair(home, results["supervised"], models)
            if anchors is None:
                frozen = fit.fit.reader(home / "result.safetensors")["pair"]
                anchors = (frozen.cuda(), canonical)
        results[phase] = run.train_phase(
            root, scores, job, seed, phase, models, states, table, base, check, cfg, anchors
        )
    return results


def train(path, context, ck, *, reserve, guard=False):
    plan, _, _, bank, codec = context
    confirmed(plan)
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
            base = enc.Player(net, codec)
            canonical = run.final(base, states, check)
            base_pin = run.prior.write_tensor(root / "base.safetensors", {"base": canonical})
            job = run.prior.binding(digest(root / "plan.json"), notes, base_pin)
            outcome = {}
            for seed in p.SEEDS:
                check(force=True)
                outcome[str(seed)] = stages(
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
    confirmed(context[0])
    verified = baseline.audited(path, context)
    old = d.read(o.original.FIT, verified["plan"]["comparison"])
    if (
        verified["version"] != o.original.VERSION
        or verified["plan"] != context[0]
        or any(old[k] != verified[k] for k in ("rows", "steps", "adapters"))
    ):
        raise ValueError("Unexpected original schedule or ledger")
    return {**verified, "version": "separate-fit-1"}
