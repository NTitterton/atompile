"""Apply all twelve Open Exchange adapters to the one missed-return drawing."""

from __future__ import annotations

import json
import re
from pathlib import Path

from atompile.fetch import digest

from . import return_exchange as inventory

task = inventory.task
CHOICES = Path("reports/exchange-choices.json")
ORIGINAL = "b4d5ce1536361d48f56b7d722c925ef342d7b0981da32741374ea65ccfc773ba"
TRAINED = "8559bb7a32e6927bd92a83aa331ec0c09e48436f373d905fedc144a94e60908e"
VIEWS = task.contest.t.VIEWS
PICKS = inventory.PICKS


def sources(plan):
    if CHOICES.is_symlink() or digest(CHOICES) != ORIGINAL:
        raise ValueError("Use the original linear control")
    prior = json.loads(CHOICES.read_bytes())
    if prior["fit"] != TRAINED:
        raise ValueError("Different training record")
    return inventory.frozen(plan), prior["linear"]


def query(row, view):
    prompt = task.game
    from atompile import exchange_prompt as words

    body = "".join(words.markers(row, view))
    return prompt.fingerprint([words.INSTRUCTION, [body]])


def receipt(row, view, note):
    if view not in VIEWS:
        raise ValueError("Need an original or reversed inventory")
    info = note["tokens"]
    if (
        info["rows"] != 1
        or info["trades"] != task.TOTAL
        or info["endpoints"] != len(row["chains"])
        or info["observations"] != query(row, view)
        or any(
            not re.fullmatch("[a-f0-9]{64}", k)
            for k in (note["prefix"], info["inputs"], info["positions"])
        )
    ):
        raise ValueError("Different query or saved prefix")
    return note


def decisions(plan, drawing, linear, notes, scores):
    row = task.inspect(drawing)
    if set(notes) != set(VIEWS) or set(scores) != set(VIEWS):
        raise ValueError("Incomplete pair of presentations")
    return dict(
        version="return-exchange-choices-1",
        protocol=task.RULES,
        inventory=plan,
        fit=TRAINED,
        control=ORIGINAL,
        player=digest(Path(__file__)),
        requests={view: receipt(row, view, notes[view]) for view in VIEWS},
        scores=scores,
        **task.nominate(row, linear, scores),
    )


def locked(plan, pin):
    drawing, linear = sources(plan)
    if PICKS.is_symlink() or digest(PICKS) != pin or PICKS.stat().st_size > 1_000_000:
        raise ValueError("Changed proposals")
    doc = json.loads(PICKS.read_bytes())
    result = decisions(plan, drawing, linear, doc["requests"], doc["scores"])
    inventory.storage.write_once(PICKS, inventory.canonical(result), True)
    return drawing, result


def submit(root, ck, plan, *, reverse=False, guard=False, reserve=10):
    from . import exchange_players as ep

    drawing, linear = sources(plan)
    row = drawing["row"]
    if PICKS.is_symlink() or PICKS.exists() != reverse:
        raise ValueError("Need a new recording or a saved repeat target")
    if not reverse:
        inventory.cp.BUDGET(PICKS.parent, reserve, 1_000_000)
    training = ep.sealed(TRAINED)
    run = training["run"]
    models = root / "models"
    if root.is_symlink() or models.is_symlink():
        raise ValueError("Use the actual weights directory")
    codec, tokenizer = ep.enc.common.encoder(ck)
    spec = run["prefix_plan"]
    if tokenizer != spec["tokenizer"] or codec.revision != spec["revision"]:
        raise ValueError("Tokenizer changed")
    requests, scores, batches = {}, {}, {}
    for view in VIEWS:
        x = ep.enc.tokenize([row], view, codec, full=True)
        if any(
            x.description[k] != spec["tokens"][k]
            for k in ("width", "queries", "vocabulary", "header")
        ) or x.description["observations"] != query(row, view):
            raise ValueError("Changed presentation or query vocabulary")
        batches[view] = x
    with ep.league.lock(models, verify=True):
        if ep.fit.read(models / "fit.json") != run:
            raise ValueError("Mismatched adapters")
        for seed in ep.t.SEEDS:
            ep.r.confirm(
                models / str(seed),
                run["seeds"][str(seed)],
                seed,
                training["training"],
                run["prefix"]["sha256"],
            )
        loader = ep.enc.common.factors(models, run)
        with ep.blocks.Guard(mib=ep.fit.CAP_MIB, reserve=ep.fit.RESERVE, local=guard) as check:
            net = ep.blocks.Weights(ep.backbone.checkpoint("gpt-oss", ck))
            for view in reversed(VIEWS) if reverse else VIEWS:
                batch = batches[view]
                hidden = ep.enc.cache.prefill(net, batch.ids, check, batch=1)
                ep.enc.validate(hidden, 1)
                requests[view] = dict(
                    tokens=batch.description, prefix=ep.enc.common.raw_digest(hidden)
                )
                states = ep.fit.States(hidden.cuda(), batch.lengths.cuda())
                data = ep.play(net, codec, states, check, loader)
                scores[view] = ep.choices.compact(
                    {name: z.numpy() for name, z in data.items()}, [row]
                )
    note = decisions(plan, drawing, linear, requests, scores)
    inventory.storage.write_once(PICKS, inventory.canonical(note), reverse)
    return digest(PICKS)
