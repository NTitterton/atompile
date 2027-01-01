"""Score both orderings. Control comparisons use fresh inference in the original groups."""

from __future__ import annotations

import time

import torch

from atompile import sign_controls as rules
from atompile.fetch import atomic_json, digest
from nanollm.rival import league

from . import evolved_players as evolved
from . import miss_players as miss
from . import sign_players as players

t, p = rules.t, rules.p
run, enc = players.run, players.enc


def shared(current, old, ids):
    """Demand exact full activations for each repeated input in both layouts."""
    k = len(p.SHIFTS)
    start = t.q.ROWS - len(ids)
    if len(current) != t.q.N or len(old) != rules.GROUP * k:
        raise ValueError("Wrong activation count")
    links = []
    for j, target in enumerate(ids, start):
        x, pos = current.take(slice(j * k, (j + 1) * k))
        y, ref = old.take(slice(target * k, (target + 1) * k))
        if not torch.equal(pos, ref) or not torch.equal(x.view(torch.uint8), y.view(torch.uint8)):
            raise ValueError(f"Different markers or activations for control {target}")
        links.append(enc.common.raw_digest(x.cpu()))
    return links


def pack(mixed, group, ids, expected):
    """The archive serves only as an assertion. Every returned value comes from the GPU."""
    a = t.pack(mixed)
    batch = t.c.pack(group, 0)
    if batch != expected:
        raise ValueError("Historical traversal failed to recover all 96 drawings")
    n = t.q.ROWS - len(ids)
    k = len(p.SHIFTS)
    combined = {}
    for key, values in mixed.items():
        z = values.copy()
        for j, target in enumerate(ids, n):
            z[j * k : (j + 1) * k] = group[key][target * k : (target + 1) * k]
        combined[key] = z
    return a, t.pack(combined), t.c.stamp(batch)


def inputs(study, pin, ck):
    board = rules.STUDIES[study].board(pin)
    module, source = (miss, "screen") if study == "miss" else (evolved, "search")
    doc, tokens, codec, training = module.prepare(ck, board["panel"][source])
    if p.encode(board) != p.encode(doc):
        raise ValueError("Changed registered questions")
    reference = rules.history(doc)
    old, ids, _, previous, _ = reference
    i, original, plan = next(enc.chunks(codec, doc["tokenizer"], old, "test", exhaustive=True))
    if i != 0 or plan != previous["plan"] or plan["microbatch"] != len(p.SHIFTS):
        raise ValueError("Changed historical contexts")
    k = len(p.SHIFTS)
    for j, target in enumerate(ids, t.q.ROWS - len(ids)):
        new, prior = slice(j * k, (j + 1) * k), slice(target * k, (target + 1) * k)
        if not torch.equal(tokens.ids[new], original.ids[prior]) or not torch.equal(
            tokens.lengths[new], original.lengths[prior]
        ):
            raise ValueError("Different control tokens")
    if study == "miss":
        rules.pilot(pin, doc)
    return doc, tokens, codec, training, reference, original


def compute(study, pin, data, files, net, reverse, check):
    doc, tokens, codec, _, reference, original = data
    _, ids, known, previous, _ = reference
    torch.manual_seed(p.SEEDS[0])
    player = run.Player(net, codec)
    start = time.monotonic()
    states, prefix = enc.common.features(net, tokens, t.context(pin, doc), check)
    values = players.readouts(player, files, states, check, reverse)
    mixed = {k: v.numpy() for k, v in values.items()}
    if study == "miss" and (t.pack(mixed), prefix["sha256"]) != rules.pilot(pin, doc):
        raise ValueError("Different pilot readout")
    baseline, prior = enc.common.features(net, original, previous["plan"], check)
    if prior["sha256"] != previous["sha256"]:
        raise ValueError("Different historical activations")
    links = shared(states, baseline, ids)
    fresh = players.readouts(player, files, baseline, check, reverse)
    a, b, h = pack(mixed, {k: v.numpy() for k, v in fresh.items()}, ids, known["0"])
    groups = dict(
        version="sign-groups-1",
        study=study,
        code=rules.source(),
        mixed=t.stamp(a),
        historical=h,
        prefix=prior,
        controls=ids,
        shared=links,
    )
    note = dict(
        prefix=prefix,
        order=t.c.order(reverse),
        raw=t.stamp(b),
        groups=groups,
        seconds=time.monotonic() - start,
    )
    return dict(mixed=a, scores=b, record=note)


def audit(study, pin, doc, reference, first, second):
    if first["mixed"] != second["mixed"] or first["scores"] != second["scores"]:
        raise ValueError("Traversals disagree")
    notes = [first["record"], second["record"]]
    return rules.bind(study, pin, doc, first["mixed"], first["scores"], notes, reference)


def predict(study, pin, root, models, ck, *, reverse=False, reserve=10, guard=False):
    if (
        root.is_symlink()
        or models.is_symlink()
        or root.resolve().is_relative_to(models.resolve())
        or models.resolve().is_relative_to(root.resolve())
    ):
        raise ValueError("Separate model and prediction directories")
    data = inputs(study, pin, ck)
    doc, _, _, training, reference, _ = data
    with league.lock(root, verify=False), league.lock(models, verify=True):
        if any(x.is_symlink() for x in root.iterdir()):
            raise ValueError("Unexpected link")
        run.cache.budget(root, reserve, 2 * t.LIMIT)
        files = players.weights(models, training)
        path = miss.where(root, reverse)
        first = miss.read(root, pin, doc, False) if reverse else None
        if not reverse and miss.where(root, True).exists():
            raise ValueError("Already started repeat")
        if path.exists():
            result = miss.read(root, pin, doc, reverse)
        else:
            with run.blocks.Guard(
                mib=run.fit.CAP_MIB, reserve=run.fit.RESERVE, local=guard
            ) as check:
                net = run.blocks.Weights(run.backbone.checkpoint("gpt-oss", ck))
                result = compute(study, pin, data, files, net, reverse, check)
                t.inspect(result["record"], pin, doc, reverse, result["scores"])
                atomic_json(path, result)
                if miss.read(root, pin, doc, reverse) != result:
                    raise ValueError("Changed local record")
        if reverse:
            audit(study, pin, doc, reference, first, result)
        print(path.name, result["record"]["raw"], result["record"]["seconds"], flush=True)


def record(study, pin, root, *, verify, reserve=10):
    api = rules.STUDIES[study]
    doc = api.board(pin)
    if root.is_symlink():
        raise ValueError("Unexpected link")
    with league.lock(root, verify=True):
        first, second = (miss.read(root, pin, doc, r) for r in (False, True))
    review = audit(study, pin, doc, rules.history(doc), first, second)
    receipt = api.receipt(pin, doc, first["scores"], [first["record"], second["record"]])
    dest = rules.CHOICES[study]
    extra = rules.report(study)
    if not verify:
        run.cache.budget(dest.parent, reserve, 2 * t.LIMIT)
        if dest.exists() or extra.exists():
            raise ValueError("Use fresh destinations")
    t.record(dest, receipt, verify)
    t.record(extra, dict(review, choices=digest(dest)), verify)
    comparison = review["comparison"]
    print(
        "original",
        review["original_group"],
        "new",
        review["retained"],
        "mixed differences",
        comparison["changed"],
        "of",
        comparison["total"],
    )
