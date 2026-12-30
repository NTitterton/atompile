"""Independent chain predictions for the two compact rotors. Never open a load result."""

from __future__ import annotations

import re
from pathlib import Path

import torch

from . import single_players as p
from . import trim_exchange as t

q, task, enc, r = p.choices, p.task, p.enc, p.r
fp = task.a.fingerprint
QUERY = "f126299ef84dee4d1bcf6564fa69d2ccc829c0485a01ef41dfa817371141bf92"


def confirm_tokens(ids):
    if fp(ids) != QUERY:
        raise ValueError("Different token sequence for transfer")


def reference(pin):
    cfg, _ = t.inputs()
    plan, rows = t.frozen(pin)
    fit = cfg["sources"][str(r.FIT)]
    if p.MICRO != 8 or p.LAST != 32 or (enc.HEADER, enc.TAIL) != (127, 9):
        raise ValueError("Changed native batches")
    train = p.sealed(fit)
    panel = task.catalog(rows)
    stamp = dict(
        version="trim-policies-1",
        protocol=t.api.RULES,
        plan=pin,
        fit=fit,
        tokens=train["tokens"],
        source={
            m.__name__: t.digest(Path(m.__file__))
            for m in (t, t.api, p, q, enc, task, p.cache, r, r.model, p.blocks)
        },
        runner=t.digest(Path(__file__)),
        native_first=p.MICRO,
        native_last=p.LAST,
        labels=fp(list(panel.labels)),
        inputs=len(panel.labels) * 136,
    )
    return (stamp, plan, rows, panel, train)


def prepare(ck, panel):
    tokenizer = t.read(enc.TOKENS)["train"]
    codec, sha = enc.e.common.encoder(ck)
    header, tails, vocab = enc.encode(codec, panel, full=True)
    if (
        tokenizer["tokenizer"] != sha
        or tokenizer["revision"] != codec.revision
        or tokenizer["vocabulary"] != vocab
        or tokenizer["header"] != header[0].tolist()
    ):
        raise ValueError("Changed checkpoint or tokenizer")
    ids = torch.cat((header.expand(len(tails), -1), tails), dim=1)
    confirm_tokens(ids.tolist())
    return codec, ids


@torch.no_grad()
def evaluate(net, codec, ids, load, check):
    check(force=True)
    hidden = p.cache.prefill(net, ids, check, batch=p.MICRO)
    n = len(ids)
    check(force=True)
    if (
        hidden.shape != (n, 136, enc.DEPTH)
        or hidden.dtype != torch.bfloat16
        or not torch.isfinite(hidden).all()
    ):
        raise ValueError("Invalid full contexts")
    torch.manual_seed(r.SEEDS[0])
    model = r.model.Player(net, codec)
    scores = {}
    for name in ("base", "sectors", *q.ROLES):
        check(force=True)
        if name in q.ROLES:
            load(model, *q.ROLES[name])
        role = "tester" if q.READS[name] == 8 else "design"
        scores[name] = p.native(model, hidden, check, role).numpy().copy()
    return dict(
        native_sha256=enc.e.common.raw_digest(hidden),
        ids=ids.tolist(),
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        raw=q.encode(scores, n),
    )


def predict(plan, phase, ck, models, output, reserve):
    if (
        phase not in p.STAGES
        or models.is_symlink()
        or output.is_symlink()
        or output.resolve() == models.resolve()
    ):
        raise ValueError("Use separate fresh folders")
    stamp, _, _, panel, train = reference(plan)
    codec, ids = prepare(ck, panel)
    with p.league.lock(models, verify=True), p.league.lock(output, verify=False):
        if any(output.iterdir()):
            raise ValueError("Use a new output folder")
        p.cache.budget(output, reserve, 2_000_000)
        load = p.adapters(models, train)
        with p.blocks.Guard(mib=p.fit.CAP_MIB, reserve=p.fit.RESERVE, local=False) as check:
            net = p.blocks.Weights(p.backbone.checkpoint("gpt-oss", ck))
            data = evaluate(net, codec, ids, load, check)
        p.atomic_json(output / "run.json", dict(phase=phase, source=stamp, values=data))
    print(phase, data["native_sha256"], fp(data["raw"]), flush=True)


def summarize(ref, data):
    stamp, plan, rows, panel, _ = ref
    ids = data["ids"]
    head = t.read(enc.TOKENS)["train"]["header"]
    if (
        set(data) != {"ids", "native_sha256", "raw", "torch", "cuda"}
        or not re.fullmatch("[0-9a-f]{64}", data["native_sha256"])
        or len(ids) != len(panel.labels)
        or len(head) != enc.HEADER
        or any(
            len(row) != 136
            or row[:127] != head
            or row[-3:] != ids[0][-3:]
            or any(type(v) is not int or not 0 <= v < 201088 for v in row)
            for row in ids
        )
        or len({tuple(x) for x in ids}) != len(ids)
    ):
        raise ValueError("Missing or changed contexts")
    endpoints = t.api.endpoints(rows, data["raw"])
    choices = t.api.picks(plan, endpoints, t.read(t.CALIBRATION)["calibration"])
    return dict(**stamp, observations=data, digest=fp(data), policies=endpoints, choices=choices)


def collect(ref, first, second):
    if first.resolve() == second.resolve():
        raise ValueError("Need distinct predictions")
    results = []
    for root, phase in zip((first, second), p.STAGES, strict=True):
        path = root / "run.json"
        if root.is_symlink() or path.stat().st_size > 2_000_000:
            raise ValueError("Unexpected prediction size or location")
        item = t.read(path)
        if item["phase"] != phase or item["source"] != ref[0]:
            raise ValueError("Wrong program, phase or input")
        results.append(item["values"])
    if t.encode(results[0]) != t.encode(results[1]):
        raise ValueError("Repeat disagrees on tokens, states or logits")
    return summarize(ref, results[0])


def publish(plan, first, second, reserve, verify, ck):
    if t.PICKS.is_symlink() or t.PICKS.exists() != verify:
        raise ValueError("Use a fresh report for record and an existing one for verification")
    ref = reference(plan)
    outcome = collect(ref, first, second)
    _, ids = prepare(ck, ref[3])
    if ids.tolist() != outcome["observations"]["ids"]:
        raise ValueError("Retokenization disagrees")
    if not verify:
        p.cache.budget(t.PICKS.parent, reserve, 2_000_000)
    t.prior.storage.write_once(t.PICKS, t.encode(outcome), verify)


def locked(pin):
    if t.PICKS.is_symlink() or t.digest(t.PICKS) != pin:
        raise ValueError("Need exact, published nominations")
    outcome = t.read(t.PICKS)
    confirm_tokens(outcome["observations"]["ids"])
    ref = reference(outcome["plan"])
    if t.encode(summarize(ref, outcome["observations"])) != t.encode(outcome):
        raise ValueError("Changed nomination trace")
    return ref[1], outcome
