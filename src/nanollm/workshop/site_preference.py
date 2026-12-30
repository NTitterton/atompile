"""Run each fill description independently and keep all observed logits."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import torch

from atompile import site_preference as s
from atompile.fetch import digest

from . import trim_policies as live
from .tooth_scan import write_once

p, enc, task = live.p, live.enc, s.task
encode, fp = s.api.canonical, s.api.fingerprint
RULES = Path("configs/site-preference.json")
PLAN = Path("reports/site-queries.json")
SCORES = Path("reports/site-scores.json.gz")
OUTPUT = Path("reports/site-preference.json")
LIMIT = 9_000_000


def read(path):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > LIMIT:
        raise ValueError("Need a bounded input file")
    return json.loads(path.read_bytes())


def settings():
    config = read(RULES)
    if (
        digest(RULES) != s.RULES
        or any(Path(k).is_symlink() or digest(Path(k)) != v for k, v in config["sources"].items())
        or config["version"] != "site-preference-1"
        or config["codes"] != s.SITES
        or tuple(config["levels"]) != s.LEVELS
        or tuple(config["gain_ppm"]) != s.PPM
        or config["first"] != p.MICRO
        or config["last"] != p.LAST
        or config["policies"] != len(s.q.ROLES)
    ):
        raise ValueError("Changed position probe or inputs")
    return config


def context():
    cfg = settings()
    pins = cfg["sources"]
    tag = pins[str(p.r.FIT)]
    fit = p.sealed(tag)
    tests = enc.e.g.read(pins[str(enc.SPECS)])["test"]
    panel, observed = s.questions([r for _, r in tests])
    baseline = read(enc.TOKENS)["test"]
    stamp = dict(
        version="site-queries-1",
        rules=s.RULES,
        sources={
            m.__name__: digest(Path(m.__file__)) for m in (s, p.r, p.r.model, enc, p, live, p.cache)
        },
        runner=digest(Path(__file__)),
        fit=tag,
        labels=list(panel.labels),
        observed=observed,
        levels=list(s.LEVELS),
        revision=baseline["revision"],
        tokenizer=baseline["tokenizer"],
        micro=p.MICRO,
        last=p.LAST,
        tokens=cfg["tokens"],
        vocabulary=baseline["vocabulary"],
    )
    return panel, fit, stamp


def request(ck, ctx):
    panel, _, stamp = ctx
    codec, sha = enc.e.common.encoder(ck)
    prefix, tails, vocab = enc.encode(codec, panel, full=True)
    ids = torch.cat([prefix.expand(len(tails), -1), tails], dim=1)
    if (
        ids.numel() != stamp["tokens"]
        or sha != stamp["tokenizer"]
        or codec.revision != stamp["revision"]
        or vocab != stamp["vocabulary"]
        or prefix[0].tolist() != read(enc.TOKENS)["test"]["header"]
    ):
        raise ValueError("Different context, readout or checkpoint")
    info = dict(**stamp, header=prefix[0].tolist(), tails=tails.tolist(), inputs=fp(ids.tolist()))
    check_ids(info)
    return codec, ids, info


def check_ids(plan):
    tails = plan["tails"]
    head = plan["header"]
    if (
        not isinstance(tails, list)
        or len(tails) != s.SITES * len(s.PPM)
        or len(head) != 127
        or any(
            len(x) != 9 or any(type(v) is not int or not 0 <= v < 201088 for v in x) for x in tails
        )
        or len(set(map(tuple, tails))) != len(tails)
        or len(set(tuple(x[5:]) for x in tails)) != 1
        or len(set(tuple(x[:4]) for x in tails)) != s.SITES
        or len({x[4] for x in tails}) != len(s.LEVELS)
        or any(
            x[:4] != tails[8 * (i // 8)][:4] or x[4] != tails[i % 8][4] for i, x in enumerate(tails)
        )
        or fp([head + x for x in tails]) != plan["inputs"]
    ):
        raise ValueError("Unexpected change beyond the gain bin")


def frozen(pin):
    if not pin or digest(PLAN) != pin:
        raise ValueError("Need the frozen question set")
    ctx = context()
    info = read(PLAN)
    if any(info[k] != v for k, v in ctx[2].items()):
        raise ValueError("Different grid")
    check_ids(info)
    return ctx, info


def make(ck, repeat, reserve):
    if PLAN.is_symlink() or PLAN.exists() != repeat:
        raise ValueError("Use a new question file or verify an existing one")
    _, _, info = request(ck, context())
    if not repeat:
        p.cache.budget(PLAN.parent, reserve, 2_000_000)
    write_once(PLAN, encode(info), repeat)
    print(digest(PLAN), info["observed"], info["inputs"])


def predict(pin, phase, ck, models, root, reserve):
    dest = root / phase
    if (
        phase not in p.STAGES
        or any(x.is_symlink() for x in (root, dest, models))
        or dest.resolve() == models.resolve()
    ):
        raise ValueError("Use new prediction directories")
    ctx, info = frozen(pin)
    codec, ids, verified = request(ck, ctx)
    if verified != info:
        raise ValueError("Different probe requests")
    with p.league.lock(models, verify=True), p.league.lock(dest, verify=False):
        if any(dest.iterdir()):
            raise ValueError("Fresh run needed")
        p.cache.budget(dest, reserve, LIMIT)
        loader = p.adapters(models, ctx[1])
        with p.blocks.Guard(mib=p.fit.CAP_MIB, reserve=p.fit.RESERVE, local=False) as check:
            net = p.blocks.Weights(p.backbone.checkpoint("gpt-oss", ck))
            data = live.evaluate(net, codec, ids, loader, check)
        if fp(data.pop("ids")) != info["inputs"]:
            raise ValueError("Different applied inputs")
        values = dict(plan=pin, inputs=info["inputs"], **data)
        write_once(dest / "run.json", encode(dict(phase=phase, values=values)), False)
        print(phase, fp(values), data["native_sha256"])


def compare(root):
    results = []
    for k in p.STAGES:
        dest = root / k
        if root.is_symlink() or dest.is_symlink():
            raise ValueError("Separate experiment directories required")
        entry = read(dest / "run.json")
        if entry["phase"] != k:
            raise ValueError("Incorrect traversal")
        results.append(encode(entry["values"]))
    if results[0] != results[1]:
        raise ValueError("Different repeated scores")
    return results[0]


def check_values(data, pin, info):
    if (
        data["plan"] != pin
        or data["inputs"] != info["inputs"]
        or set(data) != {"raw", "torch", "cuda", "plan", "inputs", "native_sha256"}
        or len(data["native_sha256"]) != 64
        or any(c not in "0123456789abcdef" for c in data["native_sha256"])
    ):
        raise ValueError("Different grid or hidden-state identity")


def record(pin, root, mode, reserve):
    ctx, info = frozen(pin)
    if mode not in ("record", "verify", "check") or any(
        v.is_symlink() or v.exists() == (mode == "record") for v in (SCORES, OUTPUT)
    ):
        raise ValueError("Use a fresh report for record")
    if mode == "check":
        with gzip.open(SCORES, "rb") as stream:
            raw = stream.read(LIMIT + 1)
    else:
        raw = compare(root)
    if len(raw) > LIMIT:
        raise ValueError("Excessive scores")
    value = json.loads(raw)
    check_values(value, pin, info)
    grade = s.evaluate(ctx[0], value["raw"])
    if mode == "record":
        p.cache.budget(OUTPUT.parent, reserve, 2 * LIMIT)
        write_once(SCORES, gzip.compress(raw, mtime=0), False)
    with gzip.open(SCORES, "rb") as stream:
        if encode(value) != raw or stream.read(LIMIT + 1) != raw:
            raise ValueError("Changed archived scores")
    result = dict(
        version="site-preference-1",
        plan=pin,
        archive=digest(SCORES),
        rules=s.RULES,
        native_sha256=value["native_sha256"],
        **grade,
    )
    write_once(OUTPUT, encode(result), mode != "record")
    print(digest(OUTPUT), grade["primary"], grade["readouts"])
    return result
