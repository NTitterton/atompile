"""Score all bare cut markers with the released GPT-OSS-120B endpoint policies."""

from __future__ import annotations

import re
from pathlib import Path

import torch

from atompile import cut_deletions as choose
from atompile.fetch import digest

from . import four_cuts as study
from . import limited_package as pkg
from . import limited_player as lp

p = lp.p
enc, r = p.enc, p.r
rules = study.rule
encode = study.transfer.encode
STAGES = ("first", "repeat")


def stamp(plan):
    return dict(
        version="cut-deletions-1",
        protocol=rules.PIN,
        plan=plan,
        manifest=rules.MODEL,
        order=list(choose.READS),
        batch=1,
        traversals=2,
        code={
            s.__name__: digest(Path(s.__file__))
            for s in (
                choose,
                study,
                rules,
                rules.policies,
                rules.policies.game,
                lp,
                pkg,
                p,
                enc,
                r,
                r.model,
                p.cache,
                p.blocks,
            )
        },
    )


def context(features, ck):
    panel = rules.panel(features["chains"])
    if list(panel.labels) != features["labels"]:
        raise ValueError("Inconsistent endpoint markers")
    ref = study.read(enc.TOKENS)["train"]
    codec, sha = enc.e.common.encoder(ck)
    head, tail, vocab = enc.encode(codec, panel, full=True)
    ids = torch.cat((head.expand(len(tail), -1), tail), dim=1)
    if (
        ref["tokenizer"] != sha
        or ref["revision"] != codec.revision
        or ref["vocabulary"] != vocab
        or ref["header"] != head[0].tolist()
        or ids.shape != (len(panel.labels), 136)
    ):
        raise ValueError("Changed GPT-OSS input or tokenizer")
    return codec, dict(revision=codec.revision, tokenizer=sha, ids=ids.tolist())


def source(ck, folder):
    cfg = study.read(folder / "architecture.json")
    info = pkg.verify(folder, rules.MODEL)
    if info["experiment"] != lp.db.integrity.BOUNDED_PLAYERS or cfg["revision"] != ck.revision:
        raise ValueError("Different release or base model")
    if any(lp.db.ROLES[k] != v for k, v in choose.TRAINED.items()):
        raise ValueError("Different seed or adapter")
    return pkg.loader(folder)


@torch.no_grad()
def forward(net, codec, ids, loader, check, reverse):
    """Change the order of entire contexts and of adapters, keeping batches of one."""
    x = torch.tensor(ids, dtype=torch.long)
    if reverse:
        x = x.flip(0)
    hidden = p.cache.prefill(net, x, check, batch=1)
    if (
        hidden.shape != (len(ids), 136, enc.DEPTH)
        or hidden.dtype != torch.bfloat16
        or not torch.isfinite(hidden).all()
    ):
        raise ValueError("Changed hidden states")
    torch.manual_seed(r.SEEDS[0])
    model = r.model.Player(net, codec)
    logits = {}
    trained = list(choose.TRAINED)
    if reverse:
        trained.reverse()
    for kind in ("base", *trained):
        check(force=True)
        if kind != "base":
            loader(model, *choose.TRAINED[kind])
        raw = torch.cat(
            [p.native(model, one, check, "design") for one in hidden.split(1)], dim=0
        ).numpy()
        lp.db._validate(raw, len(ids), kind)
        logits[kind] = (raw[::-1] if reverse else raw).tolist()
    state = enc.e.common.raw_digest(hidden.flip(0) if reverse else hidden)
    return dict(torch=str(torch.__version__), cuda=torch.version.cuda, hidden=state, logits=logits)


def predict(phase, plan, ck, folder, root, reserve):
    if phase not in STAGES or root.is_symlink() or folder.is_symlink():
        raise ValueError("Wrong phase or path")
    doc = study.frozen(plan)
    codec, prompt = context(doc["features"], ck)
    loader = source(codec, folder)
    output = root / phase
    with p.league.lock(output, verify=False):
        if any(output.iterdir()):
            raise ValueError("Use a new output")
        p.cache.budget(output, reserve, 2_000_000)
        with p.blocks.Guard(mib=p.fit.CAP_MIB, reserve=p.fit.RESERVE, local=False) as check:
            net = p.blocks.Weights(p.backbone.checkpoint("gpt-oss", ck))
            raw = forward(net, codec, prompt["ids"], loader, check, phase == "repeat")
        p.atomic_json(
            output / "run.json", dict(phase=phase, stamp=stamp(plan), prompt=prompt, raw=raw)
        )
    print(phase, raw["hidden"], flush=True)


def assemble(panel, source, prompt, raw):
    ref = study.read(enc.TOKENS)["train"]
    ids = prompt["ids"]
    if (
        prompt["revision"] != ref["revision"]
        or prompt["tokenizer"] != ref["tokenizer"]
        or len(ids) != len(panel["features"]["labels"])
        or not ids
        or any(
            len(row) != 136
            or row[:127] != ref["header"]
            or row[-3:] != ids[0][-3:]
            or any(type(v) is not int or not 0 <= v < 201088 for v in row)
            for row in ids
        )
        or len({tuple(k) for k in ids}) != len(ids)
        or set(raw) != {"torch", "cuda", "hidden", "logits"}
        or not re.fullmatch(r"[0-9a-f]{64}", raw["hidden"])
    ):
        raise ValueError("Changed codes or prediction data")
    result = choose.decisions(panel, raw["logits"])
    jobs = choose.nominated(panel, result["predictions"])
    return dict(**source, prompt=prompt, raw=raw, **result, jobs=jobs)


def collect(plan, ck, root):
    doc = study.frozen(plan)
    _, prompt = context(doc["features"], ck)
    src = stamp(plan)
    first = None
    for phase in STAGES:
        path = root / phase / "run.json"
        if root.is_symlink() or path.parent.is_symlink() or path.stat().st_size > 2_000_000:
            raise ValueError("Invalid output")
        run = study.read(path)
        if run != dict(phase=phase, stamp=src, prompt=prompt, raw=run["raw"]):
            raise ValueError("Changed source, prompt or phase")
        if first is not None and encode(first) != encode(run["raw"]):
            raise ValueError("Changed states or logits")
        first = run["raw"]
    return assemble(doc, src, prompt, first)


def locked(pin):
    if study.VOTES.is_symlink() or digest(study.VOTES) != pin:
        raise ValueError("Use the published predictions")
    saved = study.read(study.VOTES)
    doc = study.frozen(saved["plan"])
    if encode(assemble(doc, stamp(saved["plan"]), saved["prompt"], saved["raw"])) != encode(saved):
        raise ValueError("Different recommendations")
    return doc, saved
