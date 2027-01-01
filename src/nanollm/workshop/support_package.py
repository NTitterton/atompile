"""Package 18 GPT-OSS support adapters and verify every release forecast."""

from __future__ import annotations

from pathlib import Path

import torch

from atompile import integrity
from atompile.fetch import atomic_json, digest

from . import role_io
from . import support_archive as archive
from . import support_duel as live
from .pattern_package import copy_one

layout, players, run, enc = live.layout, live.players, live.run, live.enc
api, p, c, m = layout.api, layout.p, layout.c, layout.m
read, peft_io = layout.read, role_io.peft_io
NAME = layout.NAME
STAGE = Path("artifacts/experiments") / NAME
EXPORT = Path("reports/support-players-export.json")
AUDIT = Path("reports/support-players-audit.json")


def sources():
    return layout.files(Path("reports"))


def architecture(training, manifest):
    setup = training["plan"]
    spec = peft_io.config()
    if (
        setup["revision"] != spec["revision"]
        or setup["model"] != "gpt-oss"
        or setup["source"] != run.source()
        or setup["protocol"] != p.PIN
        or setup["parameters_per_player"] != run.fit.PARAMETERS
        or training["adapters"] != len(layout.KEYS)
    ):
        raise ValueError("Expected the trained support model")
    return dict(
        base_model=spec["base_model_name_or_path"],
        revision=spec["revision"],
        tokenizer=setup["tokenizer"],
        dataset=manifest,
        protocol=p.PIN,
        rank=spec["r"],
        alpha=spec["lora_alpha"],
        parameters_per_adapter=run.fit.PARAMETERS,
        adapter_paths={key: str(layout.weights(Path("."), key).parent) for key in layout.KEYS},
        inference=digest(Path(live.__file__)),
        decoder=digest(Path(api.__file__)),
        axes=list(p.AXES),
        shifts=list(p.SHIFTS),
        request="Five ordered removal IDs and four candidate restoration IDs, in menu order. The published path bank expands these into features.",
        prompt=enc.PROMPT,
        markers=list(enc.ASK),
        answers=list(enc.OPTIONS),
        positions=list(enc.AT),
        template=(
            "<|start|>system<|message|>"
            + enc.common.text.SYSTEM
            + "<|end|><|start|>user<|message|>{prompt}<|end|><|start|>assistant<|channel|>final<|message|>"
        ),
        width=enc.WIDTH,
        used=enc.USED,
        queries=len(enc.AT),
        actions="Read a score for each of A through D, then scores for directions 0 to 3 per repair. Never insert answers.",
        correction="In float64 subtract the frozen score from each role's logits. Add asinh(gain_ppm / 2000) to design only. Apply softmax individually at each marker. For the unmodified model use softmax on its raw scores alone.",
        ensemble="Undo the menu rotation, average probabilities over rotations, then seeds. Round to 11 places for comparisons. Prefer the lowest physical site and earliest diameter on ties.",
    )


def payload(folder, choices):
    raw = {}
    for j, n in enumerate(api.CONTEXTS):
        if digest(layout.logits(folder, "test", j)) != choices["runs"][0][j]["tensor"]:
            raise ValueError("Different support readout block")
        raw[str(j)] = c.pack(layout.scores(folder, j), n)
    c.validate_runs(choices["job"], choices["runs"], raw, read(folder / "support-tokens.json"))
    return raw


def verify(folder, sha256=None):
    stamp = layout.receipt(folder, sha256)
    training = read(folder / "support-fit.json")
    choices = read(folder / "support-choices.json")
    meta = read(folder / "architecture.json")
    fit = training["plan"]
    job = choices["job"]
    if (
        meta != architecture(training, meta["dataset"])
        or digest(folder / "rules-paired-supports.json") != p.PIN
        or fit["inputs"] != digest(folder / "support-questions.json")
        or fit["training"] != digest(folder / "support-training.json")
        or fit["prompts"] != digest(folder / "support-tokens.json")
        or job["protocol"] != p.PIN
        or job["plan"] != fit["inputs"]
        or job["counts"] != list(api.CONTEXTS)
        or job["training"] != digest(folder / "support-fit.json")
        or job["code"]
        != {
            players.__name__: digest(Path(players.__file__)),
            players.shared.__name__: digest(Path(players.shared.__file__)),
            **c.source(),
        }
        or choices["reader"] != c.source()
        or choices["scores"] != layout.PREDICTIONS * m.WIDTH
    ):
        raise ValueError("Different support model or prediction inputs")
    for _, path, pin in layout.paths(folder, training).values():
        peft_io.read(path.parent, pin)
    payload(folder, choices)
    example = layout.single(folder, layout.questions(folder), 0, "league", None)
    if example != read(folder / "example.json"):
        raise ValueError("Changed example action or distribution")
    return stamp


def tables(data, manifest):
    receipt = read(archive.RECEIPT)
    pins = layout.checks.pins(sources())
    if receipt["sha256"] != manifest or any(
        receipt["sources"][k] != v for k, v in pins.items() if k != "README.md"
    ):
        raise ValueError("Different training, menus or decisions")
    db = m.evidence(data, sha256=manifest)
    doc, links = m.joined.documents(db, m.PLANS)
    archive.repeat.require(doc, links)
    return db, doc


def build(models, predictions, dest, manifest, data):
    if models.is_symlink() or predictions.is_symlink() or models.resolve() == predictions.resolve():
        raise ValueError("Separate model and prediction directories required")
    db, d = tables(data, manifest)
    training, choices = d["fit"], d["picks"]
    if (
        read(models / "fit.json") != training["run"]
        or read(models / "plan.json") != training["plan"]
    ):
        raise ValueError("Changed support training run")
    dest.mkdir()
    for key, path in sources().items():
        copy_one(path, dest / key)
    for name, (path, _) in players.weights(models, training).items():
        target = layout.weights(dest, name)
        copy_one(path, target)
        atomic_json(target.parent / "adapter_config.json", peft_io.config())
    hashes = {name: pin for name, (_, _, pin) in layout.paths(dest, training).items()}
    job = choices["job"]
    raw, parts = players.collect(predictions, job, d["prompts"])
    if parts != choices["runs"]:
        raise ValueError("Changed prediction traversals")
    for case, j in players.sequence(job, False):
        path, _ = players.paths(predictions, case, j, False)
        copy_one(path, layout.logits(dest, case, j))
    if payload(dest, choices) != raw:
        raise ValueError("Changed scores during export")
    atomic_json(dest / "architecture.json", architecture(training, manifest))
    atomic_json(dest / "example.json", api.recorded(db))
    record = role_io.finish(dest, integrity.SUPPORT_PLAYERS)
    return dict(
        model=verify(dest, digest(record)),
        dataset=manifest,
        sources=layout.checks.pins(sources()),
        adapters=hashes,
        **layout.implementation(),
    )


def operators(folder, training, ck, skeleton):
    import peft
    import transformers

    base = run.backbone.checkpoint("gpt-oss", ck, weights=False)
    config = transformers.AutoConfig.from_pretrained(
        base, local_files_only=True, trust_remote_code=False
    )
    updates = {}
    for key, (_, path, pin) in layout.paths(folder, training).items():
        raw = peft_io.read(path.parent, pin)
        wrapped = peft_io.load_peft(skeleton(config), path.parent, raw)
        del wrapped
        updates[key] = peft_io.operators(path.parent, raw)
    return dict(
        peft=peft.__version__,
        transformers=transformers.__version__,
        operators=updates,
        targets=digest(Path(role_io.peft_check.__file__)),
    )


def markers(folder, ck):
    from transformers import AutoTokenizer

    base = run.backbone.checkpoint("gpt-oss", ck, weights=False)
    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True, trust_remote_code=False)
    codec, tok = enc.common.encoder(ck)
    row = layout.questions(folder)[0]
    tokens = live.standalone(codec, row)
    template = read(folder / "architecture.json")["template"]
    count = 0
    for i in p.SHIFTS:
        ask = enc.question(row["inputs"], i)
        prompt = template.format(prompt=ask)
        if prompt != codec.render(ask):
            raise ValueError("Different model template")
        for j, (query, options) in enumerate(zip(enc.ASK, enc.OPTIONS, strict=True)):
            prompt += query
            ids = tokens.ids[i, : int(tokens.lengths[i, j]) + 1].tolist()
            if tokenizer.encode(prompt, add_special_tokens=False) != ids or any(
                tokenizer.encode(prompt + key, add_special_tokens=False)
                != ids + [codec.single(key)]
                for key in options
            ):
                raise ValueError("Changed token or answer boundary")
            count += len(options)
    return dict(tokenizer=tok, inputs=tokens.description["inputs"], checks=count)


def recover(folder, data, manifest, ck):
    db, d = tables(data, manifest)
    rows = layout.questions(folder)
    board = dict(**d["questions"]["panels"], labels=d["examples"]["training"])
    if (
        list(m.inputs(db)) != rows
        or board["test"] != rows
        or list(m.inputs(db, "train")) != board["train"]
    ):
        raise ValueError("Different menu tables")
    prompts = enc.tokenize(ck, d["prompts"]["questions"], d["prompts"]["training"], reverse=True)
    if prompts != d["prompts"]:
        raise ValueError("Different encoded prompts")
    choices = d["picks"]
    raw = payload(folder, choices)
    if m.recover(db, len(rows)) != raw:
        raise ValueError("Table and model logits disagree")
    if archive.repeat.votes(board, raw, d["rules"]["ridge"]) != choices["decisions"]:
        raise ValueError("Changed support decisions")
    return layout.binding(d["fit"], choices)


def check(folder, sha256, data, ck, skeleton):
    stamp = verify(folder, sha256)
    manifest = read(folder / "architecture.json")["dataset"]
    training = read(folder / "support-fit.json")
    return dict(
        model=stamp,
        package=digest(Path(__file__)),
        recovery=recover(folder, data, manifest, ck),
        markers=markers(folder, ck),
        **operators(folder, training, ck, skeleton),
    )


@torch.no_grad()
def replay(folder, ck, *, sha256=None, guard=False):
    """Use one frozen prefix per block and preserve the full registered batch shapes."""
    stamp = verify(folder, sha256)
    training = read(folder / "support-fit.json")
    choices = read(folder / "support-choices.json")
    rows = layout.questions(folder)
    codec, tokenizer = enc.common.encoder(ck)
    if training["plan"]["revision"] != codec.revision or training["plan"]["tokenizer"] != tokenizer:
        raise ValueError("Different GPT-OSS tokenizer")
    files = {k: (f, h) for k, (_, f, h) in layout.paths(folder, training).items()}
    result = layout.binding(training, choices)
    with run.blocks.Guard(mib=run.fit.CAP_MIB, reserve=run.fit.RESERVE, local=guard) as check:
        net = run.blocks.Weights(run.backbone.checkpoint("gpt-oss", ck))
        torch.manual_seed(p.SEEDS[0])
        player = run.Player(net, codec)
        for j, tokens, plan in enc.chunks(codec, tokenizer, rows, "test"):
            key = f"test-{j}"
            note = choices["runs"][0][j]
            if note["prefix"]["plan"] != plan:
                raise ValueError("Changed support prompt")
            states, report = enc.common.features(net, tokens, plan, check)
            if report["sha256"] != result["prefixes"][key]:
                raise ValueError("Different frozen layer outputs")
            values = players.readouts(player, files, states, check, False)
            raw = c.pack({name: v.numpy() for name, v in values.items()}, api.CONTEXTS[j])
            if (
                raw != c.pack(layout.scores(folder, j), api.CONTEXTS[j])
                or c.stamp(raw) != result["scores"][key]
            ):
                raise ValueError("Different logits on support replay")
            print(key, result["scores"][key], flush=True)
            del states, values, raw
    return dict(**result, model=stamp["sha256"], package=digest(Path(__file__)))
