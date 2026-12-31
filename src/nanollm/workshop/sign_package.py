"""Package 18 GPT-OSS sign adapters and verify every release forecast."""

from __future__ import annotations

from pathlib import Path

import torch

from atompile import integrity
from atompile.fetch import atomic_json, digest

from . import cut_archive as archive
from . import role_io
from . import sign_duel as live
from .pattern_package import copy_one

layout, players, run, enc = live.layout, live.players, live.run, live.enc
api, p, c, m = layout.api, layout.p, layout.c, layout.m
read, peft_io = layout.read, role_io.peft_io
NAME = layout.NAME
STAGE = Path("artifacts/experiments") / NAME
EXPORT = Path("reports/sign-players-export.json")
AUDIT = Path("reports/sign-players-audit.json")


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
        raise ValueError("Expected the trained sign model")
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
        signs=list(p.LABELS),
        shifts=list(p.SHIFTS),
        request="Total pair mass in mDa, nominal torque in pN nm, eight positive spring estimates in microdegrees in the listed order.",
        prompt=enc.PROMPT,
        marker=enc.MARKER,
        template=(
            "<|start|>system<|message|>"
            + enc.text.SYSTEM
            + "<|end|><|start|>user<|message|>{prompt}<|end|><|start|>assistant<|channel|>final<|message|>"
        ),
        width=enc.WIDTH,
        used=enc.USED,
        queries=enc.HEIGHT,
        actions="Read a 0 and a 1 logit at each marker. Use the difference (1 minus 0).",
        prior="For each estimate in millidegrees a, clip min(a - 20, 40 - a) to [-6, 6].",
        correction="Subtract the frozen difference in float64. Add the prior and use the sigmoid for a forecast. The inspector uses a softmax of its residuals over the eight tests.",
        ensemble="Restore the physical sign order, then average probabilities across seeds and views. The raw base uses a sigmoid with no correction or prior and has no inspector.",
    )


def payload(folder, choices):
    raw = {}
    for case, j in players.sequence(False):
        path = layout.logits(folder, case, j)
        if digest(path) != choices["runs"][0][j]["tensor"]:
            raise ValueError("Changed prediction block")
        raw[str(j)] = c.pack(layout.scores(folder, j), j)
    prompts = read(folder / "sign-tokens.json")
    c.validate_runs(choices["job"], choices["runs"], raw, prompts)
    return raw


def verify(folder, sha256=None):
    stamp = layout.receipt(folder, sha256)
    training = read(folder / "sign-fit.json")
    choices = read(folder / "sign-predictions.json")
    meta = read(folder / "architecture.json")
    job = choices["job"]
    code = {mod.__name__: digest(Path(mod.__file__)) for mod in (players, players.shared)}
    examples = digest(folder / "sign-examples.json")
    if (
        meta != architecture(training, meta["dataset"])
        or job["code"] != {**code, **c.source()}
        or job["protocol"] != p.PIN
        or choices["reader"] != c.source()
        or choices["scores"] != c.TOTAL
        or digest(folder / "rules-eight-signs.json") != p.PIN
        or job["training"] != digest(folder / "sign-fit.json")
        or training["plan"]["prompts"] != digest(folder / "sign-tokens.json")
        or job["plan"] != examples
        or training["plan"]["inputs"] != examples
        or read(folder / "sign-tokens.json")["board"] != examples
    ):
        raise ValueError("Changed model details or inputs")
    for _, path, pin in layout.paths(folder, training).values():
        peft_io.read(path.parent, pin)
    raw = payload(folder, choices)
    if c.summary(read(folder / "sign-examples.json"), raw) != choices["decisions"]:
        raise ValueError("Different sign forecast")
    example = layout.single(folder, layout.questions(folder), 0, "league", None)
    if example != read(folder / "example.json"):
        raise ValueError("Changed forecast example")
    return stamp


def tables(data, manifest):
    receipt = read(archive.RECEIPT)
    pins = layout.checks.pins(sources())
    if receipt["sha256"] != manifest or any(
        receipt["sources"][k] != v for k, v in pins.items() if k != "README.md"
    ):
        raise ValueError("Different training, examples or forecasts")
    db = m.evidence(data, sha256=manifest)
    doc, links = m.joined.documents(db, m.PLANS)
    archive.repeat.require(doc, links)
    return db, doc


def build(models, predictions, dest, manifest, data):
    if models.is_symlink() or predictions.is_symlink() or models.resolve() == predictions.resolve():
        raise ValueError("Separate model and prediction directories required")
    db, d = tables(data, manifest)
    training, choices = d["fit"], d["predictions"]
    if (
        read(models / "fit.json") != training["run"]
        or read(models / "plan.json") != training["plan"]
    ):
        raise ValueError("Changed training run")
    dest.mkdir()
    for key, path in sources().items():
        copy_one(path, dest / key)
    for name, (_, path, _) in players.weights(models, training).items():
        target = layout.weights(dest, name)
        copy_one(path, target)
        atomic_json(target.parent / "adapter_config.json", peft_io.config())
    hashes = {name: pin for name, (_, _, pin) in layout.paths(dest, training).items()}
    job = read(predictions / "plan.json")
    if job != choices["job"]:
        raise ValueError("Changed prediction plan")
    raw, parts = players.collect(predictions, job, d["prompts"])
    if parts != choices["runs"]:
        raise ValueError("Different score traversals")
    for case, j in players.sequence(False):
        path, _ = players.paths(predictions, case, j, False)
        copy_one(path, layout.logits(dest, case, j))
    if payload(dest, choices) != raw:
        raise ValueError("Changed scores during export")
    atomic_json(dest / "architecture.json", architecture(training, manifest))
    atomic_json(dest / "example.json", api.recorded(db))
    record = role_io.finish(dest, integrity.SIGN_PLAYERS)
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
    tokenizer = AutoTokenizer.from_pretrained(base, trust_remote_code=False, local_files_only=True)
    codec, tok = enc.common.encoder(ck)
    example = read(folder / "example.json")["request"]
    tokens = live.standalone(codec, example)
    template = read(folder / "architecture.json")["template"]
    digits = [codec.single(str(i)) for i in range(2)]
    checks = 0
    for i, shift in enumerate(p.SHIFTS):
        ask, queries = enc.question(example, shift)
        prompt = template.format(prompt=ask)
        if prompt != codec.render(ask):
            raise ValueError("Different chat template")
        for j, q in enumerate(queries):
            prompt += q
            ids = tokens.ids[i, : int(tokens.lengths[i, j]) + 1].tolist()
            if tokenizer.encode(prompt, add_special_tokens=False) != ids or any(
                tokenizer.encode(prompt + str(n), add_special_tokens=False) != ids + [v]
                for n, v in enumerate(digits)
            ):
                raise ValueError("Different causal marker")
            checks += len(digits)
    return dict(tokenizer=tok, digits=digits, inputs=tokens.description["inputs"], checks=checks)


def recover(folder, data, manifest, ck):
    db, d = tables(data, manifest)
    board = archive.repeat.board(d)
    if read(folder / "sign-examples.json") != board:
        raise ValueError("Changed model requests")
    for name, part, rows in (
        ("inputs", "test", m.inputs(board)),
        ("training", "train", m.training(board)),
    ):
        archive.repeat.compare(db, name, part, rows)
    prompts = enc.tokenize(board, d["prompts"]["board"], ck, reverse=True, exhaustive=True)
    if prompts != d["prompts"]:
        raise ValueError("Different training or test prompts")
    choices = d["predictions"]
    raw = payload(folder, choices)
    if m.recover(db) != raw:
        raise ValueError("Table and model readouts disagree")
    for role, rows in m.decisions(board, raw):
        archive.repeat.compare(db, "decisions", role, rows)
    return layout.binding(d["fit"], choices)


def check(folder, sha256, data, ck, skeleton):
    stamp = verify(folder, sha256)
    manifest = read(folder / "architecture.json")["dataset"]
    training = read(folder / "sign-fit.json")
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
    training = read(folder / "sign-fit.json")
    choices = read(folder / "sign-predictions.json")
    rows = layout.questions(folder)
    codec, tokenizer = enc.common.encoder(ck)
    if training["plan"]["revision"] != codec.revision or training["plan"]["tokenizer"] != tokenizer:
        raise ValueError("Different GPT-OSS tokenizer")
    files = layout.paths(folder, training)
    result = layout.binding(training, choices)
    with run.blocks.Guard(mib=run.fit.CAP_MIB, reserve=run.fit.RESERVE, local=guard) as check:
        net = run.blocks.Weights(run.backbone.checkpoint("gpt-oss", ck))
        torch.manual_seed(p.SEEDS[0])
        player = run.Player(net, codec)
        for j, tokens, plan in enc.chunks(codec, tokenizer, rows, "test"):
            key = f"test-{j}"
            note = choices["runs"][0][j]
            if note["prefix"]["plan"] != plan:
                raise ValueError("Changed sign prompt")
            states, report = enc.common.features(net, tokens, plan, check)
            if report["sha256"] != result["prefixes"][key]:
                raise ValueError("Different frozen layer outputs")
            values = players.readouts(player, files, states, check, False)
            raw = c.pack({name: v.numpy() for name, v in values.items()}, j)
            if raw != c.pack(layout.scores(folder, j), j) or c.stamp(raw) != result["scores"][key]:
                raise ValueError("Different logits on sign replay")
            print(key, result["scores"][key], flush=True)
            del states, values, raw
    return dict(**result, model=stamp["sha256"], package=digest(Path(__file__)))
