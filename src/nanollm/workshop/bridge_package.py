"""Package 18 GPT-OSS bridge adapters and verify every release forecast."""

from __future__ import annotations

from pathlib import Path

import torch

from atompile import integrity
from atompile.fetch import atomic_json, digest

from . import bridge_archive as archive
from . import bridge_duel as live
from . import role_io
from .pattern_package import copy_one

layout, players, run, enc = live.layout, live.players, live.run, live.enc
api, p, c, m = layout.api, layout.p, layout.c, layout.m
read, peft_io = layout.read, role_io.peft_io
NAME = layout.NAME
STAGE = Path("artifacts/experiments") / NAME
EXPORT = Path("reports/bridge-players-export.json")
AUDIT = Path("reports/bridge-players-audit.json")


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
        raise ValueError("Expected the trained bridge model")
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
        axes=list(p.tb.AXES),
        contexts=list(c.SIZES),
        request="One to 128 programs of the same carbon saving. Each has six increasing cut IDs then two increasing local restoration IDs.",
        prompt=enc.TEXT,
        markers=list(enc.ASK),
        answers=list(enc.LABELS),
        positions=list(enc.AT),
        template=(
            "<|start|>system<|message|>"
            + enc.common.text.SYSTEM
            + "<|end|><|start|>user<|message|>{prompt}<|end|><|start|>assistant<|channel|>final<|message|>"
        ),
        width=enc.WIDTH,
        used=enc.USED,
        queries=len(enc.AT),
        actions="Read A or B and then four axis digits. Keep each query unanswered.",
        correction="Subtract frozen scores in float64. Apply twice tanh of half the difference to the A minus B preference and to each digit. Average over seeds and 27 trained interactions in each program.",
        ensemble="Add the clipped mechanical margin in units of 0.25 millidegrees. Subtract the corresponding four margins from the axis scores. Round design scores to eight decimals. Choose the lexicographically first program on ties.",
    )


def verify(folder, sha256=None):
    stamp = layout.receipt(folder, sha256)
    training = read(folder / "bridge-fit.json")
    choices = read(folder / "bridge-players.json")
    plan = training["plan"]
    job = choices["job"]
    meta = read(folder / "architecture.json")
    if (
        meta != architecture(training, meta["dataset"])
        or digest(folder / "rules-bridge-game.json") != p.PIN
        or digest(folder / "rules-two-bridges.json") != p.tb.PIN
        or plan["inputs"] != digest(folder / "bridge-game.json")
        or plan["interactions"] != digest(folder / "bridge-interactions.json")
        or plan["prompts"] != digest(folder / "bridge-tokens.json")
        or job["protocol"] != p.PIN
        or job["study"] != plan["inputs"]
        or job["counts"] != list(c.SIZES)
        or job["training"] != digest(folder / "bridge-fit.json")
        or job["code"]
        != {
            players.__name__: digest(Path(players.__file__)),
            players.shared.__name__: digest(Path(players.shared.__file__)),
            **c.source(),
        }
        or choices["reader"] != c.source()
        or choices["scores"] != c.SCORES
    ):
        raise ValueError("Different bridge inputs or model")
    for _, path, h in layout.paths(folder, training).values():
        peft_io.read(path.parent, h)
    if layout.decision(folder) != read(folder / "example.json"):
        raise ValueError("Different example decision")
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
    _, d = tables(data, manifest)
    training, choices = d["fit"], d["logits"]
    if (
        read(models / "fit.json") != training["run"]
        or read(models / "plan.json") != training["plan"]
    ):
        raise ValueError("Changed bridge training run")
    dest.mkdir()
    for key, path in sources().items():
        copy_one(path, dest / key)
    for name, (path, _) in players.weights(models, training).items():
        target = layout.weights(dest, name)
        copy_one(path, target)
        atomic_json(target.parent / "adapter_config.json", peft_io.config())
    hashes = {name: pin for name, (_, _, pin) in layout.paths(dest, training).items()}
    job = choices["job"]
    raw, parts = players.collect(predictions, job, training, d["tokens"])
    if parts != choices["runs"]:
        raise ValueError("Changed prediction traversals")
    for case, j in players.sequence(job, False):
        path, _ = players.paths(predictions, case, j, False)
        copy_one(path, layout.logits(dest, case, j))
    if layout.measured(dest) != raw:
        raise ValueError("Changed scores during export")
    atomic_json(dest / "architecture.json", architecture(training, manifest))
    atomic_json(dest / "example.json", layout.decision(dest))
    record = role_io.finish(dest, integrity.BRIDGE_PLAYERS)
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
    rows = enc.padded(enc.prompts(layout.note(folder)))
    tokens = enc.batch(codec, rows[: p.BATCH], exhaustive=True)
    template = read(folder / "architecture.json")["template"]
    count = 0
    for i, ask in enumerate(rows[: p.BATCH]):
        prompt = template.format(prompt=ask)
        if prompt != codec.render(ask):
            raise ValueError("Different model template")
        for j, (query, options) in enumerate(zip(enc.ASK, enc.LABELS, strict=True)):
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
    note = layout.note(folder)
    if m.questions(db) != enc.prompts(note):
        raise ValueError("Different archived interaction prompts")
    if enc.tokenize(ck, d["tokens"]["interactions"], reverse=True) != d["tokens"]:
        raise ValueError("Different encoded interactions")
    choices = d["logits"]
    raw = layout.measured(folder)
    if raw != m.recover(db):
        raise ValueError("Scores differ from the table export")
    tables_saved = c.unpack(raw)
    ballots = d["picks"]["by_carbon"]
    for level in m.LEVELS:
        top = ballots[str(level)]["first"]
        menu = dict(
            level=level,
            programs=[list(v) for v in sorted({tuple(row["paths"]) for row in top.values()})],
        )
        for key in ("native", *p.STAGES, *m.s.SEPARATE):
            phase, _, suffix = key.partition("-")
            result = api.recorded(note, menu, phase, int(suffix) if suffix else None, tables_saved)
            i = result["choice"]
            if (
                menu["programs"][i] != top[key]["paths"]
                or result["scores"][i] != top[key]["score"]
                or result["weak_axes"][i] != top[key]["axis"]
            ):
                raise ValueError("Short menu disagrees with complete ranking")
    return layout.binding(d["fit"], choices)


def check(folder, sha256, data, ck, skeleton):
    stamp = verify(folder, sha256)
    manifest = read(folder / "architecture.json")["dataset"]
    training = read(folder / "bridge-fit.json")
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
    training = read(folder / "bridge-fit.json")
    choices = read(folder / "bridge-players.json")
    rows = layout.note(folder)
    codec, tokenizer = enc.common.encoder(ck)
    if training["plan"]["revision"] != codec.revision or training["plan"]["tokenizer"] != tokenizer:
        raise ValueError("Different GPT-OSS tokenizer")
    files = {k: (f, h) for k, (_, f, h) in layout.paths(folder, training).items()}
    result = layout.binding(training, choices)
    with run.blocks.Guard(mib=run.fit.CAP_MIB, reserve=run.fit.RESERVE, local=guard) as check:
        net = run.blocks.Weights(run.backbone.checkpoint("gpt-oss", ck))
        torch.manual_seed(p.SEEDS[0])
        player = run.Player(net, codec)
        for j, tokens, plan in enc.chunks(codec, tokenizer, rows):
            key = f"pairs-{j}"
            note = choices["runs"][0][j]
            if note["prefix"]["plan"] != plan:
                raise ValueError("Changed bridge prompt")
            states, report = enc.common.features(net, tokens, plan, check)
            if report["sha256"] != result["prefixes"][key]:
                raise ValueError("Different frozen layer outputs")
            values = players.readouts(player, files, states, check, False)
            raw = c.pack({name: v.numpy() for name, v in values.items()}, c.SIZES[j])
            if (
                raw != c.pack(layout.scores(folder, j), c.SIZES[j])
                or c.stamp(raw) != result["scores"][key]
            ):
                raise ValueError("Different logits on bridge replay")
            print(key, result["scores"][key], flush=True)
            del states, values, raw
    return dict(**result, model=stamp["sha256"], package=digest(Path(__file__)))
