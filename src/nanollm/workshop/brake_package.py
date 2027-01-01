"""Package 18 GPT-OSS brake adapters and verify every release forecast."""

from __future__ import annotations

from pathlib import Path

import torch

from atompile import integrity
from atompile.fetch import atomic_json, digest

from . import brake_archive as archive
from . import brake_duel as live
from . import role_io
from .pattern_package import copy_one

layout, players, run, enc = live.layout, live.players, live.run, live.enc
api, p, c, m = layout.api, layout.p, layout.c, layout.m
read, peft_io = layout.read, role_io.peft_io
NAME = layout.NAME
STAGE = Path("artifacts/experiments") / NAME
EXPORT = Path("reports/brake-players-export.json")
AUDIT = Path("reports/brake-players-audit.json")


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
        raise ValueError("Expected the trained brake model")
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
        groups={k: list(v) for k, v in p.PARTS.items()},
        roles=list(p.ROLES),
        cuts=list(p.d.ACTIONS),
        physical="Fixed-mass gear pair, 115570.736 Da and five brake settings. A choice does not imply a measured pass.",
        request="16 sites. Give fourteen digits 0 through 3 with one X before one Y.",
        prompts=p.settings()["encoding"],
        template=(
            "<|start|>system<|message|>"
            + enc.common.text.SYSTEM
            + "<|end|><|start|>user<|message|>{prompt}<|end|><|start|>assistant<|channel|>final<|message|>"
        ),
        queries=p.COLS,
        used=p.USED,
        width=p.WIDTH,
        positions=list(range(p.BASE + p.STRIDE - 1, p.USED, p.STRIDE)),
        microbatch=p.MICRO,
        final_batch=p.GROUP,
        digits=["0", "1"],
        probability_unit=p.SCALE,
        decode="Read logit(1) minus logit(0) at every marker. Subtract the same margin on the base batch for trained players. Softmax over markers and average three unrounded policies. Round ties to even at 12 decimal places. Choose the first maximum.",
        decision="The designer chooses a cut pair in lexical order and the inspector chooses an opening in index order. The base has a design choice only.",
    )


def verify(folder, sha256=None):
    stamp = layout.receipt(folder, sha256)
    training = read(folder / "brake-fit.json")
    choices = read(folder / "brake-players.json")
    plan = training["plan"]
    job = choices["job"]
    meta = read(folder / "architecture.json")
    if (
        meta != architecture(training, meta["dataset"])
        or digest(folder / "rules-brake-players.json") != p.PIN
        or digest(folder / "rules-five-brake-design.json") != p.d.PIN
        or plan["inputs"] != digest(folder / "brake-tasks.json")
        or plan["design"] != digest(folder / "brake-drawings.json")
        or plan["prompts"] != digest(folder / "brake-tokens.json")
        or job["protocol"] != p.PIN
        or job["plan"] != plan["inputs"]
        or job["fit"] != digest(folder / "brake-fit.json")
        or job["code"]
        != {
            players.__name__: digest(Path(players.__file__)),
            players.shared.__name__: digest(Path(players.shared.__file__)),
            **c.source(),
        }
        or choices["reader"] != c.source()
        or choices["checked"] != c.TRAINING
        or choices["scores"] != c.PREDICTIONS
    ):
        raise ValueError("Different training or inference settings")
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
    training, choices = d["fit"], d["votes"]
    if (
        read(models / "fit.json") != training["run"]
        or read(models / "plan.json") != training["plan"]
    ):
        raise ValueError("Changed brake training run")
    dest.mkdir()
    for key, path in sources().items():
        copy_one(path, dest / key)
    for name, (_, path, _) in players.weights(models, training).items():
        target = layout.weights(dest, name)
        copy_one(path, target)
        atomic_json(target.parent / "adapter_config.json", peft_io.config())
    hashes = {name: pin for name, (_, _, pin) in layout.paths(dest, training).items()}
    job = choices["job"]
    raw, parts = players.collect(predictions, job)
    if parts != choices["runs"]:
        raise ValueError("Changed prediction traversals")
    for case, j in players.sequence(False):
        path, _ = players.paths(predictions, case, j, False)
        copy_one(path, layout.logits(dest, case, j))
    if layout.measured(dest) != raw:
        raise ValueError("Changed scores during export")
    atomic_json(dest / "architecture.json", architecture(training, manifest))
    atomic_json(dest / "example.json", layout.decision(dest))
    record = role_io.finish(dest, integrity.BRAKE_PLAYERS)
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
    spec = read(folder / "rules-brake-players.json")
    template = read(folder / "architecture.json")["template"]
    issued = layout.drawings(folder)
    proof = {}
    for case in p.d.PANELS:
        rows, ix, tokens = live.pack(folder, codec, None, case, p.d.SIZES[case] - 1)
        if rows[ix] != issued[case][-1] or len(rows) != (8 if case == "repeat" else p.GROUP):
            raise ValueError("Wrong group boundary")
        for i, w in enumerate(rows):
            body, markers = p.question(w, spec["encoding"])
            prompt = template.format(prompt=body)
            if prompt != codec.render(body):
                raise ValueError("Different template")
            for j, marker in enumerate(markers):
                prompt += marker
                ids = tokens.ids[i, : int(tokens.lengths[i, j]) + 1].tolist()
                if tokenizer.encode(prompt, add_special_tokens=False) != ids or any(
                    tokenizer.encode(prompt + key, add_special_tokens=False)
                    != ids + [codec.single(key)]
                    for key in ("0", "1")
                ):
                    raise ValueError("Token boundary moved")
        proof[case] = dict(inputs=tokens.description["inputs"], checks=32 * len(rows))
    return dict(tokenizer=tok, panels=proof)


def recover(folder, data, manifest, ck):
    db, doc = tables(data, manifest)
    draft = layout.drawings(folder)
    if draft != doc["plan"]["drafts"]:
        raise ValueError("Different drawing order")
    raw = layout.measured(folder)
    codec, tokenizer = enc.common.encoder(ck)
    choices = doc["votes"]
    for split in p.d.PANELS:
        for i, _, note in enc.chunks(codec, tokenizer, draft[split], split, reverse=True):
            if note != doc["tokens"]["groups"][split][str(i)]:
                raise ValueError("Different markers")
        arrays = c.unpack(raw, split)
        saved = m.recover_readout(db, split)
        if any(v.tobytes() != saved[k].tobytes() for k, v in arrays.items()):
            raise ValueError("Different logits in the model and data archives")
        if split == "train":
            continue
        for policy in api.POLICIES:
            for seed in (None,) if policy == "base" else (None, *p.SEEDS):
                names = api.required(policy, seed)
                for i, w in enumerate(draft[split]):
                    decision = api.choose(w, policy, seed, {k: arrays[k][i] for k in names})
                    api.check(decision, choices, split, i)
    return layout.binding(doc["fit"], choices)


def check(folder, sha256, data, ck, skeleton):
    stamp = verify(folder, sha256)
    manifest = read(folder / "architecture.json")["dataset"]
    training = read(folder / "brake-fit.json")
    return dict(
        model=stamp,
        package=digest(Path(__file__)),
        recovery=recover(folder, data, manifest, ck),
        markers=markers(folder, ck),
        **operators(folder, training, ck, skeleton),
    )


@torch.no_grad()
def replay(folder, ck, *, sha256=None, guard=False):
    """Revisit all eight prefill groups, including the short final batch."""
    stamp = verify(folder, sha256)
    training = read(folder / "brake-fit.json")
    choices = read(folder / "brake-players.json")
    rows = layout.drawings(folder)
    codec, tokenizer = enc.common.encoder(ck)
    if training["plan"]["revision"] != codec.revision or training["plan"]["tokenizer"] != tokenizer:
        raise ValueError("Different GPT-OSS tokenizer")
    files = layout.paths(folder, training)
    result = layout.binding(training, choices)
    with run.blocks.Guard(mib=run.fit.CAP_MIB, reserve=run.fit.RESERVE, local=guard) as check:
        net = run.blocks.Weights(run.backbone.checkpoint("gpt-oss", ck))
        torch.manual_seed(p.SEEDS[0])
        player = run.Player(net, codec)
        for split in p.d.PANELS:
            for j, tokens, plan in enc.chunks(codec, tokenizer, rows[split], split):
                key = c.key(split, j)
                note = choices["runs"][0][c.ALL.index((split, j))]
                if note["prefix"]["plan"] != plan:
                    raise ValueError("Changed drawing order")
                states, log = enc.common.features(net, tokens, plan, check)
                if log["sha256"] != result["prefixes"][key]:
                    raise ValueError("Different frozen layer outputs")
                values = players.readouts(player, files, states, check, False)
                raw = c.pack({k: v.numpy() for k, v in values.items()}, split, j)
                if (
                    raw != c.pack(layout.scores(folder, split, j), split, j)
                    or p.d.stamp(raw) != result["scores"][key]
                ):
                    raise ValueError("Different logits on Brake Players replay")
                print(key, result["scores"][key], flush=True)
                del states, values, raw
    return dict(**result, model=stamp["sha256"], package=digest(Path(__file__)))
