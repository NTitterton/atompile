"""Export four branches for each of three seeds together with six designer references."""

from __future__ import annotations

from pathlib import Path

import torch
from safetensors.numpy import save_file

from atompile import integrity
from atompile.fetch import atomic_json, digest

from . import paired_queries as engine
from . import reward_archive as archive
from . import reward_duel as live
from . import reward_fit as trainer
from . import role_io
from .pattern_package import copy_one

layout, players, run, enc = live.layout, live.players, live.run, live.enc
api, p, c, m = layout.api, layout.p, layout.c, layout.m
read, peft_io = layout.read, role_io.peft_io
NAME = layout.NAME
STAGE = Path("artifacts/experiments") / NAME
EXPORT = Path("reports/reward-players-export.json")
AUDIT = Path("reports/reward-players-audit.json")


r, d = m.r, m.d


def sources():
    return layout.files(Path("reports"))


def architecture(training, manifest):
    parent, paired = training
    setup = parent["plan"]
    spec = peft_io.config()
    if (
        setup["revision"] != spec["revision"]
        or setup["model"] != "gpt-oss"
        or setup["source"] != run.source()
        or setup["protocol"] != p.PIN
        or setup["parameters_per_player"] != run.fit.PARAMETERS
        or parent["adapters"] != 18
        or paired["adapters"] != 24
        or paired["plan"]["protocol"] != r.PIN
        or paired["plan"]["source"] != trainer.provenance()
    ):
        raise ValueError("Need the original and continued projections")
    return dict(
        base_model=spec["base_model_name_or_path"],
        revision=spec["revision"],
        tokenizer=setup["tokenizer"],
        dataset=manifest,
        protocol=r.PIN,
        encoding=p.PIN,
        rank=spec["r"],
        alpha=spec["lora_alpha"],
        parameters_per_adapter=run.fit.PARAMETERS,
        adapter_paths={key: str(layout.weights(Path("."), key).parent) for key in layout.KEYS},
        inference=digest(Path(live.__file__)),
        decoder=digest(Path(api.__file__)),
        groups=list(p.PARTS["test"]),
        adapted=list(r.LAYERS),
        parent_designers=list(api.PARENTS),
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
        decision="The designer chooses a cut pair in lexical order and the inspector chooses an opening in index order. The two parent comparisons and base have design choices only. Inspectors are available for live inference on the four matched branches.",
    )


def verify(folder, sha256=None):
    stamp = layout.receipt(folder, sha256)
    training = layout.snapshots(folder)
    references, active = training
    meta = read(folder / "architecture.json")
    ticket = read(folder / "reward-tokens.json")
    result = read(folder / "reward-choices.json")
    job = result["job"]
    sources = read(folder / "rules-reward-steps.json")["sources"]
    if (
        meta != architecture(training, meta["dataset"])
        or digest(folder / "rules-brake-players.json") != p.PIN
        or digest(folder / "rules-five-brake-design.json") != d.PIN
        or digest(folder / "rules-reward-steps.json") != r.PIN
        or references["plan"]["design"] != digest(folder / "brake-drawings.json")
        or active["plan"]["previous"] != digest(folder / "brake-fit.json")
        or active["plan"]["previous"] != sources["reports/brake-fit.json"]
        or job["fit"] != digest(folder / "reward-fit.json")
        or job["weights"] != c.members(references, active)
        or job["tokens"] != digest(folder / "reward-tokens.json")
        or job["questions"] != digest(folder / "reward-questions.json")
        or job["protocol"] != r.PIN
        or job["source"] != digest(Path(c.__file__))
        or ticket["protocol"] != r.PIN
        or ticket["questions"] != job["questions"]
        or ticket["prompts"] != d.stamp(layout.drawings(folder)["test"])
    ):
        raise ValueError("Different inputs or branch ancestry")
    for _, path, pin in layout.paths(folder, training).values():
        peft_io.read(path.parent, pin)
    if layout.decision(folder) != read(folder / "example.json"):
        raise ValueError("Different example designer decision")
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


def build(parent, models, predictions, dest, manifest, data):
    roots = (parent, models, predictions)
    if any(v.is_symlink() for v in roots) or len({v.resolve() for v in roots}) != 3:
        raise ValueError("Separate input directories required")
    _, docs = tables(data, manifest)
    training = docs["parent"], docs["fit"]
    choices = docs["answers"]
    for src, record in zip(roots[:2], training, strict=True):
        if read(src / "fit.json") != record["run"] or read(src / "plan.json") != record["plan"]:
            raise ValueError("Changed fit")
    dest.mkdir()
    for name, path in sources().items():
        copy_one(path, dest / name)
    hashes = layout.references(training)
    for key, pin in hashes.items():
        role, stage, seed = key.split("-")
        base = (
            trainer.folder(models, int(seed), stage)
            if stage in r.LAYERS
            else run.folder(parent, int(seed), stage)
        )
        source = base / (role + ".safetensors")
        if base.is_symlink() or source.is_symlink() or digest(source) != pin:
            raise ValueError("Different training adapters")
        target = layout.weights(dest, key)
        copy_one(source, target)
        atomic_json(target.parent / "adapter_config.json", peft_io.config())
    groups = docs["inputs"]["groups"]
    raw, traces = engine.collect(predictions, choices["job"], groups, c.PLAYERS)
    if traces != choices["checks"]:
        raise ValueError("Different prediction traversals")
    (dest / "logits").mkdir()
    for index in layout.GROUPS:
        values = c.paired.unpack(raw[str(index)], c.PLAYERS, p.PARTS["test"][index])
        save_file(values, layout.logits(dest, index))
    layout.measured(dest)
    atomic_json(dest / "architecture.json", architecture(training, manifest))
    atomic_json(dest / "example.json", layout.decision(dest))
    record = role_io.finish(dest, integrity.REWARD_PLAYERS)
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
    for case in ("test",):
        rows, ix, tokens = live.pack(folder, codec, None, r.M - 1)
        if rows[ix] != issued[case][-1] or len(rows) != p.GROUP:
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
    forms = layout.drawings(folder)
    if (
        forms["train"] != doc["plan"]["drafts"]["train"]
        or forms["test"] != doc["questions"]["drawings"]
    ):
        raise ValueError("Different question lists")
    packed = layout.measured(folder)
    direct = m.recover_readout(db, "test")
    if any(packed[k].tobytes() != direct[k].tobytes() for k in c.PLAYERS):
        raise ValueError("Table and stored readout differ")
    codec, tokenizer = enc.common.encoder(ck)
    for i, _, note in enc.chunks(
        codec, tokenizer, forms["test"], "test", reverse=True, exhaustive=True
    ):
        if note != doc["inputs"]["groups"][i]:
            raise ValueError("Changed test prompt")
    return layout.binding(layout.snapshots(folder), doc["answers"])


def check(folder, sha256, data, ck, skeleton):
    stamp = verify(folder, sha256)
    manifest = read(folder / "architecture.json")["dataset"]
    training = layout.snapshots(folder)
    return dict(
        model=stamp,
        package=digest(Path(__file__)),
        recovery=recover(folder, data, manifest, ck),
        markers=markers(folder, ck),
        **operators(folder, training, ck, skeleton),
    )


@torch.no_grad()
def replay(folder, ck, *, sha256=None, guard=False):
    """Reproduce the two 240-question groups, down to the final float."""
    stamp = verify(folder, sha256)
    training = layout.snapshots(folder)
    choices = read(folder / "reward-choices.json")
    rows = layout.drawings(folder)["test"]
    codec, tokenizer = enc.common.encoder(ck)
    result = layout.binding(training, choices)
    if result["revision"] != codec.revision or result["tokenizer"] != tokenizer:
        raise ValueError("Different tokenizer")
    files = layout.paths(folder, training)
    with run.blocks.Guard(mib=run.fit.CAP_MIB, reserve=run.fit.RESERVE, local=guard) as check:
        net = run.blocks.Weights(run.backbone.checkpoint("gpt-oss", ck))
        torch.manual_seed(p.SEEDS[0])
        player = run.Player(net, codec)
        for i, tokens, plan in enc.chunks(codec, tokenizer, rows, "test"):
            history = choices["checks"]["forward"][str(i)]["prefix"]
            if plan != history["plan"]:
                raise ValueError("Different test order")
            states, log = enc.common.features(net, tokens, plan, check)
            if log["sha256"] != result["prefixes"][str(i)]:
                raise ValueError("Different prefix")
            loaded = layout.scores(folder, i)
            for name in c.PLAYERS:
                if name == "base":
                    players.shared.zero(player)
                else:
                    _, path, pin = files[name]
                    run.prior.restore(path, pin, player)
                y = engine.final(player, states, check, False)
                if y.tobytes() != loaded[name].tobytes():
                    raise ValueError(f"Changed score group {i}, model {name}")
            print(i, result["scores"][str(i)], flush=True)
            del states, loaded
    return dict(**result, model=stamp["sha256"], package=digest(Path(__file__)))
