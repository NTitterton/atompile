"""Export one designer and one inspector per view, stage and seed."""

from __future__ import annotations

from pathlib import Path

import torch
from safetensors.numpy import save_file

from atompile import integrity
from atompile.fetch import atomic_json, digest

from . import context_archive as archive
from . import context_duel as live
from . import outer_training as trainer
from . import paired_queries as engine
from . import role_io
from .pattern_package import copy_one

layout, players, run, enc = live.layout, live.players, live.run, live.enc
api, p, c, m = layout.api, layout.p, layout.c, layout.m
read, peft_io = layout.read, role_io.peft_io
NAME = layout.NAME
STAGE = Path("artifacts/experiments") / NAME
EXPORT = Path("reports/context-players-export.json")
AUDIT = Path("reports/context-players-audit.json")


r, d, o = m.r, m.d, m.o


def sources():
    return layout.files(Path("reports"))


def architecture(training, manifest):
    spec = peft_io.config()
    setup = training["visible"]["plan"]
    if (
        setup != training["masked"]["plan"] | dict(view="visible")
        or setup["revision"] != spec["revision"]
        or setup["model"] != "gpt-oss"
        or setup["source"] != trainer.source()
        or setup["protocol"] != o.PIN
        or setup["parameters_per_player"] != run.fit.PARAMETERS
        or not setup["condition"]["proceed"]
        or any(item["adapters"] != 18 or item["steps"] != 5040 for item in training.values())
    ):
        raise ValueError("Expected two matched runs with both players")
    return dict(
        base_model=spec["base_model_name_or_path"],
        revision=spec["revision"],
        tokenizer=setup["tokenizer"],
        dataset=manifest,
        protocol=o.PIN,
        encoding=p.PIN,
        rank=spec["r"],
        alpha=spec["lora_alpha"],
        parameters_per_adapter=run.fit.PARAMETERS,
        adapter_paths={key: str(layout.weights(Path("."), key).parent) for key in layout.KEYS},
        inference=digest(Path(live.__file__)),
        decoder=digest(Path(api.__file__)),
        groups=list(p.PARTS["test"]),
        adapted=list(p.STAGES),
        views=list(m.VIEWS),
        roles=list(p.ROLES),
        cuts=list(p.d.ACTIONS),
        physical="Fixed-mass gear pair, 115570.736 Da and five brake settings. A choice does not imply a measured pass.",
        request="16 sites. Give fourteen digits 0 through 3 with one X before one Y.",
        prompts=o.settings()["encoding"],
        template=(
            "<|start|>system<|message|>"
            + enc.common.text.SYSTEM
            + "<|end|><|start|>user<|message|>{prompt}<|end|><|start|>assistant<|channel|>final<|message|>"
        ),
        queries=p.COLS,
        used=p.USED,
        width=p.WIDTH,
        positions=list(range(o.BASE + o.STRIDE - 1, p.USED, o.STRIDE)),
        microbatch=p.MICRO,
        final_batch=p.GROUP,
        digits=["0", "1"],
        probability_unit=p.SCALE,
        decode="Read logit(1) minus logit(0) at every marker. Subtract the same margin on the base batch for trained players. Softmax over markers and average three unrounded policies. Round ties to even at 12 decimal places. Choose the first maximum.",
        decision="The designer chooses a cut pair in lexical order and the inspector chooses an opening in index order. Use the presentation that matches each adapter. Only designers have saved test scores. Inspectors require live inference.",
    )


def verify(folder, sha256=None):
    stamp = layout.receipt(folder, sha256)
    team = layout.snapshots(folder)
    meta = read(folder / "architecture.json")
    ticket = read(folder / "outer-inputs.json")
    vote = read(folder / "outer-choices.json")
    rules = read(folder / "rules-outer-pairs.json")
    forms = layout.drawings(folder)
    plan = team["visible"]["plan"]
    layout.binding(team, vote)
    if (
        meta != architecture(team, meta["dataset"])
        or digest(folder / "rules-brake-players.json") != p.PIN
        or digest(folder / "rules-five-brake-design.json") != d.PIN
        or digest(folder / "rules-outer-pairs.json") != o.PIN
        or digest(folder / "brake-drawings.json") != plan["design"]
        or rules["sources"]["reports/brake-drawings.json"] != plan["design"]
        or plan["questions"] != digest(folder / "reward-questions.json")
        or vote["fit"] != digest(folder / "outer-training.json")
        or vote["questions"] != plan["questions"]
        or ticket["questions"] != plan["questions"]
        or plan["prompts"] != digest(folder / "outer-inputs.json")
        or plan["prompts"] != vote["tokens"]
        or vote["protocol"] != o.PIN
        or ticket["protocol"] != o.PIN
        or ticket["tokenizer"] != plan["tokenizer"]
    ):
        raise ValueError("Different drawings, encoding or trained weights")
    for view in m.VIEWS:
        job = vote["jobs"][view]
        if (
            job["view"] != view
            or job["fit"] != vote["fit"]
            or job["questions"] != vote["questions"]
            or job["tokens"] != vote["tokens"]
            or job["source"] != digest(Path(c.__file__))
            or job["protocol"] != o.PIN
        ):
            raise ValueError("Wrong presentation or predictions")
        c.inputs(ticket, view, forms["test"])
    for _, path, pin in layout.paths(folder, team).values():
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


def build(models, predictions, dest, manifest, data):
    if models.is_symlink() or predictions.is_symlink() or models.resolve() == predictions.resolve():
        raise ValueError("Separate input folders required")
    _, docs = tables(data, manifest)
    team = docs["paired"]["views"]
    votes = docs["votes"]
    player_roots = {}
    for view in m.VIEWS:
        root, _ = trainer.workdirs(models, view)
        if (
            root.is_symlink()
            or read(root / "fit.json") != team[view]["run"]
            or read(root / "plan.json") != team[view]["plan"]
        ):
            raise ValueError("Mismatched fit")
        player_roots[view] = root
    dest.mkdir()
    for name, path in sources().items():
        copy_one(path, dest / name)
    hashes = layout.references(team)
    for key, pin in hashes.items():
        role, stage, seed, view = key.split("-")
        base = run.folder(player_roots[view], int(seed), stage)
        source = base / (role + ".safetensors")
        if base.is_symlink() or source.is_symlink() or digest(source) != pin:
            raise ValueError("Different training adapters")
        target = layout.weights(dest, key)
        copy_one(source, target)
        atomic_json(target.parent / "adapter_config.json", peft_io.config())
    (dest / "logits").mkdir()
    for view in m.VIEWS:
        groups = c.inputs(docs["tokens"], view, docs["questions"]["drawings"])
        raw, traces = engine.collect(predictions / view, votes["jobs"][view], groups, c.PLAYERS)
        if traces != votes["checks"][view]:
            raise ValueError("Different prediction traversals")
        for j in layout.GROUPS:
            values = c.paired.unpack(raw[str(j)], c.PLAYERS, p.PARTS["test"][j])
            save_file(values, layout.logits(dest, view, j))
    layout.measured(dest)
    atomic_json(dest / "architecture.json", architecture(team, manifest))
    atomic_json(dest / "example.json", layout.decision(dest))
    record = role_io.finish(dest, integrity.CONTEXT_PLAYERS)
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
    spec = read(folder / "rules-outer-pairs.json")
    template = read(folder / "architecture.json")["template"]
    issued = layout.drawings(folder)
    proof = {}
    for case in m.VIEWS:
        rows, ix, tokens = live.pack(folder, codec, None, r.M - 1, case)
        if rows[ix] != issued["test"][-1] or len(rows) != p.GROUP:
            raise ValueError("Wrong group boundary")
        for i, w in enumerate(rows):
            body, markers = o.question(w, spec["encoding"], case)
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
    direct = m.recover_readout(db)
    codec, tokenizer = enc.common.encoder(ck)
    for view in m.VIEWS:
        if any(packed[view][k].tobytes() != direct[view][k].tobytes() for k in c.PLAYERS):
            raise ValueError("Table and stored scores differ")
        for i, _, note in enc.chunks(
            codec, tokenizer, forms["test"], "test", view, reverse=True, exhaustive=True
        ):
            if note != doc["tokens"]["groups"][view]["test"][str(i)]:
                raise ValueError("Changed test prompt")
    return layout.binding(layout.snapshots(folder), doc["votes"])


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
    """Reproduce both 240-question groups in both views, down to the final float."""
    stamp = verify(folder, sha256)
    training = layout.snapshots(folder)
    choices = read(folder / "outer-choices.json")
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
        for view in m.VIEWS:
            selected = layout.selected(files, view)
            for i, tokens, plan in enc.chunks(codec, tokenizer, rows, "test", view):
                history = choices["checks"][view]["forward"][str(i)]["prefix"]
                if plan != history["plan"]:
                    raise ValueError("Different test order")
                states, log = enc.common.features(net, tokens, plan, check)
                if log["sha256"] != result["prefixes"][view][str(i)]:
                    raise ValueError("Different prefix")
                loaded = layout.scores(folder, view, i)
                for name in c.PLAYERS:
                    if name == "base":
                        players.shared.zero(player)
                    else:
                        _, path, pin = selected[name]
                        run.prior.restore(path, pin, player)
                    y = engine.final(player, states, check, False)
                    if y.tobytes() != loaded[name].tobytes():
                        raise ValueError(f"Changed score group {i}, model {name}")
                print(view, i, result["scores"][view][str(i)], flush=True)
                del states, loaded
    return dict(**result, model=stamp["sha256"], package=digest(Path(__file__)))
