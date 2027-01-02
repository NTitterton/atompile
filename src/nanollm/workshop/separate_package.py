"""Export all 18 projections and the exact digit results for four presentations."""

from __future__ import annotations

from pathlib import Path

import torch
from safetensors.numpy import save_file

from atompile import integrity
from atompile.fetch import atomic_json, digest

from . import paired_queries as engine
from . import permutation_archive as archive
from . import role_io
from . import separate_duel as live
from . import separate_fit as trainer
from .pattern_package import copy_one

layout, players, run, enc = live.layout, live.players, live.run, live.enc
api, p, c, m = layout.api, layout.p, layout.c, layout.m
read, peft_io = layout.read, role_io.peft_io
NAME = layout.NAME
STAGE = Path("artifacts/experiments") / NAME
EXPORT = Path("reports/separate-players-export.json")
AUDIT = Path("reports/separate-players-audit.json")


r, d = layout.r, layout.d


def sources():
    return layout.files(Path("reports"))


def architecture(training, manifest):
    setup = training["plan"]
    spec = peft_io.config()
    if (
        setup["revision"] != spec["revision"]
        or setup["model"] != "gpt-oss"
        or setup["source"] != trainer.source()
        or setup["protocol"] != r.PIN
        or setup["parameters_per_player"] != run.fit.PARAMETERS
        or training["adapters"] != 18
        or setup["view"] != "shuffled"
    ):
        raise ValueError("Expected the fitted independent players")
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
        groups=[c.SIZE] * c.BLOCKS,
        training="shuffled",
        attention=r.layout(),
        semantics="Each marker sees only its own causal history and the shared causal prefix. Use the same logical positions for all markers, including in local attention. Read out at the physical positions given by targets.",
        presentations=list(r.VIEWS),
        stages=list(p.STAGES),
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
        decision="Translate the selected marker with the cut map for a designer or the opening map for an inspector. Change the order with the view parameter. Move the whole marker with reversed or only its cut with mirrored. Keep row indices fixed for comparison. A custom drawing uses the maps of test row zero.",
    )


def verify(folder, sha256=None):
    stamp = layout.receipt(folder, sha256)
    training = layout.snapshots(folder)
    plan = training["plan"]
    meta = read(folder / "architecture.json")
    ticket = read(folder / "separate-tokens.json")
    result = read(folder / "separate-choices.json")
    job = result["job"]
    rules = read(folder / "rules-separate-cuts.json")["sources"]
    reference = read(folder / "shuffled-fit.json")["plan"]
    old = read(folder / "shuffled-inputs.json")
    if (
        meta != architecture(training, meta["dataset"])
        or not d.fingerprint(meta["dataset"])
        or digest(folder / "rules-brake-players.json") != p.PIN
        or digest(folder / "rules-five-brake-design.json") != d.PIN
        or digest(folder / "rules-shuffled-cuts.json") != r.original.PIN
        or digest(folder / "rules-separate-cuts.json") != r.PIN
        or plan["design"] != digest(folder / "brake-drawings.json")
        or plan["reference"] != digest(folder / "brake-fit.json")
        or plan["probe"] != digest(folder / "separate-probe.json")
        or plan["comparison"] != digest(folder / "shuffled-fit.json")
        or plan["comparison"] != rules["reports/shuffled-fit.json"]
        or ticket["original"] != rules["reports/shuffled-inputs.json"]
        or ticket["original"] != digest(folder / "shuffled-inputs.json")
        or ticket["layout"] != r.layout()
        or ticket["groups"]["train"] != old["groups"]["train"]
        or any(ticket["groups"]["test"][k] != v for k, v in old["groups"]["test"].items())
        or set(plan) != set(reference) | {"comparison", "probe"}
        or any(
            plan[k] != v for k, v in reference.items() if k not in ("source", "prompts", "protocol")
        )
        or job["fit"] != digest(folder / "separate-fit.json")
        or job["weights"] != layout.references(training)
        or job["tokens"] != digest(folder / "separate-tokens.json")
        or result["plan"] != digest(folder / "shuffled-cuts.json")
        or result["plan"] != rules["reports/shuffled-cuts.json"]
        or job["protocol"] != r.PIN
        or job["source"] != digest(Path(c.__file__))
        or ticket["protocol"] != r.PIN
        or ticket["plan"] != result["plan"]
        or plan["questions"] != result["plan"]
        or plan["prompts"] != job["tokens"]
        or plan["payoffs"] != ticket["payoffs"]
        or ticket["tokenizer"] != plan["tokenizer"]
        or read(folder / "shuffled-cuts.json")["protocol"] != r.original.PIN
        or result["version"] != c.VERSION
        or result["readouts"] != c.READOUTS
        or result["questions"] != r.M
    ):
        raise ValueError("Different prompts, models or training history")
    for _, path, pin in layout.paths(folder, training).values():
        peft_io.read(path.parent, pin)
    if layout.decision(folder) != read(folder / "example.json"):
        raise ValueError("Different example decision")
    return stamp


def tables(data, manifest):
    receipt = read(archive.RECEIPT)
    pins = layout.checks.pins(sources())
    if receipt["sha256"] != manifest or any(
        receipt["sources"][k] != v for k, v in layout.shared(pins).items()
    ):
        raise ValueError("Different training, menus or decisions")
    db = m.evidence(data, sha256=manifest)
    doc, links = m.joined.documents(db, m.PLANS)
    archive.repeat.require(doc, links)
    return db, doc


def build(models, predictions, dest, manifest, data):
    if (
        models.is_symlink()
        or predictions.is_symlink()
        or models.resolve().is_relative_to(predictions.resolve())
        or predictions.resolve().is_relative_to(models.resolve())
    ):
        raise ValueError("Separate training and prediction paths required")
    _, docs = tables(data, manifest)
    choices = c.locked(digest(c.REPORT))
    groups, training = c.fitted(choices["job"]["fit"])
    if (
        read(models / "fit.json") != training["run"]
        or read(models / "plan.json") != training["plan"]
    ):
        raise ValueError("Changed fit")
    if (
        docs["fit"] != read(r.original.FIT)
        or docs["questions"] != read(r.PLAN)
        or docs["inputs"] != read(r.original.TOKENS)
    ):
        raise ValueError("Changed training games or comparison")
    dest.mkdir()
    for name, path in sources().items():
        copy_one(path, dest / name)
    hashes = layout.references(training)
    for key, pin in hashes.items():
        role, stage, seed = key.split("-")
        base = run.folder(models, int(seed), stage)
        source = base / (role + ".safetensors")
        if base.is_symlink() or source.is_symlink() or digest(source) != pin:
            raise ValueError("Different training adapters")
        target = layout.weights(dest, key)
        copy_one(source, target)
        atomic_json(target.parent / "adapter_config.json", peft_io.config())
    raw, traces = engine.collect(predictions, choices["job"], groups, c.PLAYERS)
    if traces != choices["checks"]:
        raise ValueError("Different prediction traversals")
    (dest / "logits").mkdir()
    for index in layout.GROUPS:
        values = c.paired.unpack(raw[str(index)], c.PLAYERS, c.SIZE)
        save_file(values, layout.logits(dest, index))
    layout.measured(dest)
    atomic_json(dest / "architecture.json", architecture(training, manifest))
    atomic_json(dest / "example.json", layout.decision(dest))
    record = role_io.finish(dest, integrity.SEPARATE_PLAYERS)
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
    for case in r.VIEWS:
        rows, ix, tokens = live.pack(folder, codec, None, r.M - 1, case)
        if rows[ix] != issued["test"][-1] or len(rows) != p.GROUP:
            raise ValueError("Wrong group boundary")
        pairs = r.orders("test", case)[-p.GROUP :]
        for i, w in enumerate(rows):
            body, markers = r.render(w, spec["encoding"], pairs[i])
            prompt = template.format(prompt=body)
            if prompt != codec.render(body):
                raise ValueError("Different template")
            for j, marker in enumerate(markers):
                query = prompt + marker
                start = p.BASE + p.STRIDE * j
                ids = (
                    tokens.ids[i, : p.BASE].tolist()
                    + tokens.ids[i, start : start + p.STRIDE].tolist()
                )
                if tokenizer.encode(query, add_special_tokens=False) != ids or any(
                    tokenizer.encode(query + key, add_special_tokens=False)
                    != ids + [codec.single(key)]
                    for key in ("0", "1")
                ):
                    raise ValueError("Token boundary moved")
        proof[case] = dict(inputs=tokens.description["inputs"], checks=32 * len(rows))
    return dict(tokenizer=tok, panels=proof)


def recover(folder, data, manifest, ck):
    _, doc = tables(data, manifest)
    forms = layout.drawings(folder)
    choices = read(folder / "separate-choices.json")
    groups = read(folder / "separate-tokens.json")["groups"]["test"]
    if (
        forms["train"] != doc["plan"]["drafts"]["train"]
        or forms["test"] != doc["questions"]["drawings"]
        or choices != c.locked(digest(folder / "separate-choices.json"))
        or read(folder / "shuffled-inputs.json") != doc["inputs"]
    ):
        raise ValueError("Training data or saved decisions differ")
    layout.measured(folder)
    codec, tokenizer = enc.common.encoder(ck)
    for view in reversed(r.VIEWS):
        for _, _, note in enc.chunks(
            codec, tokenizer, forms["test"], "test", view, reverse=True, exhaustive=True
        ):
            if note != groups[str(note["index"])]:
                raise ValueError("Changed test prompt")
    return layout.binding(layout.snapshots(folder), choices)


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
    """Reproduce all eight 240-question groups, down to the final float."""
    stamp = verify(folder, sha256)
    training = layout.snapshots(folder)
    choices = read(folder / "separate-choices.json")
    rows = layout.drawings(folder)["test"]
    codec, tokenizer = enc.common.encoder(ck)
    result = layout.binding(training, choices)
    if result["revision"] != codec.revision or result["tokenizer"] != tokenizer:
        raise ValueError("Different tokenizer")
    files = layout.paths(folder, training)
    with run.blocks.Guard(mib=run.fit.CAP_MIB, reserve=run.fit.RESERVE, local=guard) as check:
        net = run.blocks.Weights(run.backbone.checkpoint("gpt-oss", ck))
        torch.manual_seed(p.SEEDS[0])
        player = enc.Player(net, codec)
        for view in r.VIEWS:
            for _, tokens, plan in enc.chunks(codec, tokenizer, rows, "test", view):
                i = plan["index"]
                history = choices["checks"]["forward"][str(i)]["prefix"]
                if plan != history["plan"]:
                    raise ValueError("Different test order")
                states, log = live.hidden(net, tokens, check, plan)
                if log["sha256"] != result["prefixes"][str(i)]:
                    raise ValueError("Different prefix")
                loaded = layout.scores(folder, i)
                for name in c.PLAYERS:
                    y = live.score(name, files, player, states, check)
                    if y.tobytes() != loaded[name].tobytes():
                        raise ValueError(f"Changed score group {i}, model {name}")
                print(i, result["scores"][str(i)], flush=True)
                del states, loaded
    return dict(**result, model=stamp["sha256"], package=digest(Path(__file__)))
