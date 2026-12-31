"""Package the two single-inspection players with the statistical terms used at inference."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from atompile import integrity
from atompile.fetch import atomic_json, digest

from . import inspection_archive as archive
from . import inspection_duel as live
from . import role_io
from .pattern_package import copy_one

layout, players, run, enc = live.layout, live.players, live.run, live.enc
api, p, c, m = layout.api, layout.p, layout.c, layout.m
read, peft_io = layout.read, role_io.peft_io
NAME = layout.NAME
STAGE = Path("artifacts/experiments") / NAME
EXPORT = Path("reports/inspection-players-export.json")
AUDIT = Path("reports/inspection-players-audit.json")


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
        raise ValueError("Expected the trained inspection model")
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
        drafts="Sixteen digits from 0 to 3. Replace one digit with any other legal digit.",
        status="128 launch readings with opening first and condition changing fastest. 0 failed, 1 thin pass, 2 reserve.",
        conditions=list(enc.PHRASES),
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
        actions="Take logits for digits 0 to 7 at 16 causal markers. The designer uses only the three legal replacements at each marker. The tester uses only previously successful starts.",
        observations="The shifted control changes only model_input, to the next report with wraparound.",
        statistics="statistics.json",
        scale=p.r.SCALE,
        prior="Use the historical estimates from the drawing and true start report. Use margin for design and the log of substitution risk for inspection.",
        correction="Subtract frozen scores in float32, center over eligible actions in float64, apply tanh and add twice the prior. The tester reuses its residual for each edit. Normalize within each legal set.",
        ensemble="For each role average log probabilities across three seeds. Choose the first maximum. The raw base uses its legal logits with no learned estimates.",
    )


def panel(folder):
    rows = layout.questions(folder)
    return [row["draft"] for row in rows], np.stack([m.state(row["initial"]) for row in rows])


def payload(folder, training, choices):
    raw = {case: {} for case in p.CASES}
    for case, j in players.sequence(False):
        path = layout.logits(folder, case, j)
        if digest(path) != choices["runs"][case][0][j]["tensor"]:
            raise ValueError("Changed prediction block")
        raw[case][str(j)] = c.pack(layout.scores(folder, case, j))
    c.validate_runs(choices["runs"], raw, training)
    return raw


def verify(folder, sha256=None):
    stamp = layout.receipt(folder, sha256)
    training = read(folder / "inspection-fit.json")
    choices = read(folder / "inspection-choices.json")
    meta = read(folder / "architecture.json")
    if (
        meta != architecture(training, meta["dataset"])
        or choices["code"] != players.code()
        or digest(folder / "rules-one-inspection.json") != p.PIN
        or choices["training"] != digest(folder / "inspection-fit.json")
        or choices["plan"] != digest(folder / "inspection-drawings.json")
        or choices["initial"] != digest(folder / "inspection-initial.json")
        or training["plan"]["prompts"] != digest(folder / "inspection-tokens.json")
        or training["plan"]["inputs"] != digest(folder / "inspection-training.json")
    ):
        raise ValueError("Changed model details or inputs")
    for _, path, pin in layout.paths(folder, training).values():
        peft_io.read(path.parent, pin)
    payload(folder, training, choices)
    example = layout.single(folder, layout.questions(folder), 0, "league", None, "observed")
    if example != read(folder / "example.json"):
        raise ValueError("Changed designer or tester example")
    return stamp


def tables(data, manifest):
    receipt = read(archive.RECEIPT)
    pins = layout.checks.pins(sources())
    if receipt["sha256"] != manifest or any(
        receipt["sources"][k] != v for k, v in pins.items() if k != "README.md"
    ):
        raise ValueError("Different training, observations or policies")
    db = m.evidence(data, sha256=manifest)
    doc, links = m.joined.documents(db, m.PLANS)
    archive.repeat.require(doc, links)
    return db, doc


def build(models, predictions, dest, manifest, data):
    if models.is_symlink() or predictions.is_symlink() or models.resolve() == predictions.resolve():
        raise ValueError("Separate model and prediction directories required")
    db, d = tables(data, manifest)
    training, choices = d["fit"], d["choices"]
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
    if any(job[key] != choices[key] for key in job) or set(job) != {
        "plan",
        "training",
        "initial",
        "protocol",
        "seen",
        "code",
    }:
        raise ValueError("Changed prediction plan")
    raw, parts = players.collect(predictions, job, training)
    if parts != choices["runs"]:
        raise ValueError("Different score traversals")
    for case, j in players.sequence(False):
        path, _ = players.paths(predictions, case, j, False)
        copy_one(path, layout.logits(dest, case, j))
    if payload(dest, training, choices) != raw:
        raise ValueError("Changed scores during export")
    priors = api.learn(db)
    atomic_json(dest / "architecture.json", architecture(training, manifest))
    atomic_json(dest / "statistics.json", priors.pack())
    atomic_json(dest / "questions.json", list(m.observations(db)))
    atomic_json(dest / "example.json", api.recorded(db, priors=priors))
    record = role_io.finish(dest, integrity.INSPECTION_PLAYERS)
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
    report = m.state(example["model_input"])
    ask, queries = enc.question(example["draft"], report)
    prompt = read(folder / "architecture.json")["template"].format(prompt=ask)
    if prompt != codec.render(ask):
        raise ValueError("Different chat template")
    tokens = enc.batch(codec, [example["draft"]], report[None], exhaustive=True)
    digits = [codec.single(str(i)) for i in range(8)]
    for j, q in enumerate(queries):
        prompt += q
        ids = tokens.ids[0, : int(tokens.lengths[0, j]) + 1].tolist()
        if tokenizer.encode(prompt, add_special_tokens=False) != ids or any(
            tokenizer.encode(prompt + str(k), add_special_tokens=False) != ids + [v]
            for k, v in enumerate(digits)
        ):
            raise ValueError("Different causal marker")
    return dict(
        tokenizer=tok,
        digits=digits,
        inputs=tokens.description["inputs"],
        checks=len(queries) * len(digits),
    )


def recover(folder, data, manifest, ck):
    db, d = tables(data, manifest)
    words, seen = panel(folder)
    if list(m.observations(db)) != layout.questions(folder):
        raise ValueError("Changed original launch readings")
    rules = archive.repeat.fit(db, d)
    if api.Priors(rules.geometry, rules.rates).pack() != layout.priors(folder).pack():
        raise ValueError("Priors differ from historical training")
    choices = d["choices"]
    players.recode(ck, words, seen, choices["runs"])
    raw = payload(folder, d["fit"], choices)
    if archive.repeat.scores(db, d, words) != raw:
        raise ValueError("Table and model logits disagree")
    observed = c.decide(words, seen, raw, rules)
    if c.record(observed, seen) != choices["decisions"]:
        raise ValueError("Different reconstructed nominations")
    return layout.binding(d["fit"], choices)


def check(folder, sha256, data, ck, skeleton):
    stamp = verify(folder, sha256)
    manifest = read(folder / "architecture.json")["dataset"]
    training = read(folder / "inspection-fit.json")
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
    training = read(folder / "inspection-fit.json")
    choices = read(folder / "inspection-choices.json")
    words, seen = panel(folder)
    codec, tokenizer = enc.common.encoder(ck)
    if training["plan"]["revision"] != codec.revision or training["plan"]["tokenizer"] != tokenizer:
        raise ValueError("Different GPT-OSS tokenizer")
    files = layout.paths(folder, training)
    result = layout.binding(training, choices)
    with run.blocks.Guard(mib=run.fit.CAP_MIB, reserve=run.fit.RESERVE, local=guard) as check:
        net = run.blocks.Weights(run.backbone.checkpoint("gpt-oss", ck))
        torch.manual_seed(p.SEEDS[0])
        player = run.Player(net, codec)
        for case in p.CASES:
            for j, tokens, plan in enc.chunks(codec, tokenizer, words, seen, case):
                key = f"{case}-{j}"
                note = choices["runs"][case][0][j]
                if note["prefix"]["plan"] != plan:
                    raise ValueError("Changed inference prompt")
                states, report = enc.common.features(net, tokens, plan, check)
                if report["sha256"] != result["prefixes"][key]:
                    raise ValueError("Different frozen layer outputs")
                ids = torch.as_tensor(run.previous.columns(words[p.group(j, False)]), device="cuda")
                values = players.readouts(player, files, states, ids, check, False)
                raw = c.pack({name: v.numpy() for name, v in values.items()})
                if (
                    raw != c.pack(layout.scores(folder, case, j))
                    or p.game.stamp(raw) != result["scores"][key]
                ):
                    raise ValueError("Different logits on inspection replay")
                print(key, result["scores"][key], flush=True)
                del states, values, raw
    return dict(**result, model=stamp["sha256"], package=digest(Path(__file__)))
