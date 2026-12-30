"""Pack and audit launch repairs with one trainable attention layer per role."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from atompile import integrity
from atompile.fetch import atomic_json, digest
from nanollm.posttrain import backbone

from . import pattern_package as common
from . import start_archive as archive
from . import start_player as player

p, r, fit, enc = player.p, player.r, player.fit, player.enc
api, g, c, ui = archive.m, archive.m.g, archive.m.c, player.api
io = p.io
role_io, sh = common.role_io, common.sh
weights, extras, copy_one = common.weights, common.extras, common.copy_one
NAME = "start-players"
STAGE = Path("artifacts/experiments") / NAME
CARD = Path("cards/start-players.md")
EXPORT = Path("reports/start-players-export.json")
AUDIT = Path("reports/start-players-audit.json")


def sources():
    return {
        "README.md": CARD,
        "settings.json": io.RULE,
        "hardware.json": sh.shims.study.SEAL,
        "shims.json": sh.shims.CONFIG,
        "inputs.json": io.PLAN,
        "measurements.json": io.OUT["inputs"],
        "training.json": r.FIT,
        "tokens.json": enc.TOKENS,
        "choices.json": p.PICKS,
        "evaluation.json": io.OUT["answers"],
        "results.json": archive.fine.SCORES,
    }


def architecture(training, manifest):
    info = sh.architecture(training, manifest)
    cfg = training["run"]["prefix_plan"]
    info.update(
        protocol=io.PIN,
        revision=cfg["revision"],
        prompt_module=digest(Path(g.__file__)),
        inference=digest(Path(player.__file__)),
        controls=digest(Path(ui.__file__)),
        width=enc.old.WIDTH,
        pad_right=199999,
        markers=list(enc.old.game.MARKERS),
        query_offsets=cfg["tokens"]["offsets"],
        masks=list(enc.old.game.MASKS),
        prefix_batch=cfg["microbatch"],
        final_batch=cfg["final_batch"],
        designer="At marker j from 0 through 15, omit the current cut and take the logits of the other three digits in increasing order.",
        tester="At marker 16 use digits 0 through 7. Choose the largest change across the eight conditions.",
        rule="Append the 17 markers once. Subtract matching base logits in float32 and choose the first maximum over 48 changes. The raw baseline uses the base logits alone.",
        ensemble="For each change average its log probability across the three league seeds before choosing the first maximum.",
    )
    return info


def bank(db):
    return [
        ui.question(q["draft"], q["passed"])
        for part in api.WITH_CHOICES
        for q in api.questions(db, part)
    ]


def validate(bank, panel, train):
    if [ui.observed(q)["draft"] for q in bank] != c.batch(panel):
        raise ValueError("Unexpected test inputs")
    for part, span in (("test", slice(0, g.NEW)), ("example", slice(g.NEW, None))):
        if g.stamp([q["prompt"] for q in bank[span]]) != train["prompts"][part]:
            raise ValueError("Different observed starts")


def payload(folder, training, choices, panel, train):
    role_io.check_scores(folder, training, dict(scores=dict(run=choices["runs"][0])), common.MODES)
    data = {k: v.tolist() for k, v in fit.fit.reader(folder / "logits/scores.safetensors").items()}
    c.verify(choices, panel, train, data)
    return data


def example(inputs, choices, raw):
    seed = c.SEEDS[0]
    out = ui.describe(inputs[0], "league", seed, {k: v[0] for k, v in raw.items()})
    joint = choices["picks"]
    result = out["decision"]
    if (
        joint["moves"][result["player"]][0] != result["choice"]
        or joint["edited"][result["player"]][0] != result["word"]
        or joint["conditions"][result["tester"]["player"]][0] != result["tester"]["choice"]
    ):
        raise ValueError("Wrong first repair")
    return out


def verify(folder, sha256=None):
    stamp = (
        integrity.verify(folder, sha256=sha256)
        if sha256 is not None
        else integrity.verify(folder, index=Path("reports/experiments.json"))
    )
    if stamp.get("experiment") != integrity.START_PLAYERS:
        raise ValueError("Use the launch repair release")

    def read(name):
        return fit.read(folder / (name + ".json"))

    panel, train = read("inputs"), read("measurements")
    training, choices, questions = read("training"), read("choices"), read("questions")
    results, arch = read("results"), read("architecture")
    validate(questions, panel, train)
    hashes = {
        k: digest(folder / (k + ".json"))
        for k in (
            "settings",
            "inputs",
            "measurements",
            "tokens",
            "training",
            "choices",
            "evaluation",
        )
    }
    if (
        hashes["settings"] != io.PIN
        or choices["rules"] != hashes["settings"]
        or choices["inputs"] != hashes["measurements"]
        or choices["plan"] != hashes["inputs"]
        or choices["fit"] != hashes["training"]
        or choices["tokens"] != hashes["tokens"]
        or training["tokens"] != hashes["tokens"]
        or training["training"] != hashes["measurements"]
        or results["choices"] != hashes["choices"]
        or results["answers"] != hashes["evaluation"]
        or len(choices["runs"]) != 2
        or any(v["prefix"]["plan"] != read("tokens")["groups"]["test"] for v in choices["runs"])
        or choices["runs"][0]["prefix"]["sha256"] != choices["runs"][1]["prefix"]["sha256"]
        or arch != architecture(training, arch["dataset"])
    ):
        raise ValueError("Inconsistent launch bundle")
    raw = payload(folder, training, choices, panel, train)
    if read("example") != example(questions, choices, raw):
        raise ValueError("Different first decision")
    return stamp


def store(models, predictions, dest):
    if (
        models.is_symlink()
        or predictions.is_symlink()
        or any((models / str(k)).is_symlink() for k in c.SEEDS)
    ):
        raise ValueError("Unexpected model directory")
    dest.mkdir()
    for name, path in sources().items():
        copy_one(path, dest / name)
    for path, item in extras(models, predictions):
        copy_one(path, dest / item)
    for seed, role, _ in sh.options():
        where = weights(dest, seed, role)
        copy_one(models / str(seed) / (role + ".safetensors"), where)
        atomic_json(where.parent / "adapter_config.json", sh.peft_io.config())


def build(models, predictions, dest, seal, manifest, data):
    note, (panel, train, _), _ = p.locked(seal)
    training = fit.read(r.FIT)
    receipt = fit.read(archive.RECEIPT)
    if (
        receipt["sha256"] != manifest
        or receipt["sources"]["launch-picks.json"] != seal
        or fit.read(models / "fit.json") != training["run"]
        or fit.read(predictions / "run.json") != note["runs"][0]
    ):
        raise ValueError("Different inputs or predictions")
    db = api.evidence(data, sha256=manifest)
    d, h = api.joined.documents(db, api.PLANS)
    api.check(d, h)
    raw, _ = api.recover_scores(db, d)
    if (
        h["choices"] != seal
        or note != d["choices"]
        or panel != d["plan"]
        or train != d["inputs"]
        or io.encode(raw) != io.encode(io.search.raw(p.LOGITS, p.LIMIT))
    ):
        raise ValueError("Changed training game or submissions")
    inputs = bank(db)
    validate(inputs, panel, train)
    store(models, predictions, dest)
    atomic_json(dest / "architecture.json", architecture(training, manifest))
    atomic_json(dest / "questions.json", inputs)
    atomic_json(dest / "example.json", example(inputs, note, raw))
    record = role_io.finish(dest, integrity.START_PLAYERS)
    return dict(
        model=verify(dest, digest(record)),
        dataset=manifest,
        sources={k: digest(v) for k, v in sources().items()},
        adapters=sh.adapter_hashes(training),
        package=digest(Path(__file__)),
        reader=digest(Path(player.__file__)),
        actions=digest(Path(ui.__file__)),
        reuse=digest(Path(common.__file__)),
        shared=digest(Path(role_io.__file__)),
        fit=digest(Path(r.__file__)),
    )


def inputs(games, d, h, ck):
    """Recover the trainer's entire integer game and all prompts from public tables."""
    first, _ = api.panels(games)
    labels = api.training(games)
    if any(d["inputs"][k] != v for k, v in labels.items()):
        raise ValueError("Changed teacher or lookup table")
    controls = (d["plan"], d["inputs"], first)
    tokens = d["tokens"]["groups"]
    packs = {k: enc.prepare(controls, k, ck, exhaustive=True) for k in ("train", "test")}
    if any(v[2] != tokens[k] for k, v in packs.items()):
        raise ValueError("Changed prompts or readout tokens")
    codec, batch, plan = packs["train"]
    delta = np.stack([g.changes(first[i]) for i in g.panel_ids("train")])
    actions = np.array(labels["teacher"], dtype=np.int64)
    payoff = g.payoffs(delta)
    ids = np.concatenate(
        [c.inputs(d["plan"]["train"][j : j + g.NEW]) for j in range(0, g.TRAIN, g.NEW)]
    )
    if not np.array_equal(ids, r.columns(d["plan"]["train"])):
        raise ValueError("Different action numbering")
    info = dict(
        rules=h["rules"],
        plan=h["plan"],
        training=h["inputs"],
        tokens=h["tokens"],
        archive=d["inputs"]["archive"],
        prefix_plan=plan,
        teacher=g.stamp(actions.tolist()),
        score=g.stamp(payoff.tolist()),
        columns=g.stamp(ids.tolist()),
        source=r.source(),
    )
    return codec, batch, info, actions, payoff, ids


def recover(folder, root, data, manifest, ck):
    db = api.evidence(data, sha256=manifest)
    d, h = api.joined.documents(db, api.PLANS)
    api.check(d, h)
    if any(digest(folder / name) != digest(src) for name, src in sources().items()):
        raise ValueError("Changed public sources")
    grades = api.replay(db)
    training, choices = d["fit"], d["choices"]
    games = {game.task["id"]: game for part in g.PARTS for game in api.games(db, part)}
    args = inputs(games, d, h, ck)
    expected = args[2]
    models = root / "models"
    play = root / "readout"
    for path, item in extras(models, play):
        copy_one(folder / item, path)
    for seed, role, _ in sh.options():
        copy_one(weights(folder, seed, role), models / str(seed) / (role + ".safetensors"))
    for seed in c.SEEDS:
        atomic_json(models / str(seed) / "receipt.json", training["run"]["seeds"][str(seed)])
    atomic_json(models / "plan.json", expected)
    atomic_json(models / "fit.json", training["run"])
    atomic_json(play / "run.json", choices["runs"][0])
    if p.audit.report(models, args) != training:
        raise ValueError("Could not recover the supervised and self-play objectives")
    _, raw = p.previous(play, p.plan(h["fit"], training), d["tokens"]["groups"]["test"])
    if (
        raw != api.recover_scores(db, d)[0]
        or grades["primary"] != d["result"]["primary"]
        or fit.read(folder / "questions.json") != bank(db)
        or fit.read(folder / "example.json") != ui.recorded(db)
    ):
        raise ValueError("Could not recover the launch choices")
    return dict(
        dataset=manifest,
        training=training["rows"],
        seeds=list(c.SEEDS),
        checks=training["checks"],
        choices=h["choices"],
        predictions=len(c.PLAYERS) * c.N,
        logits=choices["picks"]["logits"],
        scores=h["result"],
        primary=grades["primary"],
    )


def markers(folder, ck):
    from transformers import AutoTokenizer

    base = backbone.checkpoint("gpt-oss", ck, weights=False)
    tok = AutoTokenizer.from_pretrained(base, trust_remote_code=False, local_files_only=True)
    prompt = fit.read(folder / "example.json")["request"]["prompt"]
    config = fit.read(folder / "architecture.json")
    codec, _ = enc.old.common.encoder(ck)
    group = enc.old.tokenize([prompt], codec, exhaustive=True)
    text = config["template"].format(prompt=prompt)
    for j, marker in enumerate(config["markers"]):
        text += marker
        ids = tok.encode(text, add_special_tokens=False)
        pos = int(group.lengths[0, j])
        width = 4 if j < 16 else 8
        if group.ids[0, : pos + 1].tolist() != ids or any(
            tok.encode(text + str(i), add_special_tokens=False) != ids + [config["tokens"][6 + i]]
            for i in range(width)
        ):
            raise ValueError("Different continuation tokens for a query")
    return group.description


def check(folder, sha256, data, ck, skeleton):
    stamp = verify(folder, sha256)
    info = fit.read(folder / "architecture.json")
    ops = role_io.operators(folder, ck, skeleton)
    marks = markers(folder, ck)
    with TemporaryDirectory() as tmp:
        recovery = recover(folder, Path(tmp), data, info["dataset"], ck)
    return dict(
        model=stamp, recovery=recovery, package=digest(Path(__file__)), markers=marks, **ops
    )


@torch.no_grad()
def replay(folder, ck, *, sha256=None, guard=False):
    """Compute all launch scores from the actual checkpoint with no saved activations."""
    stamp = verify(folder, sha256)
    choices = fit.read(folder / "choices.json")
    training = fit.read(folder / "training.json")
    questions = fit.read(folder / "questions.json")
    plan = choices["runs"][0]["prefix"]["plan"]
    codec, tok = enc.old.common.encoder(ck)
    batch = enc.old.tokenize([q["prompt"] for q in questions], codec, exhaustive=True)
    if (
        batch.description != plan["tokens"]
        or tok != plan["tokenizer"]
        or codec.revision != plan["revision"]
    ):
        raise ValueError("Different test inputs")

    def load(seed, role):
        return fit.fit.reader(weights(folder, seed, role))

    with p.blocks.Guard(mib=fit.CAP_MIB, reserve=fit.RESERVE, local=guard) as check:
        net = p.blocks.Weights(backbone.checkpoint("gpt-oss", ck))
        states, now = enc.old.common.features(net, batch, plan, check)
        if now["sha256"] != choices["runs"][0]["prefix"]["sha256"]:
            raise ValueError("Different 35-block inputs")
        outputs = p.original.play(net, codec, states, check, load)
        actual = {k: v.tolist() for k, v in outputs.items()}
        panel = fit.read(folder / "inputs.json")
        train = fit.read(folder / "measurements.json")
        saved = payload(folder, training, choices, panel, train)
        if io.encode(actual) != io.encode(saved) or g.stamp(actual) != choices["payload"]:
            raise ValueError("Different logits from exported adapters")
        focused = fit.States(*states.take(slice(0, plan["final_batch"])))
        answer = player.single(
            net, codec, focused, 0, questions[0], "league", c.SEEDS[0], load, check
        )
        if answer != fit.read(folder / "example.json"):
            raise ValueError("Different first deployment")
    return dict(
        model=stamp["sha256"],
        choices=digest(folder / "choices.json"),
        prefix=now["sha256"],
        inputs=plan["tokens"]["inputs"],
        questions=c.N,
        predictions=len(c.PLAYERS) * c.N,
        logits=choices["picks"]["logits"],
        example=g.stamp(answer),
        package=digest(Path(__file__)),
    )
