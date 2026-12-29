"""Export and recover all twelve Whole Pattern designer and tester adapters."""

from __future__ import annotations

import hashlib
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from atompile import integrity
from atompile.fetch import atomic_json, digest
from nanollm.posttrain import backbone

from . import pattern_archive as archive
from . import pattern_player as player
from . import role_io
from . import shim_package as sh

p, r, fit, enc = player.p, player.r, player.fit, player.enc
api, g, c, s, a = archive.api, archive.g, archive.c, archive.s, archive.a
NAME = "pattern-players"
STAGE = Path("artifacts/experiments") / NAME
CARD = Path("cards/pattern-players.md")
EXPORT = Path("reports/pattern-players-export.json")
AUDIT = Path("reports/pattern-players-audit.json")
weights = sh.weights
MODES = ("scores",)


def sources():
    return {
        "README.md": CARD,
        "settings.json": a.CFG,
        "hardware.json": sh.shims.study.SEAL,
        "shims.json": sh.shims.CONFIG,
        "inputs.json": a.PLAN,
        "measurements.json": s.f.REPORTS["train"],
        "teacher.json": p.t.REPORT,
        "training.json": r.FIT,
        "choices.json": p.PICKS,
        "evaluation.json": s.f.REPORTS["test"],
        "results.json": archive.grade.STUDY,
    }


def architecture(training, manifest):
    info = sh.architecture(training, manifest)
    cfg = training["run"]["prefix_plan"]
    info.update(
        protocol=a.PIN,
        revision=cfg["revision"],
        prompt_module=digest(Path(g.__file__)),
        inference=digest(Path(player.__file__)),
        width=enc.WIDTH,
        pad_right=199999,
        markers=list(g.MARKERS),
        query_offsets=cfg["tokens"]["offsets"],
        masks=list(g.MASKS),
        prefix_batch=cfg["microbatch"],
        final_batch=cfg["final_batch"],
        designer="At query j from 0 to 15, use the four logits 0 to 3 for tooth j.",
        tester="At query 16, use the tester logits for 0 to 7 minus the base logits in float32.",
        rule="Append all 17 markers once with no answers. Use the first maximum in each row. Keep the designer and tester weights separate.",
    )
    return info


def payload(folder, training, choices):
    role_io.check_scores(folder, training, dict(scores=choices), MODES)
    data = {k: v.tolist() for k, v in fit.fit.reader(folder / "logits/scores.safetensors").items()}
    if choices["payload"] != a.stamp(data) or api.p.decode(data, api.p.N)[0] != choices["picks"]:
        raise ValueError("Corrupted raw policy choices")
    return data


def example(choices, raw):
    return player.recorded(choices, raw, "league", g.SEEDS[0])


def verify(folder, sha256=None):
    stamp = (
        integrity.verify(folder, sha256=sha256)
        if sha256 is not None
        else integrity.verify(folder, index=Path("reports/experiments.json"))
    )
    if stamp.get("experiment") != integrity.PATTERN_PLAYERS or any(
        digest(folder / name) != digest(src) for name, src in sources().items()
    ):
        raise ValueError("Different Whole Pattern package or public study")
    dataset = fit.read(archive.RECEIPT)
    choices = fit.read(folder / "choices.json")
    training = p.sealed(choices["fit"])
    results = fit.read(folder / "results.json")
    expected = p.plan(choices["fit"], training)
    if (
        any(choices[k] != v or choices["run"][k] != v for k, v in expected.items())
        or dataset["protocol"] != a.PIN
        or results["choices"] != dataset["choices"]
        or results["choices"] != digest(p.PICKS)
        or results["test"] != digest(s.f.REPORTS["test"])
        or results["fit"] != digest(r.FIT)
        or fit.read(folder / "architecture.json") != architecture(training, dataset["sha256"])
    ):
        raise ValueError("Changed study or readout protocol")
    raw = payload(folder, training, choices)
    if fit.read(folder / "example.json") != example(choices, raw):
        raise ValueError("Different first submission")
    return stamp


def copy_one(src, dest):
    if src.is_symlink() or not src.is_file() or dest.is_symlink() or dest.exists():
        raise ValueError("Expected regular input and unused output")
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dest)


def extras(models, predictions):
    for name, path in role_io.extras(MODES):
        source = models if path.parts[0] == "models" else predictions
        yield source.joinpath(*path.parts[1:]), Path("logits") / (name + ".safetensors")


def store(models, predictions, dest):
    if (
        models.is_symlink()
        or predictions.is_symlink()
        or any((models / str(k)).is_symlink() for k in g.SEEDS)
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
    choices, raw, _ = p.locked(seal)
    training = fit.read(r.FIT)
    receipt = fit.read(archive.RECEIPT)
    if (
        receipt["sha256"] != manifest
        or receipt["choices"] != seal
        or fit.read(models / "fit.json") != training["run"]
        or fit.read(predictions / "run.json") != choices["run"]
    ):
        raise ValueError("Different inputs or predictions")
    db = api.evidence(data, sha256=manifest)
    if api.decoded(db)[0] != raw:
        raise ValueError("Different decisions from released data")
    store(models, predictions, dest)
    atomic_json(dest / "architecture.json", architecture(training, manifest))
    atomic_json(dest / "example.json", example(choices, raw))
    record = role_io.finish(dest, integrity.PATTERN_PLAYERS)
    return dict(
        model=verify(dest, digest(record)),
        dataset=manifest,
        sources={k: digest(v) for k, v in sources().items()},
        adapters=sh.adapter_hashes(training),
        package=digest(Path(__file__)),
        reader=digest(Path(player.__file__)),
        common=digest(Path(sh.__file__)),
        shared=digest(Path(role_io.__file__)),
        fit=digest(Path(r.__file__)),
    )


def unpack(folder, root, training, choices):
    models, predictions = root / "models", root / "predictions"
    for path, item in extras(models, predictions):
        copy_one(folder / item, path)
    for seed, role, _ in sh.options():
        copy_one(weights(folder, seed, role), models / str(seed) / (role + ".safetensors"))
    run = training["run"]
    plan = {
        k: run[k]
        for k in (
            "protocol",
            "ledger",
            "training",
            "teacher",
            "actions",
            "tiles",
            "source",
            "prefix_plan",
        )
    }
    for seed in g.SEEDS:
        atomic_json(models / str(seed) / "receipt.json", run["seeds"][str(seed)])
    atomic_json(models / "plan.json", plan)
    atomic_json(models / "fit.json", run)
    atomic_json(predictions / "run.json", choices["run"])
    return models, predictions


def inputs(db, training, ck):
    """Regenerate labels and all training rewards straight from released tables."""
    teacher = p.t.restore(training["teacher"])
    targets = teacher["solutions"]["targets"]
    if (
        archive.targets(targets).to_pylist() != list(api.rows(db, "targets", "train"))
        or api.exclusions(db) != p.t.excluded()
    ):
        raise ValueError("Different optimizer labels or balance bounds")
    actions = np.array([c.ring.digits(g.read(row["word"])) for row in targets])
    raw = np.empty((len(targets), 8, 16, 256), dtype=np.int64)
    records = s.verify_file(s.f.REPORTS["train"], training["training"])["rows"]
    for i, record in enumerate(records):
        panel = api.panel(db, "train", i)
        api.verify(i, panel, record)
        window = c.windows(panel.sums())
        for band in range(g.BANDS["train"]):
            item = i * g.BANDS["train"] + band
            raw[item] = c.band(window, band)
    if len(records) != g.SIZE["train"] or len(targets) != len(g.requests("train")):
        raise ValueError("Incomplete reward reconstruction")
    codec, batch, context = enc.prepare("train", ck)
    plan = dict(
        protocol=a.PIN,
        ledger=s.LEDGER,
        training=training["training"],
        teacher=training["teacher"],
        actions=a.stamp(actions.tolist()),
        tiles=hashlib.sha256(memoryview(raw.astype("<i8", copy=False))).hexdigest(),
        source=r.source(),
        prefix_plan=context,
    )
    if any(training["run"][k] != v for k, v in plan.items()):
        raise ValueError("Different training inputs, actions or reward table")
    return codec, batch, plan, actions, raw


def recover(folder, root, data, manifest, ck):
    db = api.evidence(data, sha256=manifest)
    training = fit.read(folder / "training.json")
    choices = fit.read(folder / "choices.json")
    models, predictions = unpack(folder, root, training, choices)
    if p.audit.report(models, inputs(db, training, ck)) != training:
        raise ValueError("Could not recover training objectives")
    note, logits = p.proposals(predictions, ck, choices["fit"])
    recorded, picks, probs = api.decoded(db)
    if (
        choices != note
        or logits != recorded
        or picks != note["picks"]
        or api.grades(db, picks, probs, note["controls"])
        != fit.read(folder / "results.json")["metrics"]
    ):
        raise ValueError("Could not recover choices or aggregate grades")
    return dict(
        dataset=manifest,
        training=training["rows"],
        seeds=list(g.SEEDS),
        checks=training["checks"],
        choices=digest(p.PICKS),
        predictions=api.COUNTS["decisions"]["test"],
        logits=picks["logits"],
        scores=digest(archive.grade.STUDY),
    )


def markers(folder, ck):
    from transformers import AutoTokenizer

    base = backbone.checkpoint("gpt-oss", ck, weights=False)
    tok = AutoTokenizer.from_pretrained(base, trust_remote_code=False, local_files_only=True)
    prompt = fit.read(folder / "example.json")["prompt"]
    config = fit.read(folder / "architecture.json")
    codec, _ = enc.common.encoder(ck)
    group = enc.tokenize([prompt], codec, exhaustive=True)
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
    """Never use the training activation cache for a replay."""
    stamp = verify(folder, sha256)
    training = fit.read(folder / "training.json")
    choices = fit.read(folder / "choices.json")
    codec, batch, plan = p.prepare(training, ck, True)
    info = choices["run"]["prefix"]
    if info["plan"] != plan:
        raise ValueError("Different deployment inputs")

    def load(seed, role):
        return fit.fit.reader(weights(folder, seed, role))

    with p.blocks.Guard(mib=fit.CAP_MIB, reserve=fit.RESERVE, local=guard) as check:
        net = p.blocks.Weights(backbone.checkpoint("gpt-oss", ck))
        states, now = enc.common.features(net, batch, plan, check)
        if now["sha256"] != info["sha256"]:
            raise ValueError("Different 35-block input to final block")
        outputs = p.play(net, codec, states, check, load)
        actual = {k: v.tolist() for k, v in outputs.items()}
        if (
            actual != payload(folder, training, choices)
            or api.p.decode(actual, api.p.N)[0] != choices["picks"]
        ):
            raise ValueError("Different deployment scores")
        focused = fit.States(*states.take(slice(0, plan["final_batch"])))
        example = player.single(
            net, codec, focused, 0, g.requests("test")[0], "league", g.SEEDS[0], load, check
        )
        expected = fit.read(folder / "example.json")
        if expected != dict(index=0, **example):
            raise ValueError("Example differs from the batched inference")
    return dict(
        model=stamp["sha256"],
        choices=digest(p.PICKS),
        prefix=now["sha256"],
        inputs=plan["tokens"]["inputs"],
        questions=api.p.N,
        predictions=api.COUNTS["decisions"]["test"],
        logits=choices["picks"]["logits"],
        example=a.stamp(expected),
        package=digest(Path(__file__)),
    )
