"""Package twelve Pair Trial adapters, saved scores and reproducible optimizer traces."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from atompile import integrity
from atompile.fetch import atomic_json, digest
from nanollm.posttrain import backbone

from . import combination_package as earlier
from . import pair_archive as archive
from . import pair_designer as player
from . import pattern_package as w
from . import role_io
from . import shim_package as sh

p, f, b = archive.p, archive.p.f, archive.b
api, m, g = archive.api, archive.m, archive.g
fit, enc, weights = f.fit, f.r.enc, sh.weights
NAME = "pair-designers"
STAGE = Path("artifacts/experiments") / NAME
CARD = Path("cards/pair-designers.md")
EXPORT = Path("reports/pair-designers-export.json")
AUDIT = Path("reports/pair-designers-audit.json")


def sources():
    files = {
        "README.md": CARD,
        "settings.json": f.labels.RULES,
        "hardware.json": sh.shims.study.SEAL,
        "shims.json": sh.shims.CONFIG,
        "game.json": b.a.CFG,
        "controls.json": b.RULES,
        "measurements.json": b.sweep.f.REPORTS["train"],
        "teacher.json": b.t.REPORT,
        "inputs.json": b.PLAN,
        "feedback.json": b.REPORT,
        "markers.json": f.query.TOKENS,
        "labels.json": f.labels.TRAIN,
        "evaluation.json": archive.parent.f.REPORT,
        "observations.json": b.OBS,
        "results.json": archive.grade.OUT,
    }
    files.update({"training.json": f.REPORT, "choices.json": p.PICKS})
    return files


def architecture(training, manifest):
    info = sh.architecture(training, manifest)
    cfg = training["run"]["prefix_plan"]
    info.update(
        protocol=f.labels.PIN,
        revision=cfg["revision"],
        prompt_module=digest(Path(g.__file__)),
        inference=digest(Path(player.__file__)),
        words=list(g.WORDS),
        tokens=cfg["actions"],
        width=enc.WIDTH,
        pad_right=199999,
        markers=list(g.game.MARKERS),
        query_offsets=cfg["tokens"]["offsets"],
        masks=list(g.game.MASKS),
        prefix_batch=cfg["microbatch"],
        final_batch=cfg["final_batch"],
        designer="Read scores of 10 through 36 at each of 16 start positions. Form one distribution over all 432 trials.",
        tester="Read 0 through 7 at marker T. Subtract the frozen scores and take the first maximum.",
        rule="Use a fresh reference on the same batch. Subtract in float32. Add the physical prior in float64. Break ties by predicted peak, sum and word.",
        temperature=g.TEMP,
        floor=g.FLOOR,
        scale=g.SCALE,
    )
    return info


def study():
    return dict(
        package=digest(Path(__file__)),
        reader=digest(Path(player.__file__)),
        common=digest(Path(sh.__file__)),
        shared=digest(Path(role_io.__file__)),
        scripts=b.a.modules(earlier, w, p, p.audit, f, f.query, player.original, api, m, g),
    )


def example(choices, raw):
    return player.recorded(choices, raw, f.labels.feedback("test"), "league", g.game.SEEDS[0])


def verify(folder, sha256=None):
    stamp = (
        integrity.verify(folder, sha256=sha256)
        if sha256 is not None
        else integrity.verify(folder, index=Path("reports/experiments.json"))
    )
    if stamp.get("experiment") != integrity.PAIR_DESIGNERS or any(
        digest(folder / name) != digest(v) for name, v in sources().items()
    ):
        raise ValueError("Different trial model package")
    results, picks, raw, _ = archive.committed()
    data = fit.read(archive.RECEIPT)
    training = fit.read(f.REPORT)
    choices = fit.read(p.PICKS)
    if (
        data["protocol"] != f.labels.PIN
        or data["choices"] != results["choices"]
        or choices["picks"] != picks
        or choices["runs"][0]["scores"] != choices["runs"][1]["scores"]
        or fit.read(folder / "architecture.json") != architecture(training, data["sha256"])
        or fit.read(folder / "example.json") != example(choices, raw)
    ):
        raise ValueError("Different configuration or sample proposal")
    modes = {k: dict(run=v) for k, v in zip(earlier.MODES, choices["runs"], strict=True)}
    role_io.check_scores(folder, training, modes, earlier.MODES)
    saved = fit.fit.reader(folder / "logits/scores.safetensors")
    if m.pack({k: v.numpy() for k, v in saved.items()}) != m.pack(raw):
        raise ValueError("Different released decisions")
    return stamp


def build(models, predictions, dest, seal, manifest, data):
    doc = fit.read(archive.RECEIPT)
    if doc["sha256"] != manifest or doc["choices"] != seal or seal != digest(p.PICKS):
        raise ValueError("Need matched dataset and submissions")
    db = api.evidence(data, sha256=manifest)
    results, picks, raw, _ = archive.committed()
    if api.grades(db) != results["results"]:
        raise ValueError("Unexpected grades")
    training = fit.read(f.REPORT)
    choices = fit.read(p.PICKS)
    dest.mkdir()
    for name, file in sources().items():
        w.copy_one(file, dest / name)
    earlier.store(models, predictions, dest, training, choices)
    atomic_json(dest / "architecture.json", architecture(training, manifest))
    atomic_json(dest / "example.json", example(choices, raw))
    record = role_io.finish(dest, integrity.PAIR_DESIGNERS)
    return dict(
        model=verify(dest, digest(record)),
        dataset=manifest,
        sources={k: digest(v) for k, v in sources().items()},
        adapters=sh.adapter_hashes(training),
        **study(),
    )


def recover(folder, root, data, manifest, ck):
    """Regenerate the training labels directly from the public Arrow rows."""
    training = fit.read(folder / "training.json")
    doc = fit.read(folder / "choices.json")
    _, plan = p.sealed(doc["models"])
    db = api.evidence(data, sha256=manifest)
    blocked = api.source.w.exclusions(db)
    if blocked != b.t.excluded():
        raise ValueError("Changed exclusions")
    splits = {k: list(api.rounds(db, k, blocked)) for k in g.game.PARTS}
    for part, items in splits.items():
        if [v.probe.pack() for v in items] != [u.pack() for u in f.labels.feedback(part)]:
            raise ValueError("Different feedback")
    train, test = splits["train"], splits["test"]
    labels = root / "trials.i64"
    with labels.open("xb") as out:
        for row in train:
            out.write(row.outcomes[0][g.KNOWN :].astype("<i8", copy=False).tobytes())
    prepared = f.inputs(labels, training["training"], training["markers"], ck)
    models, predictions = earlier.unpack(folder, root, training, doc, prepared.plan)
    if p.audit.report(models, prepared) != training:
        raise ValueError("Different training history after recovering the release")
    _, _, context = f.query.checked("test", doc["markers"], ck)
    picks, rates, raw = api.decisions(db, test, blocked, api.library(train, blocked))
    for folder in predictions:
        _, items = p.read_once(folder, plan, context)
        if m.pack(items) != m.pack(raw):
            raise ValueError("Different saved test scores")
    if p.locked(digest(p.PICKS), labels)[0] != doc or picks != doc["picks"]:
        raise ValueError("Reconstruction changed choices")
    measured = [api.score.measure(item.index, item.probe, item.outcomes, picks) for item in test]
    if (
        api.score.grade(measured, [r.probe for r in test], blocked, picks, rates)
        != fit.read(archive.grade.OUT)["results"]
    ):
        raise ValueError("Changed scores after export")
    return dict(
        dataset=manifest,
        training=len(train),
        checks=training["checks"],
        seeds=list(g.game.SEEDS),
        predictions=api.COUNTS["decisions"]["test"],
        choices=digest(p.PICKS),
        logits=picks["logits"],
        scores=digest(archive.grade.OUT),
        questions=len(test),
    )


def markers(folder, ck):
    from transformers import AutoTokenizer

    base = backbone.checkpoint("gpt-oss", ck, weights=False)
    tok = AutoTokenizer.from_pretrained(base, trust_remote_code=False, local_files_only=True)
    prompt = fit.read(folder / "example.json")["prompt"]
    config = fit.read(folder / "architecture.json")
    codec, _ = enc.common.encoder(ck)
    group = enc.tokenize([prompt], codec)
    text = config["template"].format(prompt=prompt)
    if config["tokens"] != f.query.vocabulary(codec):
        raise ValueError("Changed native vocabulary")
    for j, marker in enumerate(config["markers"]):
        text += marker
        ids = tok.encode(text, add_special_tokens=False)
        pos = int(group.lengths[0, j])
        slot = slice(27) if j < 16 else slice(27, None)
        if group.ids[0, : pos + 1].tolist() != ids or any(
            tok.encode(text + word, add_special_tokens=False) != ids + [code]
            for word, code in zip(g.WORDS[slot], config["tokens"][slot], strict=True)
        ):
            raise ValueError("Different trial code at a query")
    return group.description


def check(folder, sha256, data, ck, skeleton):
    stamp = verify(folder, sha256)
    manifest = fit.read(folder / "architecture.json")["dataset"]
    operators = dict(**role_io.operators(folder, ck, skeleton), markers=markers(folder, ck))
    with TemporaryDirectory() as tmp:
        recovery = recover(folder, Path(tmp), data, manifest, ck)
    return dict(model=stamp, recovery=recovery, operators=operators, **study())


@torch.no_grad()
def replay(folder, ck, *, sha256=None, guard=False):
    """Repeat every prediction from portable adapters and verify a standalone call."""
    stamp = verify(folder, sha256)
    doc = fit.read(folder / "choices.json")
    probes = f.labels.feedback("test")
    codec, batch, plan = f.query.checked("test", doc["markers"], ck)
    if any(row["prefix"]["plan"] != plan for row in doc["runs"]):
        raise ValueError("Different prompt batch")

    def load(seed, role):
        return fit.fit.reader(weights(folder, seed, role))

    with f.r.blocks.Guard(mib=fit.CAP_MIB, reserve=fit.RESERVE, local=guard) as check:
        net = f.r.blocks.Weights(backbone.checkpoint("gpt-oss", ck))
        states, now = enc.common.features(net, batch, plan, check)
        if any(now["sha256"] != row["prefix"]["sha256"] for row in doc["runs"]):
            raise ValueError("Different test activations")
        outputs = p.play(net, codec, states, check, load)
        if m.pack({k: v.numpy() for k, v in outputs.items()}) != p.load():
            raise ValueError("Different raw test decisions")
        one = fit.States(*states.take(slice(0, plan["final_batch"])))
        trial = player.single(
            net, codec, one, 0, g.q.TEST[0], probes[0], "league", g.game.SEEDS[0], load, check
        )
    expected = fit.read(folder / "example.json")
    if expected != dict(index=0, **trial):
        raise ValueError("Different standalone decision")
    return dict(
        model=stamp["sha256"],
        choices=digest(p.PICKS),
        input_ids=plan["tokens"]["inputs"],
        prefix=now["sha256"],
        example=b.a.stamp(expected),
        questions=m.N,
        predictions=api.COUNTS["decisions"]["test"],
        logits=sum(v.numel() for v in outputs.values()),
    )
