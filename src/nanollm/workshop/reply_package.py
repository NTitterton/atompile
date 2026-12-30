"""Portable reply policies. Keep both optimizer and blind decisions reproducible."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from atompile import integrity
from atompile import reply_release as guide
from atompile.fetch import atomic_json, digest
from nanollm.posttrain import backbone

from . import feedback_package as old
from . import reply_designer as player
from . import reply_results as grade

p, s = grade.players, grade.s
fit, moves, model = p.fit, p.moves, p.model
archive, api, io, w = old.archive, old.api, old.role_io.peft_io, old.w
REPORTS = Path("reports")
NAME = guide.NAME
STAGE = Path("artifacts/experiments") / NAME
EXPORT = REPORTS / guide.EXPORT
AUDIT = REPORTS / guide.AUDIT
LAYOUT = integrity.REPLY_DESIGNERS


def weights(folder, mode, seed, role):
    name = moves.key(mode, seed, role)
    paths = {k: sub for _, _, _, k, sub in guide.variants()}
    return folder / paths[name] / "adapter_model.safetensors"


def architecture(manifest):
    cfg = old.architecture(fit.read(model.FITS["informed"]), manifest)
    del cfg["tester"]
    cfg.update(
        paths={k: path for _, _, _, k, path in guide.variants()},
        protocol=model.SPEC,
        controls=guide.parents(REPORTS),
        trained=list(moves.MODES),
        views={v: v for v in moves.MODES},
        inference=digest(Path(player.__file__)),
        objectives=dict(
            reply="Hold the request-specific optimal load distribution fixed during the update.",
            floor="Use only the reduction in the peak squared error.",
        ),
    )
    return cfg


def values(folder, doc):
    raw = {}
    for mode in moves.MODES:
        path = folder / "logits" / (mode + ".safetensors")
        if {digest(path)} != {r["scores"] for r in doc["runs"][mode]}:
            raise ValueError("Different test runs")
        batch = {k: v.numpy() for k, v in fit.fit.reader(path).items()}
        if moves.signature(batch, mode) != doc["picks"]["scores"][mode]:
            raise ValueError("Changed final-block scores")
        raw[mode] = batch
    return raw


def example(doc, raw, probes):
    return player.recorded(doc, raw, probes, "reply", moves.SEEDS[0])


def lineage(seal, manifest):
    paths = guide.files(REPORTS)
    doc, earlier, probes = p.locked(seal)
    results = fit.read(grade.OUT)
    book = fit.read(archive.RECEIPT)
    training = guide.check_lineage(paths, book, doc, results)
    if manifest != book["sha256"] or digest(grade.DETAIL) != results["raw"]:
        raise ValueError("Need the matching measurements")
    return doc, earlier, probes, training


def verify(folder, sha256=None):
    stamp = (
        integrity.verify(folder, sha256=sha256)
        if sha256 is not None
        else integrity.verify(folder, index=REPORTS / "experiments.json")
    )
    if stamp.get("experiment") != LAYOUT or any(
        digest(folder / name) != digest(src) for name, src in guide.files(REPORTS).items()
    ):
        raise ValueError("Different Best Reply bundle")
    cfg = fit.read(folder / "architecture.json")
    doc, _, probes, training = lineage(digest(p.PICKS), cfg["dataset"])
    if cfg != architecture(cfg["dataset"]) or fit.read(folder / "example.json") != example(
        doc, values(folder, doc), probes
    ):
        raise ValueError("Different policy configuration or first decision")
    adapters = guide.hashes(training)
    for _, _, _, key, sub in guide.variants():
        io.read(folder / sub, adapters[key])
    for mode, seed, kind, file in guide.extras():
        expected = training["modes"][mode]["run"]["seeds"][str(seed)]["files"]
        if digest(folder / file) != expected[kind + ".safetensors"]:
            raise ValueError("Different optimization trace")
    return stamp


def recover_scores(db, doc, earlier, probes, raw, train, blocked):
    """Decode blind moves, then recompute all control and new grades from raw trials."""
    if blocked != p.b.t.excluded():
        raise ValueError("Different set of valid drawings")
    baseline, previous, _, rows = api.replay(db)
    if (
        previous != earlier["picks"]
        or rows != grade.prior.stored()
        or baseline != fit.read(grade.prior.OUT)["results"]
    ):
        raise ValueError("Changed reference decisions")
    library = api.prior.library(train, blocked)
    picks = moves.decode(raw, previous, probes, blocked, library)
    if picks != doc["picks"]:
        raise ValueError("Different blind choices")
    p.cross_check(raw, probes, picks)
    combined = s.join(previous, picks)
    added = []
    for r in api.rounds(db, "test", blocked):
        i = len(added)
        if r.index != i or r.probe.pack() != probes[i].pack():
            raise ValueError("Different order of test requests")
        added.append(s.measure(i, r.probe, r.outcomes, rows[i], combined))
    if (
        added != grade.stored()
        or s.grade(rows, added, probes, blocked, previous, picks) != fit.read(grade.OUT)["results"]
    ):
        raise ValueError("Different outcomes")
    return len(added)


def build(root, dest, seal, manifest, data):
    doc, earlier, probes, training = lineage(seal, manifest)
    _, parents, runs, _, _ = p.sealed(doc["models"], doc["controls"])
    db = api.evidence(data, sha256=manifest)
    blocked = api.prior.source.w.exclusions(db)
    train = list(api.rounds(db, "train", blocked))
    if root.is_symlink() or (root / "best-reply").is_symlink():
        raise ValueError("Use real model and prediction folders")
    dest.mkdir()
    for name, src in guide.files(REPORTS).items():
        w.copy_one(src, dest / name)
    for mode in moves.MODES:
        folder = root / "best-reply" / mode
        with p.r.league.lock(folder, verify=True):
            p.loader(folder, mode, parents[mode], runs[mode])
            for m, seed, role, _, _ in guide.variants():
                if m == mode:
                    target = weights(dest, m, seed, role)
                    w.copy_one(folder / str(seed) / (role + ".safetensors"), target)
                    atomic_json(target.parent / "adapter_config.json", io.config())
            for m, seed, kind, file in guide.extras():
                if m == mode:
                    w.copy_one(folder / str(seed) / (kind + ".safetensors"), dest / file)
        for i, expected in enumerate(doc["runs"][mode], 1):
            path = root / ("best-reply-play-" + str(i))
            info, values_i = p.load(path, mode)
            if info != expected or moves.signature(values_i, mode) != doc["picks"]["scores"][mode]:
                raise ValueError("Different recorded scores")
        w.copy_one(
            root / "best-reply-play-1" / mode / "scores.safetensors",
            dest / "logits" / (mode + ".safetensors"),
        )
    raw = values(dest, doc)
    recover_scores(db, doc, earlier, probes, raw, train, blocked)
    atomic_json(dest / "architecture.json", architecture(manifest))
    atomic_json(dest / "example.json", example(doc, raw, probes))
    saved = old.role_io.finish(dest, LAYOUT)
    return dict(
        model=verify(dest, digest(saved)),
        dataset=manifest,
        sources=guide.pins(guide.files(REPORTS)),
        adapters=guide.hashes(training),
        **guide.study(REPORTS),
    )


def parents(controls):
    paths = {mode: controls / name for mode, name in guide.CONTROLS.items()}
    if controls.is_symlink():
        raise ValueError("Use real control bundles")
    for mode, sha in guide.parents(REPORTS).items():
        parent = old if mode == "informed" else old.old
        parent.verify(paths[mode], sha)
    return paths


def unpack(folder, root, training, mode, prepared):
    for m, seed, role, _, _ in guide.variants():
        if mode == m:
            w.copy_one(weights(folder, m, seed, role), root / str(seed) / (role + ".safetensors"))
    for m, seed, kind, file in guide.extras():
        if mode == m:
            w.copy_one(folder / file, root / str(seed) / (kind + ".safetensors"))
    run = training["modes"][mode]["run"]
    for seed in moves.SEEDS:
        atomic_json(root / str(seed) / "receipt.json", run["seeds"][str(seed)])
    atomic_json(root / "fit.json", run)
    atomic_json(root / "plan.json", model.experiment(mode, prepared[1]))


def recover(folder, root, data, manifest, ck, controls):
    doc, earlier, probes, training = lineage(digest(p.PICKS), manifest)
    inputs = parents(controls)
    db = api.evidence(data, sha256=manifest)
    blocked = api.prior.source.w.exclusions(db)
    train = list(api.rounds(db, "train", blocked))
    labels = root / "trials.i64"
    with labels.open("xb") as stream:
        for row in train:
            stream.write(row.outcomes[0][api.K :].astype("<i8", copy=False).tobytes())
    for mode, parent in inputs.items():
        prepared = model.prepare(mode, labels, ck)
        if [x.probe.pack() for x in train] != [z.pack() for z in prepared[0].probes]:
            raise ValueError("Different training prompts")
        choices = fit.read(parent / "choices.json")
        source, _ = old.earlier.unpack(
            parent,
            root / mode / "controls",
            fit.read(parent / "training.json"),
            choices if mode == "plain" else old.first(choices),
            prepared[0].plan,
        )
        new = root / mode / "current"
        unpack(folder, new, training, mode, prepared)
        if p.audit.audit(mode, new, source, prepared) != training["modes"][mode]:
            raise ValueError("Changed optimizer trace or scores")
        _, _, plan = old.inputs.context(ck, probes, doc["observations"], mode)
        if any(plan != run["prefix"]["plan"] for run in doc["runs"][mode]):
            raise ValueError("Different prompt tokens")
    count = recover_scores(db, doc, earlier, probes, values(folder, doc), train, blocked)
    return dict(
        dataset=manifest,
        training=len(train),
        questions=count,
        predictions=count * len(moves.DESIGNERS),
        logits=doc["picks"]["logits"],
        choices=digest(p.PICKS),
        scores=digest(grade.OUT),
        checks={k: item["checks"] for k, item in training["modes"].items()},
    )


def operators(folder, ck, skeleton):
    import peft
    import transformers

    base = backbone.checkpoint("gpt-oss", ck, weights=False)
    config = transformers.AutoConfig.from_pretrained(
        base, local_files_only=True, trust_remote_code=False
    )
    hashes = guide.hashes(fit.read(folder / "training.json"))
    checks = {}
    for _, _, _, name, sub in guide.variants():
        path = folder / sub
        raw = io.read(path, hashes[name])
        net = io.load_peft(skeleton(config), path, raw)
        del net
        checks[name] = io.operators(path, raw)
    return dict(
        peft=peft.__version__,
        transformers=transformers.__version__,
        tokenizer=digest(base / "tokenizer.json"),
        operators=checks,
        markers=old.markers(folder, ck),
        loader=digest(Path(io.__file__)),
    )


def check(folder, sha256, data, ck, skeleton, controls):
    stamp = verify(folder, sha256)
    manifest = fit.read(folder / "architecture.json")["dataset"]
    checks = operators(folder, ck, skeleton)
    with TemporaryDirectory() as tmp:
        recovery = recover(folder, Path(tmp), data, manifest, ck, controls)
    return dict(model=stamp, recovery=recovery, operators=checks, **guide.study(REPORTS))


@torch.no_grad()
def replay(folder, ck, controls, *, sha256=None, guard=False):
    """Exercise the twelve new and six original adapters on the two matching prompts."""
    stamp = verify(folder, sha256)
    inputs = parents(controls)
    doc, _, probes = p.locked(digest(p.PICKS))
    recorded = {}
    logits = decisions = 0
    with p.r.blocks.Guard(mib=fit.CAP_MIB, reserve=fit.RESERVE, local=guard) as check:
        net = p.r.blocks.Weights(backbone.checkpoint("gpt-oss", ck))
        for mode, path in inputs.items():
            codec, batch, plan = old.inputs.context(ck, probes, doc["observations"], mode)
            hidden, now = old.q.extract(net, batch, plan, check)
            for run in doc["runs"][mode]:
                p.compare_prefix(now, run["prefix"])
            states = fit.States(hidden.cuda(), batch.lengths.cuda())

            def previous(seed, role, parent=path):
                return fit.fit.reader(old.weights(parent, seed, role))

            def current(seed, role, m=mode):
                return fit.fit.reader(weights(folder, m, seed, role))

            outputs = p.play(net, codec, states, check, previous, current, mode)
            checks = moves.signature({k: v.numpy() for k, v in outputs.items()}, mode)
            if checks != doc["picks"]["scores"][mode]:
                raise ValueError("Different test logits")
            recorded[mode] = dict(
                input_ids=plan["tokens"]["inputs"], prefix=now["sha256"], scores=checks
            )
            logits += sum(x.numel() for x in outputs.values())
            decisions += (len(outputs) - len(moves.references(mode))) * moves.N
            one = fit.States(*states.take(slice(0, plan["final_batch"])))
            raw = {mode: {k: v.numpy() for k, v in outputs.items()}}
            for seed in moves.SEEDS:
                for role in moves.ROLES:
                    item = player.single(
                        net,
                        codec,
                        one,
                        0,
                        player.api.REQUESTS[0],
                        probes[0],
                        role,
                        seed,
                        current,
                        check,
                        mode,
                    )
                    if dict(index=0, trained=mode, **item) != player.recorded(
                        doc, raw, probes, role, seed, view=mode
                    ):
                        raise ValueError("Standalone and batch predictions disagree")
            del one, states, outputs, hidden, raw
            torch.cuda.empty_cache()
    return dict(
        model=stamp["sha256"],
        controls=guide.parents(REPORTS),
        choices=digest(p.PICKS),
        prompts=recorded,
        example=digest(folder / "example.json"),
        questions=moves.N,
        predictions=decisions,
        logits=logits,
    )
