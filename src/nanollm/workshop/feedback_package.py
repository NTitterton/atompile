"""Export the informed adapters, assignments, optimizer traces and both sets of test scores."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from atompile import integrity
from atompile.fetch import atomic_json, digest
from nanollm.posttrain import backbone

from . import feedback_archive as archive
from . import feedback_designer as player
from . import pair_package as old

p, b, q, m = archive.players, archive.b, archive.q, archive.m
api, grid, inputs = archive.api, archive.grid, archive.inputs
driver, fit, weights = p.audit.driver, p.fit, old.weights
earlier, sh, role_io, w = old.earlier, old.sh, old.role_io, old.w
NAME = "feedback-designers"
STAGE = Path("artifacts/experiments") / NAME
CARD = Path("cards/feedback-designers.md")
EXPORT = Path("reports/feedback-designers-export.json")
AUDIT = Path("reports/feedback-designers-audit.json")
CONTROLS = "9651621fea3d7441da5cac2e91826c1926c96ca1c6e81e6e03f3cae5230ff0ac"
LAYOUT = integrity.FEEDBACK_DESIGNERS


def sources():
    common = old.sources()
    common.update(
        {
            "README.md": CARD,
            "pair.json": common["settings.json"],
            "settings.json": grid.SPEC,
            "placements.json": grid.PLAN,
            "grid.json": grid.TABLES,
            "observations.json": inputs.REPORT,
            "evaluation.json": inputs.TOKENS,
            "markers.json": q.TOKENS,
            "baseline.json": old.EXPORT,
            "training.json": driver.REPORT,
            "choices.json": p.PICKS,
            "results.json": archive.grade.OUT,
        }
    )
    return common


def architecture(training, manifest):
    reference = p.audit.matching(training["run"])
    cfg = old.architecture(reference, manifest)
    new = training["run"]["prefix_plan"]
    if (
        new != training["run"]["prefix"]["plan"]
        or new["actions"] != cfg["tokens"]
        or new["tokens"]["offsets"] != cfg["query_offsets"]
        or new["tokens"]["width"] != q.WIDTH
        or new["microbatch"] != cfg["prefix_batch"]
        or new["final_batch"] != cfg["final_batch"]
        or new["revision"] != cfg["revision"]
    ):
        raise ValueError("Expected the same markers and answer vocabulary")
    cfg.update(
        protocol=grid.PIN,
        inference=digest(Path(player.__file__)),
        prompt_module=digest(Path(m.api.__file__)),
        width=q.WIDTH,
        controls=CONTROLS,
        trained="informed",
        views=dict(zip(m.VIEWS, earlier.MODES, strict=True)),
        cue="After the signed load range, name the hardest two loads on the incumbent and the rounded cost gap.",
    )
    return cfg


def study():
    return dict(
        package=digest(Path(__file__)),
        reader=digest(Path(player.__file__)),
        common=digest(Path(sh.__file__)),
        shared=digest(Path(role_io.__file__)),
        controls=CONTROLS,
        scripts=b.a.modules(
            earlier,
            w,
            old,
            p,
            p.audit,
            driver,
            inputs,
            q,
            player.previous,
            api,
            api.prior,
            archive,
            m,
            m.api,
            m.g,
        ),
    )


def first(doc):
    """Keep the first output of each prompt. The second scores must be bit-identical."""
    data = []
    for view in m.VIEWS:
        one, two = doc["runs"][view]
        if one["scores"] != two["scores"] or one["prompt"] != view or two["prompt"] != view:
            raise ValueError("Unmatched prompt repetitions")
        data.append(one)
    return dict(runs=data)


def values(folder, doc):
    raw = {}
    for view, mode in zip(m.VIEWS, earlier.MODES, strict=True):
        path = folder / "logits" / (mode + ".safetensors")
        if digest(path) != doc["runs"][view][0]["scores"]:
            raise ValueError("Different submitted scores")
        data = {k: v.numpy() for k, v in fit.fit.reader(path).items()}
        if m.signature(data, view) != doc["picks"]["scores"][view]:
            raise ValueError("Different output arrays")
        raw[view] = data
    return raw


def example(doc, raw):
    probes = inputs.observations(doc["observations"])
    return player.recorded(doc, raw, probes, "league", p.r.SEEDS[0])


def verify(folder, sha256=None):
    stamp = (
        integrity.verify(folder, sha256=sha256)
        if sha256 is not None
        else integrity.verify(folder, index=Path("reports/experiments.json"))
    )
    if stamp.get("experiment") != LAYOUT or any(
        digest(folder / name) != digest(src) for name, src in sources().items()
    ):
        raise ValueError("Different Load Feedback package")
    results, doc, _ = archive.committed()
    choices = first(doc)
    training = fit.read(driver.REPORT)
    data = fit.read(archive.RECEIPT)
    if (
        data["choices"] != results["choices"]
        or data["protocol"] != grid.PIN
        or fit.read(old.EXPORT)["model"]["sha256"] != CONTROLS
        or fit.read(folder / "architecture.json") != architecture(training, data["sha256"])
        or fit.read(folder / "example.json") != example(doc, values(folder, doc))
    ):
        raise ValueError("Wrong training or test configuration")
    modes = {k: dict(run=v) for k, v in zip(earlier.MODES, choices["runs"], strict=True)}
    role_io.check_scores(folder, training, modes, earlier.MODES)
    return stamp


def build(models, predictions, dest, seal, manifest, data):
    record = fit.read(archive.RECEIPT)
    if record["sha256"] != manifest or record["choices"] != seal or seal != digest(p.PICKS):
        raise ValueError("Need matched choices and data")
    db = api.evidence(data, sha256=manifest)
    results, doc, detail = archive.committed()
    training = fit.read(driver.REPORT)
    raw = archive.scores(predictions, doc)
    scores, picks, ratings, actual = api.replay(db)
    if (
        scores != results["results"]
        or picks != doc["picks"]
        or detail != actual
        or any(m.signature(ratings[k], k) != m.signature(raw[k], k) for k in m.VIEWS)
    ):
        raise ValueError("Different replay against the signed decisions")
    dest.mkdir()
    for name, path in sources().items():
        w.copy_one(path, dest / name)
    earlier.store(models, [predictions[0] / view for view in m.VIEWS], dest, training, first(doc))
    atomic_json(dest / "architecture.json", architecture(training, manifest))
    atomic_json(dest / "example.json", example(doc, raw))
    saved = role_io.finish(dest, LAYOUT)
    return dict(
        model=verify(dest, digest(saved)),
        dataset=manifest,
        sources={k: digest(v) for k, v in sources().items()},
        adapters=sh.adapter_hashes(training),
        **study(),
    )


def recover(folder, root, data, manifest, ck):
    """Recheck optimizer objectives with trial costs reconstructed from the archive."""
    training = fit.read(folder / "training.json")
    doc = fit.read(folder / "choices.json")
    _, _, prompts = p.sealed(doc["models"], doc["tokens"])
    db = api.evidence(data, sha256=manifest)
    blocked = api.prior.source.w.exclusions(db)
    if blocked != b.t.excluded():
        raise ValueError("Different balance exclusions")
    labels = root / "trials.i64"
    train = list(api.rounds(db, "train", blocked))
    with labels.open("xb") as out:
        for row in train:
            out.write(row.outcomes[0][api.K :].astype("<i8", copy=False).tobytes())
    prepared = driver.inputs(labels, training["training"], training["markers"], ck)
    if [x.probe.pack() for x in train] != [z.pack() for z in prepared.probes]:
        raise ValueError("Unmatched training prompts")
    models, predictions = earlier.unpack(folder, root, training, first(doc), prepared.plan)
    if p.audit.report(models, prepared) != training:
        raise ValueError("Different training history")
    locked, probs, observed = p.locked(digest(p.PICKS), labels)
    if locked != doc:
        raise ValueError("Different choices")
    test = list(api.rounds(db, "test", blocked))
    if [x.probe.pack() for x in test] != [z.pack() for z in observed]:
        raise ValueError("Unmatched test prompts")
    picks, _, raw = api.decisions(db, observed, blocked, api.prior.library(train, blocked))
    if picks != doc["picks"]:
        raise ValueError("Changed test choices")
    for k, path in zip(m.VIEWS, predictions, strict=True):
        info = fit.read(path / "run.json")
        if (
            inputs.context(ck, observed, doc["observations"], k)[2] != prompts[k]
            or digest(path / "scores.safetensors") != info["scores"]
            or info != doc["runs"][k][0]
            or m.signature(raw[k], k) != picks["scores"][k]
        ):
            raise ValueError("Changed presentation")
    measured = [api.score.measure(x.index, x.probe, x.outcomes, picks) for x in test]
    if (
        api.score.grade(measured, observed, blocked, picks, probs)
        != fit.read(archive.grade.OUT)["results"]
    ):
        raise ValueError("Changed outcomes")
    return dict(
        dataset=manifest,
        training=len(train),
        checks=training["checks"],
        seeds=list(p.r.SEEDS),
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
    codec, _ = q.enc.common.encoder(ck)
    group = q.tokenize([prompt], codec, config["tokens"], exhaustive=True)
    text = config["template"].format(prompt=prompt)
    if config["tokens"] != q.old.vocabulary(codec):
        raise ValueError("Changed native vocabulary")
    for j, marker in enumerate(config["markers"]):
        text += marker
        ids = tok.encode(text, add_special_tokens=False)
        pos = int(group.lengths[0, j])
        slot = slice(27) if j < 16 else slice(27, None)
        if group.ids[0, : pos + 1].tolist() != ids or any(
            tok.encode(text + word, add_special_tokens=False) != ids + [code]
            for word, code in zip(m.g.WORDS[slot], config["tokens"][slot], strict=True)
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
def replay(folder, ck, controls, *, sha256=None, guard=False):
    """Score both crossed prompts with 24 portable adapters and compare all 50 tensors."""
    stamp = verify(folder, sha256)
    old.verify(controls, CONTROLS)
    doc = fit.read(folder / "choices.json")
    probes = inputs.observations(doc["observations"])

    def loader(root):
        def load(seed, role):
            return fit.fit.reader(weights(root, seed, role))

        return load

    loaders = {"plain": loader(controls), "informed": loader(folder)}
    recorded = {}
    logits = 0
    decisions = 0
    example = fit.read(folder / "example.json")
    with p.r.blocks.Guard(mib=fit.CAP_MIB, reserve=fit.RESERVE, local=guard) as check:
        net = p.r.blocks.Weights(backbone.checkpoint("gpt-oss", ck))
        for view in m.VIEWS:
            codec, batch, plan = inputs.context(ck, probes, doc["observations"], view)
            hidden, now = q.extract(net, batch, plan, check)
            if any(
                x["prefix"]["plan"] != plan or x["prefix"]["sha256"] != now["sha256"]
                for x in doc["runs"][view]
            ):
                raise ValueError("Different test activations")
            states = fit.States(hidden.cuda(), batch.lengths.cuda())
            outputs = p.play(net, codec, states, check, loaders, view)
            checks = m.signature({k: v.numpy() for k, v in outputs.items()}, view)
            if checks != doc["picks"]["scores"][view]:
                raise ValueError("Different reconstructed scores")
            recorded[view] = dict(
                input_ids=plan["tokens"]["inputs"], prefix=now["sha256"], scores=checks
            )
            logits += sum(x.numel() for x in outputs.values())
            decisions += len(outputs) * m.N
            if view == "informed":
                one = fit.States(*states.take(slice(0, plan["final_batch"])))
                item = player.single(
                    net,
                    codec,
                    one,
                    0,
                    m.api.REQUESTS[0],
                    probes[0],
                    "league",
                    p.r.SEEDS[0],
                    loaders[view],
                    check,
                    view,
                )
                if dict(index=0, trained="informed", **item) != example:
                    raise ValueError("Different standalone decision")
                del one
            del states, outputs, hidden
            torch.cuda.empty_cache()
    return dict(
        model=stamp["sha256"],
        controls=CONTROLS,
        choices=digest(p.PICKS),
        prompts=recorded,
        example=b.a.stamp(example),
        questions=m.N,
        predictions=decisions,
        logits=logits,
    )
