"""Export and recover all twelve Open Exchange designer and tester adapters."""

from __future__ import annotations

import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from atompile import integrity
from atompile.fetch import atomic_json, digest
from nanollm.posttrain import backbone

from . import exchange_archive as archive
from . import exchange_player as player
from . import role_io
from . import shim_package as sh

p, r, fit, enc = player.p, player.r, player.fit, player.enc
api, db, j, t = archive.api, archive.db, archive.j, archive.t
NAME = "exchange-players"
STAGE = Path("artifacts/experiments") / NAME
CARD = Path("cards/exchange-players.md")
EXPORT = Path("reports/exchange-players-export.json")
AUDIT = Path("reports/exchange-players-audit.json")
weights = sh.weights
MODES = t.VIEWS


def sources():
    return {
        "README.md": CARD,
        "settings.json": j.g.SPEC,
        "hardware.json": sh.shims.study.SEAL,
        "shims.json": sh.shims.CONFIG,
        "inputs.json": j.g.PLAN,
        "measurements.json": j.REPORTS["train"],
        "queries.json": enc.RECEIPT,
        "training.json": j.FIT,
        "choices.json": j.DECISIONS,
        "evaluation.json": j.REPORTS["test"],
        "results.json": archive.RESULT,
    }


def architecture(training, manifest):
    info = sh.architecture(training, manifest)
    cfg = training["run"]["prefix_plan"]
    info.update(
        protocol=api.SPEC,
        revision=cfg["revision"],
        prompt_module=digest(Path(db.prompts.__file__)),
        inference=digest(Path(player.__file__)),
        width=enc.WIDTH,
        queries=enc.COUNT,
        pad_right=199999,
        tokens=[cfg["tokens"]["vocabulary"][w] for w in info["words"]],
        instruction=db.prompts.INSTRUCTION,
        tester_marker=db.prompts.TESTER,
        prefix_batch=enc.MICRO,
        final_batch=1,
        designer="Read A minus B at the question mark for each chain. Sum the two float32 differences as float64 for each legal trade.",
        tester="Use logits for 0 through 7 at the final question mark. Subtract the unchanged model's logits in float32.",
        rule="Render the instruction with the template. Append every chain marker then the tester marker without answers. Take the first maximum in physical pair order, even if the chain list is reversed.",
    )
    return info


def payload(folder, training, choices, cases):
    files = {v: dict(run=dict(scores=choices["runs"]["record"][v]["sha256"])) for v in MODES}
    role_io.check_scores(folder, training, files, MODES)
    logits = {}
    rows = [r for _, r in cases]
    for view in MODES:
        z = fit.fit.reader(folder / "logits" / (view + ".safetensors"))
        logits[view] = db.c.compact({k: v.numpy() for k, v in z.items()}, rows)
    for view in MODES:
        a, b = (choices["runs"][phase][view]["prefix"] for phase in p.STAGES)
        if any(a[k] != b[k] for k in ("sha256", "plan", "torch", "cuda")):
            raise ValueError("Changed repeated prefix")
    db.c.verify(choices, logits, rows)
    return logits


def example(cases, choices, raw):
    return player.recorded(cases, choices, raw, "original", "league", t.SEEDS[0])


def verify(folder, sha256=None):
    stamp = (
        integrity.verify(folder, sha256=sha256)
        if sha256 is not None
        else integrity.verify(folder, index=Path("reports/experiments.json"))
    )
    if stamp.get("experiment") != integrity.EXCHANGE_PLAYERS or any(
        digest(folder / name) != digest(src) for name, src in sources().items()
    ):
        raise ValueError("Different exchange package or study")
    dataset = fit.read(archive.RECEIPT)
    seal = digest(j.DECISIONS)
    choices, raw, cases, _ = p.locked(seal)
    training = fit.read(j.FIT)
    results = fit.read(archive.RESULT)
    if (
        dataset["protocol"] != api.SPEC
        or results["choices"] != seal
        or dataset["choices"] != seal
        or results["observations"] != digest(j.REPORTS["test"])
        or results["inventory"] != digest(j.g.PLAN)
        or fit.read(folder / "architecture.json") != architecture(training, dataset["sha256"])
        or payload(folder, training, choices, cases) != raw
        or fit.read(folder / "example.json") != example(cases, choices, raw)
    ):
        raise ValueError("Different inputs, readouts or first choice")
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
        or any((models / str(k)).is_symlink() for k in t.SEEDS)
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


def build(root, dest, seal, manifest, data):
    choices, raw, _, _ = p.locked(seal)
    training = fit.read(j.FIT)
    receipt = fit.read(archive.RECEIPT)
    models = root / "models"
    predictions = root / "answers-record"
    if (
        root.is_symlink()
        or receipt["sha256"] != manifest
        or receipt["choices"] != seal
        or fit.read(models / "fit.json") != training["run"]
    ):
        raise ValueError("Different training or submission")
    tables = db.evidence(data, sha256=manifest)
    entries = list(db.games(tables, "test"))
    cases, info, scores, _ = db.recover(
        entries, db.rows(tables, "decisions", "test"), db.coefficients(tables)
    )
    runs = {
        phase: p.load_pass(root, phase, p.metadata(choices["fit"], training), [r for _, r in cases])
        for phase in p.STAGES
    }
    if (
        p.compare_runs(runs) != raw
        or scores != raw
        or any(choices[k] != v for k, v in info.items())
        or any(runs[k][0] != choices["runs"][k] for k in p.STAGES)
    ):
        raise ValueError("Changed GPU predictions or archived scores")
    store(models, predictions, dest)
    atomic_json(dest / "architecture.json", architecture(training, manifest))
    atomic_json(dest / "example.json", example(cases, choices, raw))
    record = role_io.finish(dest, integrity.EXCHANGE_PLAYERS)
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
    models = root / "models"
    predictions = root / "answers-record"
    for path, item in extras(models, predictions):
        copy_one(folder / item, path)
    for seed, role, _ in sh.options():
        copy_one(weights(folder, seed, role), models / str(seed) / (role + ".safetensors"))
    run = training["run"]
    keys = ("protocol", "inventory", "training", "tokens", "ids", "prefix_plan", "source")
    for seed in t.SEEDS:
        atomic_json(models / str(seed) / "receipt.json", run["seeds"][str(seed)])
    atomic_json(models / "plan.json", {k: run[k] for k in keys})
    atomic_json(models / "fit.json", run)
    info = p.metadata(choices["fit"], training)
    atomic_json(
        predictions / "run.json", dict(**info, phase="record", orders=choices["runs"]["record"])
    )
    return models


def inputs(tables, training, ck):
    rows = []
    gains = []
    for row, _, y in db.measured(tables, "train"):
        if y is not None:
            rows.append(db.inventory(row))
            gains.append(y)
    groups = {"train": [(None, row) for row in rows]}
    codec, batch, plan = enc.prepare("train", ck, training["inventory"], groups=groups)
    header = dict(
        protocol=api.SPEC,
        inventory=training["inventory"],
        training=training["training"],
        tokens=training["tokens"],
        ids=api.fingerprint([row["id"] for row in rows]),
        prefix_plan=plan,
        source=r.source(),
    )
    if any(training["run"][k] != v for k, v in header.items()):
        raise ValueError("Changed training data or query positions")
    return codec, batch, header, rows, gains


def recover(folder, root, data, manifest, ck):
    tables = db.evidence(data, sha256=manifest)
    choices = fit.read(folder / "choices.json")
    training = fit.read(folder / "training.json")
    models = unpack(folder, root, training, choices)
    if p.audit.report(models, inputs(tables, training, ck)) != training:
        raise ValueError("Could not recover the training loss")
    parents = list(db.games(tables, "test"))
    cases, note, raw, _ = db.recover(
        parents, db.rows(tables, "decisions", "test"), db.coefficients(tables)
    )
    output, logits = p.load_pass(
        root, "record", p.metadata(choices["fit"], training), [row for _, row in cases]
    )
    if (
        output != choices["runs"]["record"]
        or raw != logits
        or any(choices[k] != v for k, v in note.items())
    ):
        raise ValueError("Changed decisions")
    grades = db.grade(tables)
    results = fit.read(folder / "results.json")
    if any(results[k] != v for k, v in grades.items()):
        raise ValueError("Different grades")
    return dict(
        dataset=manifest,
        training=training["rows"],
        seeds=list(t.SEEDS),
        checks=training["checks"],
        choices=digest(j.DECISIONS),
        predictions=note["diagnostics"]["submitted"],
        logits=note["diagnostics"]["scores"],
        scores=digest(archive.RESULT),
    )


def markers(folder, ck):
    from transformers import AutoTokenizer

    base = backbone.checkpoint("gpt-oss", ck, weights=False)
    tok = AutoTokenizer.from_pretrained(base, trust_remote_code=False, local_files_only=True)
    item = fit.read(folder / "example.json")
    cfg = fit.read(folder / "architecture.json")
    codec, _ = enc.common.encoder(ck)
    row = j.g.read(digest(j.g.PLAN))["test"][0][1]
    group = enc.tokenize([row], "original", codec, full=True)
    text = cfg["template"].format(prompt=item["prompt"])
    marks = db.prompts.markers(row, "original")
    if "".join(marks) != item["continuation"]:
        raise ValueError("Different continuation")
    lookup = dict(zip(cfg["words"], cfg["tokens"], strict=True))
    for pos, s in enumerate(marks):
        text += s
        ids = tok.encode(text, add_special_tokens=False)
        final = pos == len(marks) - 1
        end = int(group.lengths[0, -1 if final else pos])
        if group.ids[0, : end + 1].tolist() != ids or any(
            tok.encode(text + symbol, add_special_tokens=False) != ids + [lookup[symbol]]
            for symbol in ("01234567" if final else "AB")
        ):
            raise ValueError("Wrong next token on an exchange")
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
    """Recompute each prompt and every action using only the packaged adapters."""
    stamp = verify(folder, sha256)
    training = fit.read(folder / "training.json")
    choices, raw, cases, _ = p.locked(digest(j.DECISIONS))
    orders = {}
    rows = [r for _, r in cases]

    def load(seed, role):
        return fit.fit.reader(weights(folder, seed, role))

    with p.blocks.Guard(mib=fit.CAP_MIB, reserve=fit.RESERVE, local=guard) as check:
        net = p.blocks.Weights(backbone.checkpoint("gpt-oss", ck))
        for view in MODES:
            codec, batch, plan = enc.checked(view, ck, training["inventory"], training["tokens"])
            expected = choices["runs"]["record"][view]["prefix"]
            output, note = p.forward(net, codec, batch, plan, check, load)
            now = note["prefix"]
            if (
                any(now[k] != expected[k] for k in ("sha256", "plan", "torch", "cuda"))
                or db.c.compact({k: v.numpy() for k, v in output.items()}, rows) != raw[view]
            ):
                raise ValueError("Different prefix or final scores after reloading")
            orders[view] = dict(
                prefix=now["sha256"],
                inputs=plan["tokens"]["inputs"],
                positions=plan["tokens"]["positions"],
            )
        row = rows[0]
        batch = enc.tokenize([row], "original", codec, full=True)
        hidden = enc.cache.prefill(net, batch.ids, check, batch=1)
        enc.validate(hidden, 1)
        result = player.single(
            net,
            codec,
            fit.States(hidden.cuda(), batch.lengths.cuda()),
            row,
            "original",
            "league",
            t.SEEDS[0],
            load,
            check,
        )
        if dict(index=0, **result) != fit.read(folder / "example.json"):
            raise ValueError("Single proposal does not match the first game")
    return dict(
        model=stamp["sha256"],
        choices=digest(j.DECISIONS),
        orders=orders,
        questions=len(MODES) * len(rows),
        predictions=choices["diagnostics"]["submitted"],
        logits=choices["diagnostics"]["scores"],
        example=api.fingerprint(dict(index=0, **result)),
        package=digest(Path(__file__)),
    )
