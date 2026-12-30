"""Export both views of the single-edit measurements with all 24 LoRA adapters."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from atompile import integrity
from atompile.fetch import atomic_json, digest
from nanollm.posttrain import backbone

from . import combination_archive as archive
from . import combination_player as player
from . import pattern_package as w
from . import role_io

q, g, api = archive.q, archive.g, archive.api
p, b, fit, enc = player.players, player.b, player.fit, player.enc
f, sh = p.f, w.sh
NAME = "combination-players"
STAGE = Path("artifacts/experiments") / NAME
CARD = Path("cards/combination-players.md")
EXPORT = Path("reports/combination-players-export.json")
AUDIT = Path("reports/combination-players-audit.json")
MODES = ("scores", "alternate")
PARENT = "6320dba707f2a0999de44dea04d5fca35ba72d8880fa9b7c2f5ed481d888b0ce"


def directory(folder, order):
    if order not in q.ORDERS:
        raise ValueError("Unknown answer layout")
    return folder if order == "physical" else folder / order


def weights(folder, order, seed, role):
    return sh.weights(directory(folder, order), seed, role)


def sources():
    files = {
        "README.md": CARD,
        "settings.json": b.RULES,
        "hardware.json": sh.shims.study.SEAL,
        "shims.json": sh.shims.CONFIG,
        "game.json": b.a.CFG,
        "measurements.json": b.sweep.f.REPORTS["train"],
        "teacher.json": b.t.REPORT,
        "inputs.json": b.PLAN,
        "feedback.json": b.REPORT,
        "markers.json": f.query.TOKENS,
        "evaluation.json": archive.f.REPORT,
        "observations.json": b.OBS,
        "results.json": archive.grade.REPORT,
    }
    for order in q.ORDERS:
        root = directory(Path("."), order)
        files[str(root / "training.json")] = f.OUTPUT[order]
        files[str(root / "choices.json")] = p.PICKS[order]
    return files


def architecture(training, manifest):
    info = w.architecture(training, manifest)
    order = training["order"]
    if order not in q.ORDERS or training["run"]["prefix_plan"]["order"] != order:
        raise ValueError("Different answer layouts")
    meaning = (
        "The answer column is the physical cut ID."
        if order == "physical"
        else "The column is the zero-based cost rank within this tooth. Map ranks to cut IDs with the request's single-edit observations."
    )
    info.update(
        protocol=b.PIN,
        order=order,
        prompt_module=digest(Path(q.__file__)),
        inference=digest(Path(player.__file__)),
        designer="Read four logits at each of 16 markers. " + meaning,
        rule="Append all 17 query markers without answers to the prompt for this layout. Scatter logits into physical cut order before taking the first maximum. Use the first maximum of the tester differences. Adapter paths are relative to this file.",
        training_columns="physical",
        deployment_columns=order,
    )
    return info


def adapters(histories):
    out = {
        f"{order}/{name}": pin
        for order in q.ORDERS
        for name, pin in sh.adapter_hashes(histories[order]).items()
    }
    if len(set(out.values())) != 24:
        raise ValueError("Expected 24 different adapter files")
    return out


def example(choices, raw, probes):
    return player.recorded(choices, raw, probes, "league", g.SEEDS[0])


def payload(folder, training, choices, probes):
    """The saved training and deployment scores have different column conventions."""
    if choices["order"] != training["order"] or len(choices["runs"]) != 2:
        raise ValueError("Require both runs for the fitted answer layout")
    runs = {mode: {"run": info} for mode, info in zip(MODES, choices["runs"], strict=True)}
    role_io.check_scores(folder, training, runs, MODES)
    records = []
    for key in MODES:
        values = fit.fit.reader(folder / "logits" / (key + ".safetensors"))
        if set(values) != set(api.p.PLAYERS) or any(
            v.dtype != torch.float32 for v in values.values()
        ):
            raise ValueError("Different players or score precision")
        records.append((runs[key]["run"], {k: v.numpy() for k, v in values.items()}))
    raw = p.compare(records)
    order = choices["order"]
    if (
        b.a.stamp(raw) != choices["payload"]
        or p.verify_scores(raw, probes, order, f.query.mapping(probes, order)) != choices["picks"]
    ):
        raise ValueError("Changed logits or physical cut assignment")
    return raw


def study():
    dataset = fit.read(archive.RECEIPT)
    results = fit.read(archive.grade.REPORT)
    if (
        results["protocol"] != b.PIN
        or dataset["protocol"] != b.PIN
        or results["submitted"] != dataset["choices"]
        or dataset["choices"] != {k: digest(v) for k, v in p.PICKS.items()}
        or results["models"] != {k: digest(v) for k, v in f.OUTPUT.items()}
        or results["observations"] != digest(b.OBS)
        or results["tables"] != digest(archive.f.REPORT)
        or dataset["sources"]["results.json"] != digest(archive.grade.REPORT)
    ):
        raise ValueError("Different study, selections or measurements")
    return dataset, results


def verify(folder, sha256=None):
    stamp = (
        integrity.verify(folder, sha256=sha256)
        if sha256 is not None
        else integrity.verify(folder, index=Path("reports/experiments.json"))
    )
    if stamp.get("experiment") != integrity.COMBINATION_PLAYERS or any(
        digest(folder / name) != digest(src) for name, src in sources().items()
    ):
        raise ValueError("Different Tooth Combinations package")
    dataset, results = study()
    probes = b.observations("test", results["observations"])
    histories = {}
    for order in q.ORDERS:
        root = directory(folder, order)
        training, plan = p.sealed(order, results["observations"])
        choices = fit.read(root / "choices.json")
        if any(
            choices[k] != v or any(run[k] != v for run in choices["runs"]) for k, v in plan.items()
        ) or fit.read(root / "architecture.json") != architecture(training, dataset["sha256"]):
            raise ValueError("Different inference settings")
        raw = payload(root, training, choices, probes)
        if fit.read(root / "example.json") != example(choices, raw, probes):
            raise ValueError("Different first submission")
        histories[order] = training
    adapters(histories)
    return stamp


def extras(models, predictions):
    if len(predictions) != 2 or len({v.resolve() for v in (models, *predictions)}) != 3:
        raise ValueError("Require separate model and prediction folders")
    for name, path in role_io.extras(MODES):
        src = (
            models.joinpath(*path.parts[1:])
            if path.parts[0] == "models"
            else predictions[MODES.index(name)] / "scores.safetensors"
        )
        yield src, Path("logits") / (name + ".safetensors")


def store(models, predictions, dest, training, choices):
    if any(k.is_symlink() for k in (models, *predictions, *(models / str(s) for s in g.SEEDS))):
        raise ValueError("Unexpected linked inputs")
    if (
        fit.read(models / "fit.json") != training["run"]
        or [fit.read(x / "run.json") for x in predictions] != choices["runs"]
    ):
        raise ValueError("Different model or prediction runs")
    for src, name in extras(models, predictions):
        w.copy_one(src, dest / name)
    for seed, role, _ in sh.options():
        target = sh.weights(dest, seed, role)
        w.copy_one(models / str(seed) / (role + ".safetensors"), target)
        atomic_json(target.parent / "adapter_config.json", sh.peft_io.config())


def build(roots, dest, seals, manifest, data):
    dataset, results = study()
    if (
        dataset["sha256"] != manifest
        or seals != dataset["choices"]
        or set(roots) != set(q.ORDERS)
        or len({path.resolve() for paths in roots.values() for path in paths}) != 6
    ):
        raise ValueError("Expected two frozen submissions and a verified archive")
    db = api.evidence(data, sha256=manifest)
    probes = list(api.questions(db, "test"))
    recovered = api.decoded(db, probes)
    dest.mkdir()
    for name, src in sources().items():
        w.copy_one(src, dest / name)
    history = {}
    for order in q.ORDERS:
        root = directory(dest, order)
        training, _ = p.sealed(order, results["observations"])
        choices, raw = p.locked(order, seals[order], results["observations"])
        if raw != recovered[order][1] or choices["picks"] != recovered[order][0]["picks"]:
            raise ValueError("Different choices from the released tables")
        models, primary, repeat = roots[order]
        store(models, (primary, repeat), root, training, choices)
        atomic_json(root / "architecture.json", architecture(training, manifest))
        atomic_json(root / "example.json", example(choices, raw, probes))
        history[order] = training
    record = role_io.finish(dest, integrity.COMBINATION_PLAYERS)
    return dict(
        model=verify(dest, digest(record)),
        dataset=manifest,
        adapters=adapters(history),
        sources={k: digest(v) for k, v in sources().items()},
        package=digest(Path(__file__)),
        modules=b.a.modules(w, sh, player, p, f, role_io),
    )


def unpack(folder, root, training, choices, plan):
    models = root / "models"
    predictions = [root / name for name in MODES]
    for path, item in extras(models, predictions):
        w.copy_one(folder / item, path)
    for seed, role, _ in sh.options():
        w.copy_one(sh.weights(folder, seed, role), models / str(seed) / (role + ".safetensors"))
    run = training["run"]
    for seed in g.SEEDS:
        atomic_json(models / str(seed) / "receipt.json", run["seeds"][str(seed)])
    atomic_json(models / "plan.json", plan)
    atomic_json(models / "fit.json", run)
    for path, info in zip(predictions, choices["runs"], strict=True):
        atomic_json(path / "run.json", info)
    return models, predictions


class TrainingView:
    """Adapt only the one-phase training measurements to the original reward reader."""

    def __init__(self, dataset):
        self.dataset = dataset

    def batches(self, config, split, **kw):
        for batch in self.dataset.batches(config, split, **kw):
            if config == "panels":
                if (
                    split != "train"
                    or batch.schema.names != ["site", "phase", "angle", "teeth", "ticks"]
                    or batch.column(1).to_pylist() != [0] * batch.num_rows
                ):
                    raise ValueError("Expected training phase zero")
                batch = batch.select(["site", "angle", "teeth", "ticks"])
            yield batch


def shared(db, ck):
    """Read the same 38 million training measurements once for both layouts."""
    original = b.sweep.verify_file(w.r.FIT, PARENT)
    _, _, plan, actions, tiles = w.inputs(TrainingView(db), original, ck)
    probes = b.observations("train", digest(b.REPORT))
    if [x.pack() for x in api.questions(db, "train")] != [x.pack() for x in probes]:
        raise ValueError("Changed observations in the training archive")
    return plan, actions, tiles


def inputs(shared, training, ck):
    original, actions, tiles = shared
    order = training["order"]
    codec, batch, prefix, columns = f.query.checked(
        order, training["markers"], training["feedback"], ck
    )
    plan = dict(
        original,
        study=b.PIN,
        feedback=training["feedback"],
        markers=training["markers"],
        order=order,
        source=f.source(),
        prefix_plan=prefix,
    )
    if any(training["run"][k] != v for k, v in plan.items()):
        raise ValueError("Different training game or answer layout")
    return (codec, batch, plan, actions, tiles), columns


def recover(folder, root, data, manifest, ck):
    db = api.evidence(data, sha256=manifest)
    original = shared(db, ck)
    probes = list(api.questions(db, "test"))
    recorded = api.decoded(db, probes)
    results = fit.read(folder / "results.json")
    observed = b.sweep.verify_file(b.OBS, results["observations"])
    checks, choices = {}, {}
    for order in q.ORDERS:
        part = directory(folder, order)
        training = fit.read(part / "training.json")
        votes = fit.read(part / "choices.json")
        prepared = inputs(original, training, ck)
        models, predictions = unpack(part, root / order, training, votes, prepared[0][2])
        if f.report(models, prepared) != training:
            raise ValueError("Different training trace")
        note, raw = p.proposals(predictions, ck, order, results["observations"])
        if (
            note != votes
            or raw != recorded[order][1]
            or note["picks"] != recorded[order][0]["picks"]
        ):
            raise ValueError("Different choices in raw or physical order")
        choices[order] = (note, raw)
        checks[order] = dict(
            training=training["rows"],
            checks=training["checks"],
            choices=digest(p.PICKS[order]),
            logits=note["picks"]["logits"],
        )
    submissions, indices, probabilities = api.act.entries(probes, observed["controls"], choices)
    outcomes = list(api.outcomes(api.rows(db, "outcomes", "test"), probes, api.w.exclusions(db)))
    if api.scores.grade(outcomes, submissions, indices, probabilities) != results["metrics"]:
        raise ValueError("Different paired grades")
    return dict(
        dataset=manifest,
        layouts=checks,
        seeds=list(g.SEEDS),
        predictions=sum(api.COUNTS["decisions"].values()),
        logits=sum(v["logits"] for v in checks.values()),
        scores=digest(archive.grade.REPORT),
    )


def check(folder, sha256, data, ck, skeleton):
    stamp = verify(folder, sha256)
    info = fit.read(folder / "architecture.json")
    operators = {}
    for order in q.ORDERS:
        part = directory(folder, order)
        operators[order] = dict(
            **role_io.operators(part, ck, skeleton), markers=w.markers(part, ck)
        )
    with TemporaryDirectory() as tmp:
        recovery = recover(folder, Path(tmp), data, info["dataset"], ck)
    return dict(model=stamp, recovery=recovery, operators=operators, package=digest(Path(__file__)))


def replay_one(net, folder, ck, probes, order, check):
    part = directory(folder, order)
    training = fit.read(part / "training.json")
    choices = fit.read(part / "choices.json")
    codec, batch, plan, columns = p.prepare(training, choices["observations"], ck, exhaustive=True)
    if any(run["prefix"]["plan"] != plan for run in choices["runs"]):
        raise ValueError("Different inference plan")

    def load(seed, role):
        return fit.fit.reader(weights(folder, order, seed, role))

    states, now = enc.common.features(net, batch, plan, check)
    if any(now["sha256"] != run["prefix"]["sha256"] for run in choices["runs"]):
        raise ValueError("Different input to the final block")
    outputs = p.p.play(net, codec, states, check, load)
    raw = {k: v.tolist() for k, v in outputs.items()}
    if (
        raw != payload(part, training, choices, probes)
        or p.verify_scores(raw, probes, order, columns) != choices["picks"]
    ):
        raise ValueError("Different deployment logits or scores")
    focused = fit.States(*states.take(slice(0, plan["final_batch"])))
    out = player.single(
        net, codec, focused, 0, q.TEST[0], probes[0], order, "league", g.SEEDS[0], load, check
    )
    expected = fit.read(part / "example.json")
    if expected != dict(index=0, **out):
        raise ValueError("Different single-question prediction")
    return dict(
        choices=digest(p.PICKS[order]),
        prefix=now["sha256"],
        inputs=plan["tokens"]["inputs"],
        columns=plan["columns"],
        predictions=api.COUNTS["decisions"][order],
        logits=choices["picks"]["logits"],
        example=b.a.stamp(expected),
    )


@torch.no_grad()
def replay(folder, ck, *, sha256=None, guard=False):
    """Run the same checkpoint on both encodings without a saved activation cache."""
    stamp = verify(folder, sha256)
    probes = b.observations("test", digest(b.OBS))
    with p.p.blocks.Guard(mib=fit.CAP_MIB, reserve=fit.RESERVE, local=guard) as check:
        net = p.p.blocks.Weights(backbone.checkpoint("gpt-oss", ck))
        records = {order: replay_one(net, folder, ck, probes, order, check) for order in q.ORDERS}
    return dict(
        model=stamp["sha256"],
        layouts=records,
        questions=api.act.N,
        predictions=sum(v["predictions"] for v in records.values()),
        logits=sum(v["logits"] for v in records.values()),
        package=digest(Path(__file__)),
    )
