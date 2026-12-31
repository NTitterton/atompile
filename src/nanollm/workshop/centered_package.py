"""Archive and replay the centered repairers, with their original padded batch boundaries."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from atompile import centered_release as layout
from atompile import integrity
from atompile.fetch import atomic_json, digest
from nanollm.posttrain import backbone

from . import centered_designer as player
from . import path_archive as archive
from . import start_package as prior

p, r, fit, enc = player.p, player.r, player.fit, player.enc
api, g, c, ui = archive.m, archive.m.g, archive.m.order, player.api
io = api.x
role_io, sh = prior.role_io, prior.sh
weights, copy_one = prior.weights, prior.copy_one
NAME = layout.NAME
STAGE = Path("artifacts/experiments") / NAME
CARD = Path("cards/centered-players.md")
EXPORT = Path("reports/centered-players-export.json")
AUDIT = Path("reports/centered-players-audit.json")


def sources():
    return layout.files(Path("reports"))


def architecture(training, manifest):
    info = prior.architecture(training, manifest)
    info.update(
        protocol=io.PIN,
        inference=digest(Path(player.__file__)),
        controls=digest(Path(ui.__file__)),
        estimator=digest(Path(io.model.__file__)),
        coefficient_scale=io.model.SCALE,
        coefficients="prior.json / weights / neighbors",
        rule="Subtract frozen from trained in float32. Convert to float64. Subtract the mean over the 48 legal changes and take tanh. Add twice the signed estimate. Normalize across all 48 before excluding attempted or unavailable changes. Use the first eligible maximum.",
        unmodified="Choose the largest legal frozen digit logit alone for the base control.",
        tester="At marker 16 subtract frozen scores from logits 0 through 7 in float32. Take the largest residual.",
    )
    return info


def bank(db, d):
    rows = {}
    seen = api.screen(db)
    for turn, name in api.ROUND.items():
        words = d[f"moves{turn}"]["words"]
        rows[name] = [ui.question(w, seen[w].pack()[0]) for w in words]
    return rows


def read_notes(folder):
    return {
        key: fit.read(folder / path) for key, path in zip(layout.CASES, layout.BALLOTS, strict=True)
    }


def payload(folder, training, notes, questions):
    runs = {k: dict(run=v["runs"][0]) for k, v in notes.items()}
    role_io.check_scores(folder, training, runs, layout.CASES)
    weights = fit.read(folder / "prior.json")["weights"]["neighbors"]
    estimates = io.model.Prior(io.model.LOCAL, tuple(weights))
    data = {}
    for key, note in notes.items():
        messages = [ui.observed(request)["prompt"] for request in questions[key]]
        if g.stamp(messages) != note["prompts"]:
            raise ValueError("Different proposed inputs")
        p.context_ok(note["runs"][0]["prefix"]["plan"], note, messages, training)
        raw = fit.fit.reader(folder / "logits" / (key + ".safetensors"))
        data[key] = {k: v.tolist() for k, v in raw.items()}
        if (
            g.stamp(data[key]) != note["payload"]
            or c.decode(note["words"], estimates, data[key])[1] != note["stats"]
        ):
            raise ValueError("Different model outputs")
    return data


def example(questions, notes, raw, coefficients):
    """Second try, after the original drawing was kept and one previously chosen action removed."""
    position = 6
    original = notes["first"]["choices"]["league"][position]
    action = notes["second"]["choices"]["league"][position]
    index = notes["first"]["words"].index(original["parent"])
    item = questions["first"][index]
    logits = ui.select({k: v[index] for k, v in raw["first"].items()}, "ensemble", None)
    out = ui.describe(item, "ensemble", None, logits, coefficients, eligible=action["eligible"])
    if (
        action["parent"] != original["parent"]
        or original["action"] != 31
        or action["action"] != 32
        or out["decision"]["choice"] != action["action"]
        or out["decision"]["word"] != action["target"]
    ):
        raise ValueError("Different repeat attempt")
    return dict(index=position, turn=2, path="league", source=1, offset=index, **out)


def verify(folder, sha256=None):
    stamp = (
        integrity.verify(folder, sha256=sha256)
        if sha256 is not None
        else integrity.verify(folder, index=Path("reports/experiments.json"))
    )
    if stamp.get("experiment") != integrity.CENTERED_PLAYERS:
        raise ValueError("Expected the Centered Players archive")
    pins = {k: digest(folder / k) for k in sources()}
    layout.match(folder, pins)

    def read(name):
        return fit.read(folder / (name + ".json"))

    notes = read_notes(folder)
    training, questions, arch = read("training"), read("questions"), read("architecture")
    if pins["settings.json"] != io.PIN or arch != architecture(training, arch["dataset"]):
        raise ValueError("Different model settings or code")
    raw = payload(folder, training, notes, questions)
    if read("example") != example(questions, notes, raw, read("prior")["weights"]["neighbors"]):
        raise ValueError("Different repeated decision")
    return stamp


def extras(models, predictions):
    for key, path in role_io.extras(layout.CASES):
        source = (
            models.joinpath(*path.parts[1:])
            if path.parts[0] == "models"
            else predictions[layout.CASES.index(key)] / "scores.safetensors"
        )
        yield source, Path("logits") / (key + ".safetensors")


def store(models, predictions, dest):
    if (
        models.is_symlink()
        or len(predictions) != len(layout.CASES)
        or any(v.is_symlink() for v in predictions)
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
    """Bind all three submissions through the digest of the completed path report."""
    training = p.sealed()[1]
    receipt = fit.read(archive.RECEIPT)
    if (
        receipt["sha256"] != manifest
        or receipt["sources"]["three-repairs.json"] != seal
        or fit.read(models / "fit.json") != training["run"]
    ):
        raise ValueError("Different score, dataset or training source")
    db = api.evidence(data, sha256=manifest)
    d, h = api.joined.documents(db, api.PLANS)
    api.validate(d, h)
    if h["result"] != seal or d["fit"] != training:
        raise ValueError("Wrong recorded paths")
    api.register(db, d, h, api.excluded(db, d["plan"]))
    notes = {key: d[f"moves{j}"] for j, key in api.ROUND.items()}
    for path, note in zip(predictions, notes.values(), strict=True):
        if path.is_symlink() or fit.read(path / "run.json") != note["runs"][0]:
            raise ValueError("Different round or batch record")
    inputs = bank(db, d)
    store(models, predictions, dest)
    atomic_json(dest / "architecture.json", architecture(training, manifest))
    atomic_json(dest / "questions.json", inputs)
    raw = payload(dest, training, notes, inputs)
    atomic_json(dest / "example.json", example(inputs, notes, raw, api.previous.local_rule(db)))
    record = role_io.finish(dest, integrity.CENTERED_PLAYERS)
    return dict(
        model=verify(dest, digest(record)),
        dataset=manifest,
        sources={k: digest(v) for k, v in sources().items()},
        adapters=sh.adapter_hashes(training),
        **layout.implementation(),
    )


def recover(folder, root, data, manifest, ck):
    db = api.evidence(data, sha256=manifest)
    d, h = api.joined.documents(db, api.PLANS)
    api.validate(d, h)
    if any(digest(folder / k) != digest(v) for k, v in sources().items()):
        raise ValueError("Changed study files")
    grades = api.replay(db)
    training = d["fit"]
    model = root / "models"
    bins = [root / "readouts" / key for key in layout.CASES]
    for path, item in extras(model, bins):
        copy_one(folder / item, path)
    for seed, role, _ in sh.options():
        copy_one(weights(folder, seed, role), model / str(seed) / (role + ".safetensors"))
    for seed in c.SEEDS:
        atomic_json(model / str(seed) / "receipt.json", training["run"]["seeds"][str(seed)])
    args = r.inputs(training["tokens"], ck)
    atomic_json(model / "plan.json", args[2])
    atomic_json(model / "fit.json", training["run"])
    if p.audit.report(model, args) != training:
        raise ValueError("Could not replay the training objective")
    notes = read_notes(folder)
    inputs = bank(db, d)
    raw = payload(folder, training, notes, inputs)
    for key, turn in zip(layout.CASES, io.ROUNDS, strict=True):
        note = notes[key]
        messages = [q["prompt"] for q in inputs[key]]
        _, _, ctx = p.inputs(ck, note, messages, training, exhaustive=True)
        data = api.recover(iter(api.joined.rows(db, "predictions", key)), turn, note["words"])
        if (
            note["runs"][0]["prefix"]["plan"] != ctx
            or data != raw[key]
            or note != d[f"moves{turn}"]
        ):
            raise ValueError("Changed inputs or observed scores")
    if fit.read(folder / "questions.json") != inputs or fit.read(
        folder / "example.json"
    ) != ui.recorded(db, 6, turn=2):
        raise ValueError("Different recorded example")
    return dict(
        dataset=manifest,
        training=training["rows"],
        seeds=list(c.SEEDS),
        checks=training["checks"],
        choices=d["result"]["choices"],
        predictions=len(c.SCORES) * api.INPUTS,
        logits=sum(note["stats"]["logits"] for note in notes.values()),
        scores=h["result"],
        primary=grades["primary"],
    )


markers = prior.markers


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
def fresh(net, codec, states, check, load):
    torch.manual_seed(c.SEEDS[0])
    model = r.Player(net, codec)
    raw = {}
    for name in c.SCORES:
        if name.startswith("old-"):
            continue
        check(force=True)
        if name != "base":
            _, role, seed = name.split("-")
            model.use(load(int(seed), role))
        z, _ = fit.score(net, model, states, check)
        if name != "base":
            z = z[:, 64:] if name.startswith("new-tester-") else z[:, :64]
        raw[name] = z.contiguous().cpu().tolist()
        print(name, len(raw[name]), flush=True)
    return raw


@torch.no_grad()
def replay(folder, ck, *, sha256=None, guard=False):
    """Check the twelve centered players and base on every new input, once per saved turn."""
    stamp = verify(folder, sha256)
    notes = read_notes(folder)
    training = fit.read(folder / "training.json")
    inputs = fit.read(folder / "questions.json")
    prior_weights = fit.read(folder / "prior.json")["weights"]["neighbors"]
    saved = payload(folder, training, notes, inputs)
    original = fit.read(folder / "example.json")

    def load(seed, role):
        return fit.fit.reader(weights(folder, seed, role))

    cases = {}
    predictions = logits = 0
    with p.blocks.Guard(mib=fit.CAP_MIB, reserve=fit.RESERVE, local=guard) as check:
        net = p.blocks.Weights(backbone.checkpoint("gpt-oss", ck))
        for case, note in notes.items():
            messages = [q["prompt"] for q in inputs[case]]
            n = len(messages)
            codec, batch, plan = p.inputs(ck, note, messages, training, exhaustive=True)
            run = note["runs"][0]
            if run["prefix"]["plan"] != plan:
                raise ValueError("Changed token groups")
            states, now = enc.old.common.features(net, batch, plan, check)
            if now["sha256"] != run["prefix"]["sha256"]:
                raise ValueError("Changed hidden states")
            output = fresh(net, codec, states, check, load)
            actual = {k: v[:n] for k, v in output.items()}
            ref = {k: v for k, v in saved[case].items() if not k.startswith("old-")}
            if any(len(v) != note["padded"] for v in output.values()) or g.stamp(actual) != g.stamp(
                ref
            ):
                raise ValueError("Different live prediction")
            predictions += sum(map(len, actual.values()))
            logits += sum(len(row) for group in actual.values() for row in group)
            cases[case] = dict(prefix=now["sha256"], inputs=plan["tokens"]["inputs"], questions=n)
            if case == "first":
                stride = plan["final_batch"]
                block, j = divmod(original["offset"], stride)
                focused = fit.States(*states.take(slice(block * stride, (block + 1) * stride)))
                answer = player.single(
                    net,
                    codec,
                    focused,
                    j,
                    inputs[case][original["offset"]],
                    "ensemble",
                    None,
                    load,
                    check,
                    prior_weights,
                    eligible=original["eligible"],
                )
                if any(v != original[k] for k, v in answer.items()):
                    raise ValueError("Different proposal on the second attempt")
                del focused
            del states, batch
    if predictions != layout.READOUTS * layout.PLAYERS or logits != layout.READOUTS * layout.WIDTH:
        raise ValueError("Incomplete centered replay")
    return dict(
        model=stamp["sha256"],
        choices=fit.read(folder / "results.json")["choices"],
        cases=cases,
        predictions=predictions,
        logits=logits,
        example=g.stamp(original),
        package=digest(Path(__file__)),
    )
