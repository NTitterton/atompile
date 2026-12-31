"""Check the fitted GPT-OSS corrections and the underlying local geometric scores."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from atompile import integrity
from atompile import neighbor_release as layout
from atompile.fetch import atomic_json, digest
from nanollm.posttrain import backbone

from . import neighbor_archive as archive
from . import neighbor_policy as player
from . import start_package as prior

p, r, fit, enc = player.p, player.r, player.fit, player.enc
api, g, c, ui = archive.m, archive.m.g, archive.m.m, player.api
io = api.panel
role_io, sh = prior.role_io, prior.sh
weights, copy_one = prior.weights, prior.copy_one
NAME = layout.NAME
STAGE = Path("artifacts/experiments") / NAME
CARD = Path("cards/neighbor-players.md")
EXPORT = Path("reports/neighbor-players-export.json")
AUDIT = Path("reports/neighbor-players-audit.json")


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
        rule="Take twice the estimated signed gain. Add tanh of the trained minus frozen digit logit, subtracting in float32 before converting to float64. Take the first maximum.",
        unmodified="Choose the largest legal frozen digit logit alone for the base control.",
        tester="At marker 16 subtract frozen scores from logits 0 through 7 in float32. Take the largest residual.",
    )
    return info


def bank(db):
    return [ui.question(q["draft"], q["passed"]) for q in api.questions(db)]


def validate(bank, panel, initial):
    if len(bank) != api.N or [ui.observed(q)["draft"] for q in bank] != panel["drafts"]:
        raise ValueError("Different parent words or question order")
    messages = {}
    for mode in c.CASES:
        messages[mode] = [
            ui.question(q["draft"], bank[(i + int(mode == "swapped")) % len(bank)]["passed"])[
                "prompt"
            ]
            for i, q in enumerate(bank)
        ]
    if {k: g.stamp(v) for k, v in messages.items()} != initial["prompts"]:
        raise ValueError("Different initial observations")
    return messages


def payload(folder, training, choices):
    runs = {k: dict(run=choices["runs"][k][0]) for k in c.CASES}
    role_io.check_scores(folder, training, runs, c.CASES)
    data = {}
    for mode in c.CASES:
        scores = fit.fit.reader(folder / "logits" / (mode + ".safetensors"))
        data[mode] = {k: v.tolist() for k, v in scores.items()}
    words = fit.read(folder / "inputs.json")["drafts"]
    estimates = fit.read(folder / "prior.json")
    table = fit.read(folder / "previous.json")["table"]
    c.verify(choices, words, estimates, table, data)
    return data


def example(inputs, choices, raw, coefficients):
    seed = c.SEEDS[0]
    items = raw["observed"]
    logits = {
        k: items[k if k == "base" else "corrected-" + k][0] for k in ui.required("league", seed)
    }
    out = ui.describe(inputs[0], "league", seed, logits, coefficients)
    picks = choices["picks"]["cases"]["observed"]
    result = out["decision"]
    if (
        picks["actions"][result["player"]][0] != result["choice"]
        or picks["testers"][result["tester"]["player"]][0] != result["tester"]["choice"]
        or choices["picks"]["controls"]["neighbors"][0] != result["geometric_choice"]
    ):
        raise ValueError("Wrong first proposal")
    return out


def verify(folder, sha256=None):
    stamp = (
        integrity.verify(folder, sha256=sha256)
        if sha256 is not None
        else integrity.verify(folder, index=Path("reports/experiments.json"))
    )
    if stamp.get("experiment") != integrity.NEIGHBOR_PLAYERS:
        raise ValueError("Expected the Neighbor Players archive")

    def read(name):
        return fit.read(folder / (name + ".json"))

    def pin(name):
        return digest(folder / (name + ".json"))

    panel, initial = read("inputs"), read("measurements")
    training, choices, questions = read("training"), read("choices"), read("questions")
    results, arch = read("results"), read("architecture")
    messages = validate(questions, panel, initial)
    if (
        pin("settings") != io.PIN
        or choices["rules"] != io.PIN
        or choices["observed"] != pin("measurements")
        or choices["plan"] != pin("inputs")
        or choices["fit"] != pin("training")
        or choices["development"] != pin("prior")
        or training["tokens"] != pin("tokens")
        or training["training"] != pin("previous")
        or training["development"] != pin("prior")
        or results["picks"] != pin("choices")
        or results["measurements"] != pin("evaluation")
        or choices["prompts"] != messages
        or set(choices["runs"]) != set(c.CASES)
        or arch != architecture(training, arch["dataset"])
    ):
        raise ValueError("Inconsistent training, prompts or measurements")
    for mode, pair in choices["runs"].items():
        if (
            len(pair) != 2
            or pair[0]["prefix"]["sha256"] != pair[1]["prefix"]["sha256"]
            or pair[0]["prefix"]["plan"] != pair[1]["prefix"]["plan"]
        ):
            raise ValueError("Different repeated prediction context")
        p.check_context(pair[0]["prefix"]["plan"], training, messages[mode], mode, initial)
    raw = payload(folder, training, choices)
    if read("example") != example(questions, choices, raw, read("prior")["weights"]["neighbors"]):
        raise ValueError("Different first decision")
    return stamp


def extras(models, predictions):
    for key, path in role_io.extras(c.CASES):
        source = (
            models.joinpath(*path.parts[1:])
            if path.parts[0] == "models"
            else predictions / key / "scores.safetensors"
        )
        yield source, Path("logits") / (key + ".safetensors")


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
    note, words, _ = p.locked(seal)
    training = fit.read(r.FIT)
    receipt = fit.read(archive.RECEIPT)
    if (
        receipt["sha256"] != manifest
        or receipt["sources"]["neighbor-choices.json"] != seal
        or fit.read(models / "fit.json") != training["run"]
        or any(
            (predictions / case).is_symlink()
            or fit.read(predictions / case / "run.json") != note["runs"][case][0]
            for case in c.CASES
        )
    ):
        raise ValueError("Different repeat or training files")
    db = api.evidence(data, sha256=manifest)
    d, h = api.joined.documents(db, api.PLANS)
    api.check(d, h)
    raw, _ = api.recover_scores(db, d)
    if (
        h["choices"] != seal
        or note != d["choices"]
        or words != d["plan"]["drafts"]
        or d["development"]["weights"]["neighbors"] != api.local_rule(db)
        or p.search.encode(raw) != p.search.encode(p.search.raw(p.LOGITS, p.LIMIT))
    ):
        raise ValueError("Different geometric estimates or submitted actions")
    inputs = bank(db)
    validate(inputs, d["plan"], d["initial"])
    store(models, predictions, dest)
    atomic_json(dest / "architecture.json", architecture(training, manifest))
    atomic_json(dest / "questions.json", inputs)
    atomic_json(dest / "example.json", example(inputs, note, raw, api.local_rule(db)))
    record = role_io.finish(dest, integrity.NEIGHBOR_PLAYERS)
    return dict(
        model=verify(dest, digest(record)),
        dataset=manifest,
        sources={k: digest(v) for k, v in sources().items()},
        adapters=sh.adapter_hashes(training),
        **layout.implementation(),
    )


def recover(folder, root, data, manifest, ck):
    """Rebuild optimizer inputs from the original training receipt and the public fits."""
    db = api.evidence(data, sha256=manifest)
    d, h = api.joined.documents(db, api.PLANS)
    api.check(d, h)
    if any(digest(folder / name) != digest(src) for name, src in sources().items()):
        raise ValueError("Changed study files")
    grades = api.replay(db)
    training, choices = d["fit"], d["choices"]
    model = root / "models"
    play = root / "readout"
    for path, item in extras(model, play):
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
    observed = validate(bank(db), d["plan"], d["initial"])
    readout = api.recover_scores(db, d)[0]
    for case in c.CASES:
        run = choices["runs"][case][0]
        atomic_json(play / case / "run.json", run)
        job = dict(**p.metadata(h["plan"], h["initial"], h["fit"], d["plan"]["drafts"]), mode=case)
        _, _, context = p.prepare(
            training, (d["plan"]["drafts"], d["initial"], observed), ck, case, exhaustive=True
        )
        _, raw = p.original.previous(play / case, job, context)
        if raw != readout[case]:
            raise ValueError("Different held-out action scores")
    if fit.read(folder / "questions.json") != bank(db) or fit.read(
        folder / "example.json"
    ) != ui.recorded(db):
        raise ValueError("Different reported model example")
    return dict(
        dataset=manifest,
        training=training["rows"],
        seeds=list(c.SEEDS),
        checks=training["checks"],
        choices=h["choices"],
        predictions=len(c.RAW) * len(c.CASES) * api.N,
        logits=choices["picks"]["logits"],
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
    for name in c.RAW:
        if name.startswith("original-"):
            continue
        check(force=True)
        if name != "base":
            _, role, seed = name.split("-")
            model.use(load(int(seed), role))
        z, _ = fit.score(net, model, states, check)
        if name != "base":
            z = z[:, 64:] if name in c.TESTERS else z[:, :64]
        raw[name] = z.contiguous().cpu().tolist()
        print(name, len(raw[name]), flush=True)
    return raw


@torch.no_grad()
def replay(folder, ck, *, sha256=None, guard=False):
    """Check both observations for all new adapters and the common frozen model."""
    stamp = verify(folder, sha256)
    choices = fit.read(folder / "choices.json")
    training = fit.read(folder / "training.json")
    inputs = fit.read(folder / "questions.json")
    prior_weights = fit.read(folder / "prior.json")["weights"]["neighbors"]
    prompts = validate(
        inputs, fit.read(folder / "inputs.json"), fit.read(folder / "measurements.json")
    )
    saved = payload(folder, training, choices)
    codec, tok = enc.old.common.encoder(ck)

    def load(seed, role):
        return fit.fit.reader(weights(folder, seed, role))

    cases = {}
    predictions = logits = 0
    with p.blocks.Guard(mib=fit.CAP_MIB, reserve=fit.RESERVE, local=guard) as check:
        net = p.blocks.Weights(backbone.checkpoint("gpt-oss", ck))
        for case in c.CASES:
            run = choices["runs"][case][0]
            plan = run["prefix"]["plan"]
            batch = enc.old.tokenize(prompts[case], codec, exhaustive=True)
            if (
                batch.description != plan["tokens"]
                or tok != plan["tokenizer"]
                or codec.revision != plan["revision"]
            ):
                raise ValueError("Changed observed inputs")
            states, now = enc.old.common.features(net, batch, plan, check)
            if now["sha256"] != run["prefix"]["sha256"]:
                raise ValueError("Different 35-block inputs")
            actual = fresh(net, codec, states, check, load)
            baseline = {k: v for k, v in saved[case].items() if not k.startswith("original-")}
            if p.search.encode(actual) != p.search.encode(baseline):
                raise ValueError("Different live prediction")
            predictions += sum(map(len, actual.values()))
            logits += sum(len(row) for array in actual.values() for row in array)
            cases[case] = dict(
                prefix=now["sha256"], inputs=plan["tokens"]["inputs"], questions=len(inputs)
            )
            if case == "observed":
                focused = fit.States(*states.take(slice(0, plan["final_batch"])))
                answer = player.single(
                    net,
                    codec,
                    focused,
                    0,
                    inputs[0],
                    "league",
                    c.SEEDS[0],
                    load,
                    check,
                    prior_weights,
                )
                if answer != fit.read(folder / "example.json"):
                    raise ValueError("Single query differs from the submitted action")
                del focused
            del states, batch
    if predictions != layout.READOUTS * layout.PLAYERS or logits != layout.READOUTS * layout.WIDTH:
        raise ValueError("Incomplete GPU check")
    return dict(
        model=stamp["sha256"],
        choices=digest(folder / "choices.json"),
        cases=cases,
        predictions=predictions,
        logits=logits,
        example=g.stamp(answer),
        package=digest(Path(__file__)),
    )
