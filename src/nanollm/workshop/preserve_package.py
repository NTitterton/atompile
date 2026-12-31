"""Archive and recover Preserve, including the fixed-challenge continuation."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch

from atompile import integrity
from atompile import preserve_release as layout
from atompile.fetch import atomic_json, digest
from nanollm.posttrain import backbone

from . import one_challenge as fixed
from . import preserve_archive as archive
from . import preserve_designer as player
from . import start_package as prior

p, r, fit, enc = player.p, player.r, player.fit, player.enc
api, g, c, ui = archive.m, archive.m.g, archive.m.network, player.api
io = api.p
role_io, sh = prior.role_io, prior.sh
copy_one = prior.copy_one
NAME = layout.NAME
STAGE = Path("artifacts/experiments") / NAME
CARD = Path("cards/preserve-players.md")
EXPORT = Path("reports/preserve-players-export.json")
AUDIT = Path("reports/preserve-players-audit.json")


def sources():
    return layout.files(Path("reports"))


def weights(folder, seed, role):
    if role == "fixed":
        if type(seed) is not int or seed not in c.SEEDS:
            raise ValueError("Unknown fixed seed")
        return folder / "fixed" / str(seed) / "adapter_model.safetensors"
    return prior.weights(folder, seed, role)


def architecture(training, manifest):
    info = prior.architecture(training, manifest)
    info.update(
        protocol=io.PIN,
        inference=digest(Path(player.__file__)),
        controls=digest(Path(ui.__file__)),
        estimator=digest(Path(io.model.__file__)),
        coefficient_scale=io.model.SCALE,
        coefficients="prior.json / weights / neighbors",
        stats="transitions.json",
        fixed_paths=layout.fixed_paths(),
        objective="An edit wins only when at least one start becomes a pass and no pass becomes a failure.",
        rule="Compute the log estimated chance of no losses and at least one gain. Add 0.15 times the neighbor estimate. Round the combined prior to the coefficient scale. Subtract base logits in float32, convert to float64, center over the 48 legal changes, take tanh and add twice the prior. Use the first maximum.",
        unmodified="Use only the legal frozen scores for the base model.",
        tester="At the final marker subtract frozen scores from logits 0 through 7 in float32. Choose the largest residual. Fixed designers always train against condition 5.",
    )
    return info


def bank(db):
    return [ui.question(row["draft"], row["passed"]) for row in api.observations(db)]


def read_notes(folder):
    return {
        case: fit.read(folder / key) for case, key in zip(layout.CASES, layout.BALLOTS, strict=True)
    }


def path(folder, case, j):
    layout.key(case, j)
    return folder / "logits" / f"{case}-{j}.safetensors"


def scores(folder, case, j):
    data = fit.fit.reader(path(folder, case, j))
    if case == "fixed":
        raw = {k: v.tolist() for k, v in data.items()}
        archive.repeat.fixed_scores(raw)
        return raw
    return c.pack({k: v.numpy() for k, v in data.items()})


def payload(folder, training, continuation, notes):
    role_io.check_scores(folder, training, {}, ())
    handlers = {}
    for seed in c.SEEDS:
        item = continuation["run"]["seeds"][str(seed)]
        sh.peft_io.read(weights(folder, seed, "fixed").parent, item["weights"])
        if digest(folder / "logits" / f"{seed}-fixed.safetensors") != item["trace"]:
            raise ValueError("Changed fixed training trace")
    for case, note in notes.items():
        for j in range(c.CHUNKS):
            key = layout.key(case, j)
            run = note["runs"][0][key]
            raw = scores(folder, case, j)
            if g.stamp(raw) != run["raw"]:
                raise ValueError("Changed activation scores")
            if case == "observed":
                handlers[j] = c.unpack(raw)["base"]
            if case == "fixed" and raw["base"] != handlers[j].tolist():
                raise ValueError("Changed original base")
    return handlers


def example(folder, questions, notes, coefficients, transitions):
    raw = c.unpack(scores(folder, "observed", 0))
    values = ui.select({k: v[0].tolist() for k, v in raw.items()}, "ensemble", None, "observed")
    proposal = ui.describe(questions[0], "ensemble", None, values, coefficients, transitions)
    if proposal["decision"]["choice"] != notes["observed"]["actions"]["observed"]["league"][0]:
        raise ValueError("Different example proposal")
    return dict(index=0, **proposal)


def verify(folder, sha256=None):
    stamp = (
        integrity.verify(folder, sha256=sha256)
        if sha256 is not None
        else integrity.verify(folder, index=Path("reports/experiments.json"))
    )
    if stamp.get("experiment") != integrity.PRESERVE_PLAYERS:
        raise ValueError("Need the Preserve Players weights")
    pins = {k: digest(folder / k) for k in sources()}
    layout.match(folder, pins)

    def read(k):
        return fit.read(folder / (k + ".json"))

    training, arch, notes = read("training"), read("architecture"), read_notes(folder)
    if arch != architecture(training, arch["dataset"]):
        raise ValueError("Changed model details")
    payload(folder, training, read("fixed-training"), notes)
    transitions = io.Statistics.unpack(read("transitions"))
    result = example(
        folder, read("questions"), notes, read("prior")["weights"]["neighbors"], transitions
    )
    if result != read("example"):
        raise ValueError("Changed preserve example")
    return stamp


def extras(models, fixed_models):
    for key, item in role_io.extras(()):
        yield models.joinpath(*item.parts[1:]), Path("logits") / (key + ".safetensors")
    for seed in c.SEEDS:
        yield (
            fixed_models / str(seed) / "trace.safetensors",
            Path("logits") / f"{seed}-fixed.safetensors",
        )


def options():
    yield from sh.options()
    for seed in c.SEEDS:
        yield seed, "fixed", layout.fixed_paths()[f"{seed}-fixed"]


def store(models, fixed_models, predictions, dest, notes):
    if (
        len(predictions) != 3
        or any(dir.is_symlink() for dir in (models, fixed_models, *predictions))
        or any((root / str(s)).is_symlink() for root in (models, fixed_models) for s in c.SEEDS)
    ):
        raise ValueError("Check the training and submission directories")
    dest.mkdir()
    for name, file in sources().items():
        copy_one(file, dest / name)
    for file, item in extras(models, fixed_models):
        copy_one(file, dest / item)
    for seed, role, _ in options():
        source = fixed_models if role == "fixed" else models
        out = weights(dest, seed, role)
        copy_one(source / str(seed) / (role + ".safetensors"), out)
        atomic_json(out.parent / "adapter_config.json", sh.peft_io.config())
    for case, root in zip(layout.CASES, (predictions[0], *predictions), strict=True):
        for j in range(c.CHUNKS):
            group = layout.key(case, j)
            row = root / group
            if (
                row.is_symlink()
                or (row / "run.json").is_symlink()
                or fit.read(row / "run.json") != notes[case]["runs"][0][group]
            ):
                raise ValueError("Different submission")
            copy_one(row / "scores.safetensors", path(dest, case, j))


def build(models, fixed_models, predictions, dest, seal, manifest, data):
    receipt = fit.read(archive.RECEIPT)
    if receipt["sha256"] != manifest or receipt["sources"]["protected-starts.json"] != seal:
        raise ValueError("Different dataset or result")
    db = api.evidence(data, sha256=manifest)
    d, h = api.joined.documents(db, api.PLANS)
    api.validate(d, h)
    training, continuation = d["fit"], d["fixed_fit"]
    if (
        h["result"] != seal
        or training != p.sealed(h["fit"])[1]
        or fit.read(models / "fit.json") != training["run"]
        or fixed.files(fixed_models, continuation["recipe"]) != continuation["run"]
    ):
        raise ValueError("Different training outputs")
    notes = dict(
        observed=d["choices"], shifted=d["choices"], explicit=d["explicit"], fixed=d["fixed"]
    )
    store(models, fixed_models, predictions, dest, notes)
    atomic_json(dest / "architecture.json", architecture(training, manifest))
    atomic_json(dest / "questions.json", bank(db))
    atomic_json(dest / "transitions.json", api.transition_table(db).pack())
    atomic_json(dest / "example.json", ui.recorded(db))
    record = role_io.finish(dest, integrity.PRESERVE_PLAYERS)
    hashes = sh.adapter_hashes(training)
    for seed in c.SEEDS:
        hashes[f"{seed}-fixed"] = continuation["run"]["seeds"][str(seed)]["weights"]
    if len(set(hashes.values())) != 15:
        raise ValueError("Duplicate parameters")
    return dict(
        model=verify(dest, digest(record)),
        dataset=manifest,
        sources={k: digest(v) for k, v in sources().items()},
        adapters=hashes,
        **layout.implementation(),
    )


def restore(folder, root, training, continuation, ck):
    """Reconstruct both training directories and audit every step against the originals."""
    primary, constant = root / "models", root / "constant"
    for dest, item in extras(primary, constant):
        copy_one(folder / item, dest)
    for seed, role, _ in options():
        dest = constant if role == "fixed" else primary
        copy_one(weights(folder, seed, role), dest / str(seed) / (role + ".safetensors"))
    for seed in c.SEEDS:
        atomic_json(primary / str(seed) / "receipt.json", training["run"]["seeds"][str(seed)])
    study = fixed.inputs(ck)
    for dest, record, plan in (
        (primary, training, study[0][2]),
        (constant, continuation, study[3]),
    ):
        atomic_json(dest / "plan.json", plan)
        atomic_json(dest / "fit.json", record["run"])
    if p.audit.report(primary, study[0]) != training:
        raise ValueError("Changed supervision or protected game")
    args = SimpleNamespace(reference=primary, output=constant)
    if fixed.report(args, study) != continuation:
        raise ValueError("Changed fixed continuation")


def encoded(codec, tokenizer, run, messages, training):
    plan = run["prefix"]["plan"]
    batch, context = p.inputs(codec, tokenizer, plan["part"], messages, training, exhaustive=True)
    if context != plan:
        raise ValueError("Different prefix model inputs")
    return batch, context


def recover(folder, root, data, manifest, ck):
    db = api.evidence(data, sha256=manifest)
    d, h = api.joined.documents(db, api.PLANS)
    api.validate(d, h)
    if any(digest(folder / k) != digest(v) for k, v in sources().items()):
        raise ValueError("Changed study files")
    outcome = api.replay(db)
    questions = bank(db)
    if (
        fit.read(folder / "questions.json") != questions
        or fit.read(folder / "example.json") != ui.recorded(db)
        or fit.read(folder / "transitions.json") != api.transition_table(db).pack()
    ):
        raise ValueError("Changed question bank, example or deployment statistics")
    restore(folder, root, d["fit"], d["fixed_fit"], ck)
    codec, tokenizer = enc.old.common.encoder(ck)
    notes = read_notes(folder)
    for case in layout.CASES:
        label = "observed" if case == "fixed" else case
        prompts = [q["prompt"] for q in player.api_bank(questions, label)]
        parts = archive.repeat.blocks(db, d, case, prompts)
        for j, raw in zip(range(c.CHUNKS), parts, strict=True):
            reference = notes[case]["runs"][0][layout.key(case, j)]
            encoded(codec, tokenizer, reference, prompts[c.window(j)], d["fit"])
            if case == "fixed":
                raw = {k: v.tolist() for k, v in raw.items()}
            if g.stamp(raw) != g.stamp(scores(folder, case, j)):
                raise ValueError("Different scores in data and player exports")
    return dict(
        dataset=manifest,
        training=d["fit"]["rows"],
        seeds=list(c.SEEDS),
        checks=d["fit"]["checks"],
        fixed=d["fixed_fit"]["checks"],
        choices=[h[k] for k in ("choices", "fixed", "explicit")],
        predictions=sum(db.counts["predictions"].values()),
        logits=outcome["logits"],
        scores=h["result"],
        wins=outcome["wins"],
    )


def extra_operators(folder, ck, skeleton):
    from transformers import AutoConfig

    base = backbone.checkpoint("gpt-oss", ck, weights=False)
    cfg = AutoConfig.from_pretrained(base, local_files_only=True, trust_remote_code=False)
    record = fit.read(folder / "fixed-training.json")["run"]["seeds"]
    ops = {}
    for seed in c.SEEDS:
        target = weights(folder, seed, "fixed").parent
        raw = sh.peft_io.read(target, record[str(seed)]["weights"])
        structure = sh.peft_io.load_peft(skeleton(cfg), target, raw)
        del structure
        ops[f"{seed}-fixed"] = sh.peft_io.operators(target, raw)
    return ops


def check(folder, sha256, data, ck, skeleton):
    stamp = verify(folder, sha256)
    meta = fit.read(folder / "architecture.json")
    ops = role_io.operators(folder, ck, skeleton)
    additional = extra_operators(folder, ck, skeleton)
    marks = prior.markers(folder, ck)
    with TemporaryDirectory() as tmp:
        recovery = recover(folder, Path(tmp), data, meta["dataset"], ck)
    return dict(
        model=stamp,
        recovery=recovery,
        package=digest(Path(__file__)),
        markers=marks,
        fixed_operators=additional,
        **ops,
    )


@torch.no_grad()
def fresh(net, codec, states, check, load, case):
    """Only the new adapters need a fresh prediction. The centered control is separate."""
    torch.manual_seed(c.SEEDS[0])
    model = r.Player(net, codec)
    names = api.FIXED if case == "fixed" else [k for k in api.SCORES if not k.startswith("old-")]
    result = {}
    for k in names:
        check(force=True)
        if k != "base":
            role, seed = ("fixed", k) if case == "fixed" else k.split("-")[1:]
            model.use(load(int(seed), role))
        z, _ = fit.score(net, model, states, check)
        if k != "base":
            z = z[:, 64:] if role == "tester" else z[:, :64]
        result[k] = z.contiguous().cpu().tolist()
    return result


def check_values(folder, case, j, actual):
    archived = scores(folder, case, j)
    if case != "fixed":
        archived = {
            k: v.tolist() for k, v in c.unpack(archived).items() if not k.startswith("old-")
        }
    if g.stamp(archived) != g.stamp(actual):
        raise ValueError("New prediction did not reproduce")
    return sum(map(len, actual.values())), sum(len(v) for block in actual.values() for v in block)


@torch.no_grad()
def replay(folder, ck, *, sha256=None, guard=False):
    """Rerun GPT-OSS and the relevant adapters on each of the 6,144 distinct model requests."""
    stamp = verify(folder, sha256)
    notes = read_notes(folder)
    training = fit.read(folder / "training.json")
    inputs = fit.read(folder / "questions.json")
    example = fit.read(folder / "example.json")
    transitions = io.Statistics.unpack(fit.read(folder / "transitions.json"))
    terms = fit.read(folder / "prior.json")["weights"]["neighbors"]
    codec, tokenizer = enc.old.common.encoder(ck)

    def load(seed, role):
        return fit.fit.reader(weights(folder, seed, role))

    cases = {}
    predictions = logits = 0
    with p.blocks.Guard(mib=fit.CAP_MIB, reserve=fit.RESERVE, local=guard) as check:
        net = p.blocks.Weights(backbone.checkpoint("gpt-oss", ck))
        for arm in ui.CASES:
            prompts = [q["prompt"] for q in player.api_bank(inputs, arm)]
            for j in range(c.CHUNKS):
                reference = notes[arm]["runs"][0][layout.key(arm, j)]
                batch, plan = encoded(codec, tokenizer, reference, prompts[c.window(j)], training)
                states, now = enc.old.common.features(net, batch, plan, check)
                if now["sha256"] != reference["prefix"]["sha256"]:
                    raise ValueError("Different frozen outputs")
                assignments = ("observed", "fixed") if arm == "observed" else (arm,)
                for case in assignments:
                    actual = fresh(net, codec, states, check, load, case)
                    n, v = check_values(folder, case, j, actual)
                    predictions += n
                    logits += v
                    key = f"{case}-{j}"
                    cases[key] = dict(
                        prefix=now["sha256"], inputs=plan["tokens"]["inputs"], questions=len(states)
                    )
                    print(key, n, v, flush=True)
                if arm == "observed" and j == 0:
                    focused = fit.States(*states.take(slice(0, plan["final_batch"])))
                    action = player.single(
                        net,
                        codec,
                        focused,
                        0,
                        inputs[0],
                        "ensemble",
                        None,
                        load,
                        check,
                        terms,
                        transitions,
                    )
                    if dict(index=0, **action) != example:
                        raise ValueError("Different example")
                    del focused
                del states, batch
    pins = {k: digest(folder / k) for k in sources()}
    if cases != layout.match(folder, pins) or logits != layout.LIVE or predictions != layout.N * 43:
        raise ValueError("Incomplete replay")
    return dict(
        model=stamp["sha256"],
        choices=layout.assignments(pins),
        cases=cases,
        predictions=predictions,
        logits=logits,
        example=g.stamp(example),
        package=digest(Path(__file__)),
    )
