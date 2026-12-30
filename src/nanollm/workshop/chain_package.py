"""Export all independent endpoint adapters with paired predictions and optimizer traces."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch

from atompile import chain_lookup as lookup
from atompile import chain_release as schema
from atompile import exchange_tables as db
from atompile import integrity, two_orders
from atompile import single_results as grade
from atompile.fetch import atomic_json, digest
from nanollm.posttrain import backbone, text

from . import chain_player as live
from . import exchange_package as earlier
from . import role_io as io
from . import single_players as p

r, fit, enc = p.r, p.fit, p.enc
q, task, api = p.choices, p.task, p.api
archive = earlier.archive
NAME = schema.NAME
STAGE = lookup.SNAPSHOT
EXPORT = Path("reports/chain-players-export.json")
AUDIT = Path("reports/chain-players-audit.json")
read = schema.read


def architecture(training, manifest):
    cfg = io.sh.shims.settings()
    plan = training["run"]["prefix_plan"]
    words = list(enc.e.prefix.WORDS)
    return dict(
        dataset=manifest,
        protocol=task.RULES,
        base=cfg["backbone"],
        revision=plan["revision"],
        adapter=cfg["adapter"],
        parameters=fit.PARAMETERS,
        paths=schema.layout(),
        template=text.Encoding.render(SimpleNamespace(name="gpt-oss"), "{prompt}"),
        instruction=task.prompt.INSTRUCTION,
        tester_marker=task.prompt.TESTER,
        header=enc.HEADER,
        marker=enc.MARK,
        tail=enc.TAIL,
        words=words,
        tokens=[plan["vocabulary"][k] for k in words],
        default=lookup.DEFAULT,
        prefix_group=enc.GROUP,
        final_group=r.GROUP,
        native_first=p.MICRO,
        native_last=p.LAST,
        designer="Score A minus B after one chain marker. Subtract the unmodified score in float32. Guided adds a signed score from the last three digits in float64.",
        tester="Subtract the base sector logits in float32 after the tester marker. Take a float64 mean in sorted code order including repeated chains.",
        rule="Sum the two endpoint scores for every legal pair. Choose the first maximum in physical order. Each distinct code has its own causal context.",
        prompt_module=digest(Path(task.prompt.__file__)),
        lookup=digest(Path(lookup.__file__)),
        inference=digest(Path(live.__file__)),
    )


def loader(folder):
    paths = schema.layout()

    def load(agent, branch, arm, seed):
        name = f"{branch}-{arm}-{seed}"
        if name not in paths:
            raise ValueError("Unknown single-chain adapter")
        r.previous.reload_weights(agent, folder / paths[name] / "adapter_model.safetensors")

    return load


def example(rows, choices, raw):
    panel = task.catalog(rows)
    values = q.decode(raw["shared"], len(panel.labels))
    codes = lookup.dictionary(list(panel.labels), values, choices["labels"])
    one = lookup.query(rows[0], lookup.DEFAULT, codes, values)
    return lookup.check_action(one, choices, 0, "shared")


def write_outputs(dest, models, scores):
    for name, source in schema.sources().items():
        earlier.copy_one(source, dest / name)
    for name, path in schema.artifacts():
        earlier.copy_one(models / name, dest / path)
    for path in schema.layout().values():
        atomic_json(dest / path / "adapter_config.json", io.peft_io.config())
    for way in q.WAYS:
        name = way + ".safetensors"
        earlier.copy_one(scores / name, dest / "logits" / name)


def restore(root, folder, training):
    for name, path in schema.artifacts():
        earlier.copy_one(folder / path, root / name)
    entry = training["run"]
    for branch in task.BRANCHES:
        for seed in r.SEEDS:
            sub = root / f"{branch}-{seed}"
            atomic_json(sub / "receipt.json", entry["seeds"][branch][str(seed)])
    keys = (
        "version",
        "protocol",
        "inventory",
        "training",
        "tokens",
        "prefix_plan",
        "micro",
        "group",
        "source",
    )
    atomic_json(root / "plan.json", {k: entry[k] for k in keys})
    atomic_json(root / "fit.json", entry)


def verify(folder, sha256=None):
    kw = dict(sha256=sha256) if sha256 is not None else dict(index=Path("reports/experiments.json"))
    status = integrity.verify(folder, **kw)
    sources = schema.sources()
    pins = schema.common.pins(sources)
    if status["experiment"] != schema.MODEL or not schema.common.same(folder, pins):
        raise ValueError("Unexpected study files")
    choices, raw, cases, _ = p.locked(pins["choices.json"])
    receipts = read(archive.RECEIPT)
    training = read(folder / "training.json")
    cfg = read(folder / "architecture.json")
    schema.provenance(cfg, receipts, training, choices, read(folder / "results.json"), pins)
    rows = [x for _, x in cases]
    if (
        cfg != architecture(training, receipts["sha256"])
        or read(folder / "codes.json") != list(task.catalog(rows).labels)
        or read(folder / "example.json") != example(rows, choices, raw)
        or not schema.common.same(folder, schema.assets(training, choices))
        or any(
            read(folder / path / "adapter_config.json") != io.peft_io.config()
            for path in schema.layout().values()
        )
    ):
        raise ValueError("Unexpected adapter, code or example")
    for way in q.WAYS:
        path = folder / "logits" / (way + ".safetensors")
        if path.stat().st_size > 3_000_000:
            raise ValueError("Oversized code table")
        logits = {k: v.numpy() for k, v in fit.fit.reader(path).items()}
        if q.encode(logits, choices["distinct"]) != raw[way]:
            raise ValueError("Changed readout after export")
    return status


def build(root, dest, seal, manifest, data):
    """Use the final seed order fixed before grading. There is no best-run selection."""
    choices, raw, cases, _ = p.locked(seal)
    training = p.sealed(choices["fit"])
    models = root / "single-chains-models"
    first, second = [root / f"single-plays-{i}" for i in (1, 2)]
    if (
        root.is_symlink()
        or models.is_symlink()
        or not models.is_dir()
        or read(archive.RECEIPT)["sha256"] != manifest
        or dest.is_symlink()
        or dest.exists()
    ):
        raise ValueError("Unexpected weights or data snapshot")
    p.adapters(models, training)
    for stage, folder in zip(p.STAGES, (first, second), strict=True):
        report, logits = p.read_pass(folder, stage, p.metadata(choices["fit"], training))
        if report != choices["runs"][stage] or logits != raw:
            raise ValueError("Different repeated predictions")
    rows = [
        db.inventory(v) for v in db.games(db.evidence(data, sha256=manifest), "test") if v["pairs"]
    ]
    if rows != [x for _, x in cases]:
        raise ValueError("Different public questions")
    dest.mkdir()
    write_outputs(dest, models, first)
    atomic_json(dest / "architecture.json", architecture(training, manifest))
    atomic_json(dest / "example.json", example(rows, choices, raw))
    atomic_json(dest / "codes.json", list(task.catalog(rows).labels))
    record = io.finish(dest, schema.MODEL)
    return dict(
        model=verify(dest, digest(record)),
        dataset=manifest,
        sources=schema.common.pins(schema.sources()),
        adapters=schema.hashes(training),
        package=digest(Path(__file__)),
        reader=digest(Path(lookup.__file__)),
        live=digest(Path(live.__file__)),
        code=digest(Path(schema.__file__)),
    )


def inputs(tables, training, ck):
    rows, gains = [], []
    for row, _, values in db.measured(tables, "train"):
        if values is not None:
            rows.append(db.inventory(row))
            gains.append(values)
    groups = {"train": [(None, row) for row in rows]}
    codec, _, batch = enc.prepare(ck, "train", groups=groups)
    plan = dict(
        version="single-fit-1",
        protocol=task.RULES,
        inventory=training["inventory"],
        training=training["training"],
        tokens=training["tokens"],
        prefix_plan=batch.plan,
        micro=r.MICRO,
        group=r.GROUP,
        source=r.source(),
    )
    if any(training["run"][k] != v for k, v in plan.items()):
        raise ValueError("Different training codes")
    return codec, batch, plan, rows, gains


def outcomes(folder, tables):
    parents, grades = [], []
    for v, _, y in db.measured(tables, "test"):
        parents.append(v)
        if y is not None:
            grades.append(y)
    cases, old, raw, _ = db.recover(
        parents, db.rows(tables, "decisions", "test"), db.coefficients(tables)
    )
    rows = [row for _, row in cases]
    pooled = read(folder / "orders.json")
    reference = read(folder / "reference.json")
    if (
        any(reference[k] != old[k] for k in ("ids", "answers"))
        or pooled["source"] != digest(folder / "reference.json")
        or any(pooled[k] != v for k, v in two_orders.proposals(rows, old["answers"], raw).items())
    ):
        raise ValueError("Changed comparison policies")
    choices = read(folder / "choices.json")
    packed = {}
    for way in q.WAYS:
        path = folder / "logits" / (way + ".safetensors")
        data = {k: x.numpy() for k, x in fit.fit.reader(path).items()}
        packed[way] = q.encode(data, choices["distinct"])
        # Compare one-at-a-time CPU lookup with every saved physical decision.
        look = lookup.dictionary(read(folder / "codes.json"), data, choices["labels"])
        for i, row in enumerate(rows):
            answer = lookup.query(row, lookup.DEFAULT, look, data)
            lookup.check_action(answer, choices, i, way)
    attacks = q.verify(rows, packed, choices)
    scores, subset = grade.grade(cases, grades, choices, old, pooled, attacks)
    results = read(folder / "results.json")
    if any(results[k] != v for k, v in scores.items()) or results["subset"] != api.fingerprint(
        subset
    ):
        raise ValueError("Changed chain score")


def recover(folder, root, data, manifest, ck):
    tables = db.evidence(data, sha256=manifest)
    training = read(folder / "training.json")
    restore(root, folder, training)
    actual = p.audit.report(root, inputs(tables, training, ck))
    if actual != training:
        raise ValueError("Could not reproduce all optimizer records")
    outcomes(folder, tables)
    return schema.recovery(training, schema.common.pins(schema.sources()), manifest)


def operators(folder, ck, skeleton):
    import peft
    import transformers

    base = backbone.checkpoint("gpt-oss", ck, weights=False)
    opts = dict(local_files_only=True, trust_remote_code=False)
    cfg = transformers.AutoConfig.from_pretrained(base, **opts)
    codec = transformers.AutoTokenizer.from_pretrained(base, **opts)
    info = read(folder / "architecture.json")
    demo = read(folder / "example.json")
    if demo["prompt"] != info["instruction"]:
        raise ValueError("Wrong example prompt")
    head = info["template"].format(prompt=demo["prompt"])
    lookup_ids = dict(zip(info["words"], info["tokens"], strict=True))
    header = codec.encode(head, add_special_tokens=False)
    if header != read(folder / "queries.json")["test"]["header"]:
        raise ValueError("Different prompt header")
    for tag in demo["labels"]:
        for offset, marker, words in (
            (enc.MARK, "", "AB"),
            (enc.TAIL, info["tester_marker"], "01234567"),
        ):
            prompt = head + tag + marker
            token_ids = codec.encode(prompt, add_special_tokens=False)
            if (
                len(token_ids) != len(header) + offset
                or token_ids[: len(header)] != header
                or any(
                    codec.encode(prompt + c, add_special_tokens=False)
                    != token_ids + [lookup_ids[c]]
                    for c in words
                )
            ):
                raise ValueError("Different prompt position or token")
    keys = schema.hashes(read(folder / "training.json"))
    tests = {}
    for name, rel in schema.layout().items():
        path = folder / rel
        raw = io.peft_io.read(path, keys[name])
        model = io.peft_io.load_peft(skeleton(cfg), path, raw)
        del model
        tests[name] = io.peft_io.operators(path, raw)
    return dict(
        peft=peft.__version__,
        transformers=transformers.__version__,
        tokenizer=digest(base / "tokenizer.json"),
        operators=tests,
        targets=digest(Path(io.peft_check.__file__)),
        loader=digest(Path(io.peft_io.__file__)),
    )


def check(folder, sha256, data, ck, skeleton):
    stamp = verify(folder, sha256)
    ops = operators(folder, ck, skeleton)
    with TemporaryDirectory() as tmp:
        receipt = recover(
            folder, Path(tmp), data, read(folder / "architecture.json")["dataset"], ck
        )
    return dict(model=stamp, recovery=receipt, package=digest(Path(__file__)), **ops)


@torch.no_grad()
def replay(folder, ck, *, sha256=None, guard=False):
    """Recompute all independent inputs twice, first sharing the instruction, then in full."""
    status = verify(folder, sha256)
    choices, raw, cases, _ = p.locked(digest(p.PICKS))
    rows = [v for _, v in cases]
    codec, original, batch = enc.checked(ck, "test", choices["tokens"])
    if original != rows:
        raise ValueError("Different play order")
    reference = choices["runs"]["first"]
    with p.blocks.Guard(mib=fit.CAP_MIB, reserve=fit.RESERVE, local=guard) as check:
        net = p.blocks.Weights(backbone.checkpoint("gpt-oss", ck))
        states, prefix = enc.extract(net, batch, check)
        scores, meta = p.play(net, codec, batch, states, loader(folder), check)
        if (
            any(
                prefix[k] != reference["prefix"][k]
                for k in ("plan", "sha256", "torch", "cuda", "differences")
            )
            or meta["native_sha256"] != reference["native_sha256"]
        ):
            raise ValueError("Different activations")
        actual = {
            k: q.encode({j: v.numpy() for j, v in values.items()}, len(batch.panel.labels))
            for k, values in scores.items()
        }
        if api.canonical(actual) != api.canonical(raw):
            raise ValueError("Different live logits")
        q.verify(rows, actual, choices)
        if example(rows, choices, actual) != read(folder / "example.json"):
            raise ValueError("Changed shared example")
    return dict(
        model=status["sha256"],
        choices=digest(p.PICKS),
        shared=prefix["sha256"],
        unshared=meta["native_sha256"],
        example=api.fingerprint(read(folder / "example.json")),
        package=digest(Path(__file__)),
        **schema.dimensions(),
    )
