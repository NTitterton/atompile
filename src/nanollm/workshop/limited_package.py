"""Export limited endpoint adapters with paired predictions and optimizer traces."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from atompile import bounded_results as grade
from atompile import exchange_tables as db
from atompile import integrity
from atompile import limited_lookup as lookup
from atompile import limited_release as schema
from atompile.fetch import atomic_json, digest
from nanollm.posttrain import backbone

from . import bounded_players as p
from . import chain_package as chain
from . import exchange_package as earlier
from . import limited_player as live
from . import new_loads as forces
from . import role_io as io

r, fit, enc = p.r, p.fit, p.r.enc
q, task, api = p.choices, p.choices.b, p.api
archive = earlier.archive
NAME = schema.NAME
STAGE = lookup.SNAPSHOT
EXPORT = Path("reports/bounded-players-export.json")
AUDIT = Path("reports/bounded-players-audit.json")
read = schema.read


def architecture(training, manifest):
    info = chain.architecture(training, manifest)
    info.update(
        protocol=task.RULES,
        paths=schema.layout(),
        default=lookup.DEFAULT,
        comparison=digest(schema.sources()["comparison.json"]),
        correction=dict(amplitude=task.AMP, scale=task.SCALE),
        designer="Use the unshared A minus B contrast. Subtract the base contrast in float32. Apply 0.25 tanh(delta / 4) in float64 and add the signed physical prior.",
        lookup=digest(Path(lookup.__file__)),
        inference=digest(Path(live.__file__)),
        marker_module=digest(Path(task.__file__)),
    )
    return info


DETAIL = Path("reports/bounded-chains.json.gz")


def loader(folder):
    paths = schema.layout()

    def load(agent, branch, arm, seed):
        name = f"{branch}-{arm}-{seed}"
        if name not in paths:
            raise ValueError("Unknown bounded adapter")
        r.previous.reload_weights(agent, folder / paths[name] / "adapter_model.safetensors")

    return load


def example(rows, choices, raw):
    panel = task.catalog(rows)
    values = q.decode(raw["unshared"], len(panel.labels))
    codes = lookup.dictionary(list(panel.labels), values, choices["labels"])
    one = lookup.query(rows[0], lookup.DEFAULT, codes, values)
    return lookup.check_action(one, choices, 0, "unshared")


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
    for seed in r.SEEDS:
        sub = root / f"bounded-{seed}"
        atomic_json(sub / "receipt.json", entry["seeds"]["bounded"][str(seed)])
    keys = (
        "original",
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
    choices, rows, raw, _ = p.locked(pins["choices.json"])
    receipts = read(archive.RECEIPT)
    training = read(folder / "training.json")
    cfg = read(folder / "architecture.json")
    schema.provenance(cfg, receipts, training, choices, read(folder / "results.json"), pins)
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
    """Take every training seed in order, with no selection by test performance."""
    choices, rows, raw, _ = p.locked(seal)
    ref, training = p.sealed(choices["fit"])
    models = root / "bounded-models"
    first = root / "bounded-players" / "first"
    info = p.metadata(choices["plan"], choices["dictionary"], choices["fit"])
    if (
        root.is_symlink()
        or models.is_symlink()
        or not models.is_dir()
        or read(archive.RECEIPT)["sha256"] != manifest
        or dest.is_symlink()
        or dest.exists()
    ):
        raise ValueError("Unexpected bounded weights or game archive")
    db.evidence(data, sha256=manifest)
    p.load_both(root / "single-chains-models", models, ref, training)
    for phase in p.STAGES:
        report, values = p.read_pass(first.parent / phase, phase, info)
        if report != choices["runs"][phase] or values != raw:
            raise ValueError("Different repeated predictions")
    if rows != lookup.inventories():
        raise ValueError("Different public inputs")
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
    codec, batch, plan, rows, gains = chain.inputs(tables, p.b.reference(), ck)
    bounded = dict(
        plan,
        version="bounded-fit-1",
        protocol=task.RULES,
        source=p.b.source(),
        original=digest(r.FIT),
    )
    if any(training["run"][k] != v for k, v in bounded.items()):
        raise ValueError("Different training codes")
    return codec, batch, bounded, rows, gains


def outcomes(folder):
    rows = lookup.inventories()
    choices = read(folder / "choices.json")
    packed = {}
    for way in q.WAYS:
        path = folder / "logits" / (way + ".safetensors")
        data = {k: x.numpy() for k, x in fit.fit.reader(path).items()}
        packed[way] = q.encode(data, choices["distinct"])
        groups = lookup.dictionary(read(folder / "codes.json"), data, choices["labels"])
        for i, row in enumerate(rows):
            answer = lookup.query(row, lookup.DEFAULT, groups, data)
            lookup.check_action(answer, choices, i, way)
    q.verify(rows, packed, choices)
    results = read(folder / "results.json")
    gains = forces.measured(choices["plan"], digest(folder / "choices.json"), results["loads"])
    scores, detail = grade.analyze(rows, gains, choices)
    if (
        any(results[k] != v for k, v in scores.items())
        or digest(DETAIL) != results["detail"]
        or lookup.read(DETAIL, 3_000_000, True) != api.canonical(detail)
    ):
        raise ValueError("Changed bounded outcomes")


def recover(folder, root, data, manifest, ck):
    training = read(folder / "training.json")
    tables = db.evidence(data, sha256=manifest)
    restore(root, folder, training)
    actual = p.b.report(root, inputs(tables, training, ck))
    if actual != training:
        raise ValueError("Unable to reproduce optimizer traces")
    outcomes(folder)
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
def replay(folder, ck, *, chains, sha256=None, guard=False):
    """Repeat both paths. The original guided comparator comes from Chain Players."""
    status = verify(folder, sha256)
    other = read(folder / "comparison.json")["model"]
    if chain.verify(chains, other["sha256"]) != other:
        raise ValueError("Different comparison weights")
    choices, rows, raw, _ = p.locked(digest(p.PICKS))
    codec, original, batch = p.tokens.checked(ck, choices["plan"], choices["dictionary"])
    if original != rows:
        raise ValueError("Different play order")
    reference = choices["runs"]["first"]
    bounded, earlier_load = loader(folder), chain.loader(chains)

    def both(player, branch, arm, seed):
        if branch == "isolated":
            bounded(player, "bounded", arm, seed)
        elif branch == "guided":
            earlier_load(player, branch, arm, seed)
        else:
            raise ValueError("Unexpected scoring slot")

    with p.blocks.Guard(mib=fit.CAP_MIB, reserve=fit.RESERVE, local=guard) as check:
        net = p.blocks.Weights(backbone.checkpoint("gpt-oss", ck))
        states, prefix = enc.extract(net, batch, check)
        scores, meta = p.p.play(net, codec, batch, states, both, check)
        if (
            any(
                prefix[k] != reference["prefix"][k]
                for k in ("plan", "sha256", "torch", "cuda", "differences")
            )
            or meta["native_sha256"] != reference["native_sha256"]
        ):
            raise ValueError("Different activations")
        actual = {
            k: q.encode(
                {q.translate(j): v.numpy() for j, v in values.items()}, len(batch.panel.labels)
            )
            for k, values in scores.items()
        }
        if api.canonical(actual) != api.canonical(raw):
            raise ValueError("Different live logits")
        q.verify(rows, actual, choices)
        if example(rows, choices, actual) != read(folder / "example.json"):
            raise ValueError("Changed independent example")
    return dict(
        model=status["sha256"],
        comparison=other["sha256"],
        choices=digest(p.PICKS),
        shared=prefix["sha256"],
        unshared=meta["native_sha256"],
        example=api.fingerprint(read(folder / "example.json")),
        package=digest(Path(__file__)),
        **schema.dimensions(),
    )
