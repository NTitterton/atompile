"""Replay the Launch Repair decisions with three changes to the displayed report."""

from __future__ import annotations

import argparse
import gzip
import time
from pathlib import Path

import torch

from atompile import launch_feedback as study
from atompile.fetch import atomic_json, digest
from nanollm.posttrain.encode import save
from nanollm.workshop import launch_players as p

io, common = p.io, p.enc.old.common
cfg = Path("configs/launch-feedback.json")
PIN = "a3daf2db8c412997da38deb2ba478fe723f4b6222b4a4f5aee3649871c10e9db"
PICKS = Path("reports/launch-feedback.json")
LOGITS = Path("reports/launch-feedback.json.gz")
RESULT = Path("reports/launch-feedback-results.json")
MAIN = Path("reports/launch-repair.json")
LIMIT = 12_000_000


def load():
    if cfg.is_symlink() or digest(cfg) != PIN:
        raise ValueError("Need the registered feedback controls")
    spec = io.search.load(cfg)
    if (
        spec["modes"] != list(study.MODES)
        or spec["fixed"]["mode"] != study.MODAL
        or spec["fresh"] != study.N
        or spec["example"] != study.g.DEMO
    ):
        raise ValueError("Wrong interventions")
    original, dataset, _ = p.locked(spec["picks"])
    if original["fit"] != spec["fit"] or original["inputs"] != spec["inputs"]:
        raise ValueError("Different training run")
    return original, dataset, io.search.raw(p.LOGITS, p.LIMIT)


def header():
    return dict(
        protocol=PIN,
        study=digest(Path(study.__file__)),
        cli=digest(Path(__file__)),
        grade=digest(Path(study.grade.__file__)),
        original=digest(p.PICKS),
    )


def prepare(dataset, mode, ck):
    original = p.enc.prompts(dataset, "test")
    modified, description = study.texts(dataset[0], dataset[2], mode)
    if (
        modified[study.N :] != original[study.N :]
        or not description["bits_changed"]
        or any(len(a) != len(b) for a, b in zip(original, modified, strict=True))
    ):
        raise ValueError("Wrong intervention or changed control")
    training = p.sealed(digest(p.r.FIT))
    codec, initial, context = p.prepare(training, ck)
    batch = p.enc.old.tokenize(modified, codec, exhaustive=True)
    if (
        not torch.equal(batch.ids[study.N :], initial.ids[study.N :])
        or set(batch.description) != set(initial.description)
        or any(
            batch.description[k] != v
            for k, v in initial.description.items()
            if k not in ("inputs", "prompts")
        )
        or batch.description["inputs"] == initial.description["inputs"]
        or batch.description["prompts"] != description["prompts"]
    ):
        raise ValueError("Unexpected tokenization or position change")
    info = dict(**header(), mode=mode, inputs=description)
    return info, codec, batch, {**context, "tokens": batch.description, "intervention": info}


def predict(dataset, original, mode, models, folder, ck, guard, reserve):
    training = p.sealed(digest(p.r.FIT))
    if folder.is_symlink() or models.is_symlink() or models.resolve() == folder.resolve():
        raise ValueError("Separate the fitted parameters and predictions")
    with p.league.lock(models, verify=True), p.league.lock(folder, verify=False):
        if any(folder.iterdir()) or p.fit.read(models / "fit.json") != training["run"]:
            raise ValueError("Need the original fits and a fresh output")
        p.cache.budget(folder, reserve, 4_000_000)
        for seed in p.r.SEEDS:
            p.r.confirm(
                models / str(seed),
                training["run"]["seeds"][str(seed)],
                seed,
                training["training"],
                training["run"]["prefix"]["sha256"],
            )
        loader = common.factors(models, training["run"])
        info, codec, batch, context = prepare(dataset, mode, ck)
        with p.blocks.Guard(mib=p.fit.CAP_MIB, reserve=p.fit.RESERVE, local=guard) as check:
            net = p.blocks.Weights(p.backbone.checkpoint("gpt-oss", ck))
            start = time.monotonic()
            states, note = common.features(net, batch, context, check)
            scores = p.original.play(net, codec, states, check, loader)
            stats = p.blocks.stats()
            seconds = time.monotonic() - start
        study.confirmed(original, {k: v.tolist() for k, v in scores.items()})
        file = folder / "scores.safetensors"
        save(scores, file)
        atomic_json(
            folder / "run.json",
            dict(**info, prefix=note, scores=digest(file), seconds=seconds, resources=stats),
        )
        print(mode, info["inputs"], digest(file), flush=True)


def folders(root, mode):
    choices = [root / (mode + "-" + str(j)) for j in (1, 2)]
    if root.is_symlink() or choices[0].resolve() == choices[1].resolve():
        raise ValueError("Use two separate passes")
    return choices


def assemble(data, raw, receipts):
    original, dataset, reference = data
    panel, doc, observed = dataset
    if set(raw) != set(study.MODES) or set(receipts) != set(study.MODES):
        raise ValueError("Expected three feedback controls")
    outputs = {}
    for mode in study.MODES:
        info = dict(**header(), mode=mode, inputs=study.texts(panel, observed, mode)[1])
        first, second = receipts[mode]
        for rec in (first, second):
            tokens = rec["prefix"]["plan"]["tokens"]
            if (
                any(rec[k] != v for k, v in info.items())
                or rec["prefix"]["plan"]["intervention"] != info
                or tokens["prompts"] != info["inputs"]["prompts"]
            ):
                raise ValueError("Wrong input")
        if (
            first["prefix"]["plan"] != second["prefix"]["plan"]
            or first["prefix"]["sha256"] != second["prefix"]["sha256"]
            or first["scores"] != second["scores"]
        ):
            raise ValueError("Changed prefix or output")
        outputs[mode] = study.submission(panel, doc, raw[mode], original["picks"], reference)
    return dict(
        **header(),
        version="feedback-choices-1",
        runs=receipts,
        training=study.training(observed),
        modes=outputs,
        payload=study.g.stamp(raw),
        archive=digest(LOGITS),
    )


def pack(data, root, ck, reserve, verify):
    if any(x.is_symlink() or x.exists() != verify for x in (PICKS, LOGITS)):
        raise ValueError("Record once and verify after")
    receipts, raw = {}, {}
    for mode in study.MODES:
        meta, _, _, context = prepare(data[1], mode, ck)
        runs = [p.previous(folder, meta, context) for folder in folders(root, mode)]
        raw[mode] = p.match(*runs)
        receipts[mode] = [z[0] for z in runs]
    body = io.encode(raw)
    if len(body) > LIMIT:
        raise ValueError("Unexpected readout size")
    p.cache.budget(LOGITS.parent, reserve, 2 * LIMIT)
    if not verify:
        io.search.src.write_once(LOGITS, gzip.compress(body, mtime=0), False)
    if io.encode(io.search.raw(LOGITS, LIMIT)) != body:
        raise ValueError("Changed readouts")
    record = assemble(data, raw, receipts)
    io.search.src.write_once(PICKS, io.encode(record), verify)
    print(PICKS, digest(PICKS), record["training"]["action"], flush=True)


def locked(data, pin):
    if PICKS.is_symlink() or digest(PICKS) != pin:
        raise ValueError("Unexpected feedback choices")
    raw = io.search.raw(LOGITS, LIMIT)
    record = assemble(data, raw, io.search.load(PICKS)["runs"])
    if io.encode(record) != PICKS.read_bytes():
        raise ValueError("Changed choices")
    return record


def grade(data, record, pin, main, reserve, verify):
    if (
        MAIN.is_symlink()
        or digest(MAIN) != main
        or RESULT.is_symlink()
        or RESULT.exists() != verify
    ):
        raise ValueError("Expected a verified primary result and correct output path")
    metrics = io.search.load(MAIN)
    if (
        metrics["choices"] != digest(p.PICKS)
        or metrics["grades"] != digest(Path(study.grade.__file__))
        or metrics["answers"] != digest(io.OUT["answers"])
    ):
        raise ValueError("Wrong primary inputs")
    note, (panel, _, observed), _ = data
    again, _, answers = io.archive("answers", note["plan"], digest(p.PICKS), "check")
    if panel != again:
        raise ValueError("Different observed drafts")
    effects = study.compare(
        study.outcomes(observed, answers),
        note["picks"]["moves"],
        {k: v["picks"]["moves"] for k, v in record["modes"].items()},
        record["training"],
        metrics["test"],
    )
    result = dict(
        **header(),
        version="feedback-results-1",
        main=main,
        choices=pin,
        training=record["training"]["action"],
        modal=study.MODAL,
        methods=effects,
    )
    p.cache.budget(RESULT.parent, reserve, 2_000_000)
    io.search.src.write_once(RESULT, io.encode(result), verify)
    print(RESULT, digest(RESULT), effects["league"]["original"], flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "mode", choices=["validate", "predict", "record", "verify", "check", "score", "rescore"]
    )
    cli.add_argument("--control", choices=study.MODES)
    cli.add_argument("--pass-number", type=int, choices=[1, 2])
    cli.add_argument("--models", type=Path)
    cli.add_argument("--root", type=Path)
    cli.add_argument("--picks")
    cli.add_argument("--main")
    cli.add_argument("--checkpoints", type=Path, default=p.backbone.CHECKPOINTS)
    cli.add_argument("--guard-service", action="store_true")
    cli.add_argument("--reserve-gb", type=float, default=10)
    a = cli.parse_args()
    for f, modes in {
        "root": ("predict", "record", "verify"),
        "models": ("predict",),
        "control": ("predict",),
        "pass_number": ("predict",),
        "picks": ("check", "score", "rescore"),
        "main": ("score", "rescore"),
    }.items():
        if (getattr(a, f) is not None) != (a.mode in modes):
            cli.error(f"Use --{f.replace('_', '-')} only and always with {', '.join(modes)}")
    data = load()
    if a.mode == "validate":
        for k in study.MODES:
            print(k, prepare(data[1], k, a.checkpoints)[0]["inputs"], flush=True)
        print(study.training(data[1][2]), flush=True)
    elif a.mode == "predict":
        folder = folders(a.root, a.control)[a.pass_number - 1]
        predict(
            data[1],
            data[2],
            a.control,
            a.models,
            folder,
            a.checkpoints,
            a.guard_service,
            a.reserve_gb,
        )
    elif a.mode in ("record", "verify"):
        pack(data, a.root, a.checkpoints, a.reserve_gb, a.mode == "verify")
    else:
        rec = locked(data, a.picks)
        if a.mode == "check":
            for k, v in rec["modes"].items():
                print(k, v["changed"], flush=True)
        else:
            grade(data, rec, a.picks, a.main, a.reserve_gb, a.mode == "rescore")


if __name__ == "__main__":
    main()
