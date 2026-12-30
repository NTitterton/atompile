"""Predict full physical-order drawings after swapping feedback between matching prompts."""

from __future__ import annotations

import gzip
import json
import re
from pathlib import Path

import torch

from atompile import probe_swaps as game
from atompile.fetch import atomic_json, digest

from . import combination_package as pack

t, b, enc = pack.p, pack.b, pack.enc
p, q = t.p, t.q
ORDER = "physical"
TOKENS = Path("reports/probe-swap-tokens.json")
PICKS = Path("reports/probe-swap-choices.json")
LOGITS = Path("reports/probe-swap-logits.json.gz")
LIMIT = 25_000_000


def source():
    return {
        **t.source(),
        **b.a.modules(t, game, pack, pack.player),
        __name__: digest(Path(__file__)),
    }


def interventions(codec, batch, plan, probes, exhaustive):
    """Only replace values in the description, preserving marker positions exactly."""
    if plan["order"] != ORDER or plan["feedback"] != game.OBSERVATIONS:
        raise ValueError("Unexpected reference prompt")
    altered = []
    for shift in range(game.K):
        swapped = game.swap(probes, shift)
        prompts = b.prompt_list(swapped, "test", ORDER)
        test = enc.tokenize(prompts, codec, exhaustive=exhaustive)
        columns = t.f.query.mapping(swapped, ORDER)
        if (
            not torch.equal(test.lengths, batch.lengths)
            or b.a.stamp(columns.tolist()) != plan["columns"]
        ):
            raise ValueError("Marker positions or output columns changed")
        identical = (batch.ids == test.ids).all(1)
        if shift == 0 and not identical.all():
            raise ValueError("Reference inputs changed")
        altered.append((test, dict(plan, tokens=test.description), int(identical.sum())))
    return altered


def inputs(ck, exhaustive=False):
    training, _ = t.sealed(ORDER, game.OBSERVATIONS)
    old, _ = t.locked(ORDER, game.SUBMISSION, game.OBSERVATIONS)
    codec, batch, plan, _ = t.prepare(training, game.OBSERVATIONS, ck)
    if plan != old["runs"][0]["prefix"]["plan"]:
        raise ValueError("Token archive no longer matches the original choices")
    probes = b.observations("test", game.OBSERVATIONS)
    requests = interventions(codec, batch, plan, probes, exhaustive)
    if len({v[1]["tokens"]["inputs"] for v in requests}) != game.K:
        raise ValueError("Duplicate complete intervention")
    receipt = dict(
        version="probe-swap-queries-1",
        submission=game.SUBMISSION,
        source=source(),
        plans=[plan for _, plan, _ in requests],
        identical=[n for _, _, n in requests],
        sources=[[game.source(i, d) for i in range(game.ROWS)] for d in range(game.K)],
    )
    return codec, requests, receipt


def tokens(ck, verify):
    _, _, ledger = inputs(ck, not verify)
    b.sweep.record(TOKENS, ledger, verify)
    return ledger["identical"]


def setup(ck, folder, model, pin):
    ledger = b.sweep.verify_file(TOKENS, pin)
    codec, requests, calculated = inputs(ck)
    if calculated != ledger:
        raise ValueError("Changed the published prompts")
    if not model or pack.verify(folder, model)["sha256"] != model:
        raise ValueError("Verify the adapter package first")
    meta = dict(version="probe-swap-play-1", tokens=pin, model=model, source=source())
    return meta, codec, requests


def checked(scores):
    if set(scores) != set(pack.api.p.PLAYERS) or any(
        v.dtype != torch.float32 for v in scores.values()
    ):
        raise ValueError("Need all players with float32 readouts")
    for name, tensor in scores.items():
        pack.api.p.values(name, tensor.numpy(), game.ROWS)
    return {name: v.numpy() for name, v in scores.items()}


def accept(first, raw, original, known):
    prefix = original["runs"][0]["prefix"]
    if any(first[k] != prefix[k] for k in ("sha256", "torch", "cuda", "plan")) or set(raw) != set(
        known
    ):
        raise ValueError("Mismatch in original hidden states or runtime")
    for key, saved in known.items():
        if raw[key].tobytes() != pack.api.p.values(key, saved, game.ROWS).tobytes():
            raise ValueError("Failed to reproduce the original raw scores")


@torch.no_grad()
def play(ck, folder, model, pin, dest, reserve, guard):
    if dest.is_symlink() or folder.is_symlink() or dest.resolve().is_relative_to(folder.resolve()):
        raise ValueError("Use a fresh, separate output folder")
    meta, codec, requests = setup(ck, folder, model, pin)
    original, known = t.locked(ORDER, game.SUBMISSION, game.OBSERVATIONS)

    def load(seed, role):
        return pack.fit.fit.reader(pack.weights(folder, ORDER, seed, role))

    with p.league.lock(dest, verify=False):
        if any(dest.iterdir()):
            raise ValueError("Use a fresh folder")
        p.cache.budget(dest, reserve, 12_000_000)
        history = []
        with p.blocks.Guard(mib=p.fit.CAP_MIB, reserve=p.fit.RESERVE, local=guard) as check:
            net = p.blocks.Weights(p.backbone.checkpoint("gpt-oss", ck))
            for shift, (tokens, context, _) in enumerate(requests):
                print("shift", shift, flush=True)
                states, info = enc.common.features(net, tokens, context, check)
                scores = p.play(net, codec, states, check, load)
                observed = checked(scores)
                if shift == 0:
                    accept(info, observed, original, known)
                dest_file = dest / f"{shift}.safetensors"
                p.save(scores, dest_file)
                history.append(dict(shift=shift, prefix=info, scores=digest(dest_file)))
                del states, scores, observed
        atomic_json(dest / "run.json", dict(meta, history=history))


def read_once(folder, meta, requests):
    with p.league.lock(folder, verify=True):
        config = pack.fit.read(folder / "run.json")
        recordings = config["history"]
        if (
            folder.is_symlink()
            or any(v.is_symlink() for v in folder.iterdir())
            or config != dict(meta, history=recordings)
            or len(recordings) != game.K
        ):
            raise ValueError("Changed swap run")
        values = []
        for shift, (item, (_, context, _)) in enumerate(zip(recordings, requests, strict=True)):
            dest = folder / f"{shift}.safetensors"
            if (
                item["shift"] != shift
                or item["prefix"]["plan"] != context
                or item["scores"] != digest(dest)
            ):
                raise ValueError("Changed stored readout or plan")
            values.append(checked(pack.fit.fit.reader(dest)))
        return recordings, values


def read_raw():
    if LOGITS.is_symlink() or not LOGITS.is_file() or LOGITS.stat().st_size > LIMIT:
        raise ValueError("Missing or oversized swap readouts")
    with gzip.open(LOGITS, "rb") as stream:
        blob = stream.read(LIMIT + 1)
    if len(blob) > LIMIT:
        raise ValueError("Oversized swap payload")
    scores = json.loads(blob)
    if b.a.WRITE(scores) != blob or set(scores) != {str(k) for k in range(1, game.K)}:
        raise ValueError("Incorrect raw swap data")
    return scores


def decisions(extra):
    original, _ = t.locked(ORDER, game.SUBMISSION, game.OBSERVATIONS)
    probes = b.observations("test", game.OBSERVATIONS)
    choices = [original["picks"]]
    if set(extra) != {str(k) for k in range(1, game.K)}:
        raise ValueError("Missing counterfactual")
    for d in range(1, game.K):
        batch = game.swap(probes, d)
        choices.append(
            t.verify_scores(extra[str(d)], batch, ORDER, t.f.query.mapping(batch, ORDER))
        )
    return choices


def agreement(meta, reference, ledger, values):
    if (
        set(meta) != {"version", "tokens", "model", "source"}
        or meta["version"] != "probe-swap-play-1"
        or meta["source"] != source()
        or not re.fullmatch("[a-f0-9]{64}", meta["model"])
        or ledger["source"] != meta["source"]
        or ledger["submission"] != game.SUBMISSION
        or len(values) != 2
        or any(len(part) != game.K for part in values)
    ):
        raise ValueError("Missing independent runs or model identity")
    for d in range(game.K):
        x, y = (v[d] for v in values)
        left, right = x["prefix"], y["prefix"]
        if (
            x["shift"] != d
            or y["shift"] != d
            or not re.fullmatch("[a-f0-9]{64}", left["sha256"])
            or left["plan"] != ledger["plans"][d]
            or any(left[k] != right[k] for k in ("plan", "sha256", "torch", "cuda"))
            or any(left[k] != reference[k] for k in ("torch", "cuda"))
            or (not d and any(left[k] != reference[k] for k in ("plan", "sha256")))
        ):
            raise ValueError("Inconsistent repeat or control")


def record(ck, folder, model, pin, outputs, verify):
    if len(outputs) != 2 or outputs[0].resolve() == outputs[1].resolve():
        raise ValueError("Two separate recordings are required")
    meta, _, requests = setup(ck, folder, model, pin)
    original, known = t.locked(ORDER, game.SUBMISSION, game.OBSERVATIONS)
    both = [read_once(dest, meta, requests) for dest in outputs]
    runs = [v[0] for v in both]
    ledger = b.sweep.verify_file(TOKENS, pin)
    agreement(meta, original["runs"][0]["prefix"], ledger, runs)
    extra = {}
    for d in range(game.K):
        raw = t.compare([(recordings[d], values[d]) for recordings, values in both])
        if d == 0:
            accept(runs[0][0]["prefix"], both[0][1][0], original, known)
        else:
            extra[str(d)] = raw
    choices = decisions(extra)
    body = b.a.WRITE(extra)
    if not verify and not LOGITS.exists():
        if len(body) > LIMIT or LOGITS.is_symlink():
            raise ValueError("Invalid swap archive")
        with LOGITS.open("xb") as stream:
            stream.write(gzip.compress(body, mtime=0))
    if read_raw() != extra:
        raise ValueError("Different swap archive")
    details = dict(
        meta=meta,
        runs=runs,
        shifts=choices,
        logits=digest(LOGITS),
        payload=b.a.stamp(extra),
        submission=game.SUBMISSION,
    )
    b.sweep.record(PICKS, details, verify)
    return sum(v["logits"] for v in choices)


def recover(pin):
    note = b.sweep.verify_file(PICKS, pin)
    meta = note["meta"]
    ledger = b.sweep.verify_file(TOKENS, meta["tokens"])
    original, _ = t.locked(ORDER, game.SUBMISSION, game.OBSERVATIONS)
    agreement(meta, original["runs"][0]["prefix"], ledger, note["runs"])
    extra = read_raw()
    export = pack.fit.read(pack.EXPORT)
    if (
        note["submission"] != game.SUBMISSION
        or note["logits"] != digest(LOGITS)
        or note["payload"] != b.a.stamp(extra)
        or decisions(extra) != note["shifts"]
        or export["model"]["sha256"] != meta["model"]
        or export["dataset"] != game.ARCHIVE
    ):
        raise ValueError("Mismatched swap archive")
    reference = b.sweep.verify_file(b.OBS, game.OBSERVATIONS)["controls"]
    groups = {}
    for d, item in enumerate(note["shifts"]):
        controls = [reference[game.source(i, d)] for i in range(game.ROWS)]
        groups[d] = game.originals(item["designs"], controls)
    return groups
