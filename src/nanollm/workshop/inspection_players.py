"""Score the new inspection prompts twice under every frozen adapter, then seal all choices."""

from __future__ import annotations

import gzip
import time
from pathlib import Path

import torch

from atompile import inspection_choices as game
from atompile.fetch import atomic_json, digest
from nanollm.rival import league

from . import inspection_fit as run
from . import inspection_trials as trial

p, enc = game.p, run.enc
BLOCK_BYTES = 4_000_000
VOTE_BYTES = 6_000_000
STEP = game.GROUPS


def sequence(reverse):
    tasks = [(case, k) for case in p.CASES for k in STEP]
    return list(reversed(tasks)) if reverse else tasks


def order(reverse):
    result = ["base", *("-".join((role, arm, str(seed))) for role, arm, seed in game.MODELS)]
    return result[::-1] if reverse else result


def code():
    return {
        __name__: digest(Path(__file__)),
        trial.__name__: digest(Path(trial.__file__)),
        **game.source(),
    }


def inputs(plan, initial, fit):
    panel, seen, training, dev = game.experiment(plan, initial, fit)
    if training["plan"]["source"] != run.source():
        raise ValueError("The prediction code must use the audited model")
    job = dict(
        protocol=p.PIN,
        plan=plan,
        initial=initial,
        training=fit,
        seen=game.dev.mark(seen),
        code=code(),
    )
    return job, panel["drafts"], seen, training, dev


def weights(root, training):
    if root.is_symlink() or not root.is_dir():
        raise ValueError("Expected a local adapter folder")
    files = {}
    for role, phase, seed in game.MODELS:
        parent = run.folder(root, seed, phase)
        path = parent / (role + ".safetensors")
        pin = training["run"]["seeds"][str(seed)][phase]["adapters"][role]
        if parent.is_symlink() or path.is_symlink() or digest(path) != pin:
            raise ValueError("Different adapter for inspection")
        files[f"{role}-{phase}-{seed}"] = (role, path, pin)
    return files


def zero(player):
    """Every projection starts at the native checkpoint when all B factors vanish."""
    with torch.no_grad():
        for k, v in player.factors().items():
            if k.endswith(".lora_B.weight"):
                v.zero_()
    if sum(k.endswith(".lora_B.weight") for k in player.factors()) != 4:
        raise ValueError("Unexpected adapter")


@torch.no_grad()
def readouts(player, files, states, ids, check, reverse):
    results = {}
    for name in order(reverse):
        check()
        if name == "base":
            zero(player)
            role = None
        else:
            role, path, pin = files[name]
            run.restore(path, pin, player)
        z = run.final(player, states, ids, check, role)
        results[name] = z.contiguous().cpu()
    return results


def paths(root, case, j, reverse):
    if case not in p.CASES or type(j) is not int or j not in STEP:
        raise ValueError("Unregistered observation or group")
    key = f"{case}-{j}"
    return root / (key + ".safetensors"), root / (
        key + ("-reverse" if reverse else "-forward") + ".json"
    )


def from_disk(root, job, case, j, reverse):
    path, record = paths(root, case, j, reverse)
    if (
        path.is_symlink()
        or record.is_symlink()
        or path.stat().st_size > BLOCK_BYTES
        or record.stat().st_size > 50000
    ):
        raise ValueError("Invalid block files")
    note = run.fit.read(record)
    if (
        note["job"] != job
        or note["part"] != j
        or note["case"] != case
        or note["order"] != order(reverse)
        or note["tensor"] != digest(path)
        or note["prefix"]["plan"]["mode"] != case
        or note["prefix"]["plan"]["part"] != j
    ):
        raise ValueError("Different inference plan")
    raw = game.pack({k: v.numpy() for k, v in run.fit.fit.reader(path).items()})
    if p.game.stamp(raw) != note["scores"]:
        raise ValueError("Different raw readouts")
    return raw, note


def predict(root, models, ck, settings, *, reverse=False, reserve=10, guard=False):
    job, words, seen, training, _ = settings
    if (
        root.is_symlink()
        or models.is_symlink()
        or root.resolve() == models.resolve()
        or root.resolve().is_relative_to(models.resolve())
        or models.resolve().is_relative_to(root.resolve())
    ):
        raise ValueError("Separate prediction and adapter folders")
    with league.lock(root, verify=False), league.lock(models, verify=True):
        if any(f.is_symlink() for f in root.iterdir()):
            raise ValueError("Unexpected prediction link")
        files = weights(models, training)
        run.cache.budget(root, reserve, 0 if reverse else len(sequence(False)) * BLOCK_BYTES)
        league.ensure(root / "plan.json", job, verify=reverse)
        if reverse:
            for mode, k in sequence(False):
                from_disk(root, job, mode, k, False)
        elif any(paths(root, c, k, True)[1].exists() for c, k in sequence(False)):
            raise ValueError("Forward traversal already complete")
        codec, tokenizer = enc.common.encoder(ck)
        if (
            tokenizer != training["plan"]["tokenizer"]
            or codec.revision != training["plan"]["revision"]
        ):
            raise ValueError("Unregistered tokenizer")
        with run.blocks.Guard(mib=run.fit.CAP_MIB, reserve=run.fit.RESERVE, local=guard) as check:
            net = run.blocks.Weights(run.backbone.checkpoint("gpt-oss", ck))
            torch.manual_seed(p.SEEDS[0])
            player = run.Player(net, codec)
            for case in p.CASES[::-1] if reverse else p.CASES:
                blocks = enc.chunks(codec, tokenizer, words, seen, case, reverse=reverse)
                for i, tokens, plan in blocks:
                    path, record = paths(root, case, i, reverse)
                    if record.exists():
                        _, note = from_disk(root, job, case, i, reverse)
                        if note["prefix"]["plan"] != plan:
                            raise ValueError("Changed prompt order on resume")
                        continue
                    start = time.monotonic()
                    states, prefix = enc.common.features(net, tokens, plan, check)
                    cols = run.previous.columns(words[p.group(i, False)])
                    values = readouts(
                        player, files, states, torch.as_tensor(cols, device="cuda"), check, reverse
                    )
                    raw = game.pack({k: v.numpy() for k, v in values.items()})
                    if reverse:
                        original, note = from_disk(root, job, case, i, False)
                        if (
                            note["prefix"]["sha256"] != prefix["sha256"]
                            or note["prefix"]["plan"] != plan
                            or raw != original
                        ):
                            raise ValueError("Changed prefix or scores on reversed traversal")
                    pin = run.write_tensor(path, values)
                    item = dict(
                        job=job,
                        part=i,
                        case=case,
                        order=order(reverse),
                        scores=p.game.stamp(raw),
                        tensor=pin,
                        prefix=prefix,
                        seconds=time.monotonic() - start,
                    )
                    atomic_json(record, item)
                    from_disk(root, job, case, i, reverse)
                    print(
                        case,
                        i,
                        "reverse" if reverse else "forward",
                        item["seconds"],
                        pin,
                        flush=True,
                    )
                    del states, values, raw


def collect(root, job, training):
    archive = {k: {} for k in p.CASES}
    reports = {k: [[], []] for k in p.CASES}
    if root.is_symlink() or run.fit.read(root / "plan.json") != job:
        raise ValueError("Wrong prediction root")
    for reverse in (False, True):
        for case, j in sequence(reverse):
            raw, note = from_disk(root, job, case, j, reverse)
            if reverse and raw != archive[case][str(j)]:
                raise ValueError("Changed inference records")
            archive[case][str(j)] = raw
            reports[case][int(reverse)].append(note)
    game.validate_runs(reports, archive, training)
    return archive, reports


def recode(ck, words, seen, parts):
    """Check that the prompts, including all 128 shifted flags, exactly reproduce."""
    codec, tokenizer = enc.common.encoder(ck)
    for case in p.CASES:
        for i, _, plan in enc.chunks(codec, tokenizer, words, seen, case, exhaustive=True):
            if plan != parts[case][0][i]["prefix"]["plan"]:
                raise ValueError("Different prompt, shifted readings or tokenization")


def record(root, ck, settings, *, verify, reserve=10):
    job, words, seen, training, dev = settings
    if any(f.is_symlink() or f.exists() != verify for f in (p.PICKS, game.TAPE)):
        raise ValueError("Record fresh submissions or verify existing ones")
    with league.lock(root, verify=True):
        raw, parts = collect(root, job, training)
    if verify:
        recode(ck, words, seen, parts)
    models = game.dev.deploy(dev)
    scores = game.decide(words, seen, raw, models)
    body = game.write(raw)
    if len(body) > game.LIMIT:
        raise ValueError("Unexpected archive size")
    if not verify:
        run.cache.budget(p.PICKS.parent, reserve, game.LIMIT + VOTE_BYTES)
        trial.search.src.write_once(game.TAPE, gzip.compress(body, compresslevel=3, mtime=0), False)
    pin = digest(game.TAPE)
    if game.read_archive(pin) != raw:
        raise ValueError("Different scores on disk")
    doc = dict(
        version="inspection-choices-1",
        **job,
        archive=pin,
        runs=parts,
        scores=game.TOTAL,
        inspections=len(p.CASES) * len(game.ROSTERS["tester"]) * game.D * p.EVAL,
        edits=len(p.CASES) * len(game.ROSTERS["designer"]) * p.EVAL,
        reader=game.source(),
        decisions=game.record(scores, seen),
    )
    packed = game.write(doc)
    if len(packed) > VOTE_BYTES:
        raise ValueError("Unexpected submission size")
    trial.search.src.write_once(p.PICKS, packed, verify)
    game.verify_picks(job["plan"], digest(p.PICKS))
    print(p.PICKS, digest(p.PICKS), doc["scores"], doc["inspections"], doc["edits"])


def check(plan, picks):
    panel, _, _ = game.verify_picks(plan, picks, rebuild=True)
    print(len(panel["drafts"]), "questions", picks)
