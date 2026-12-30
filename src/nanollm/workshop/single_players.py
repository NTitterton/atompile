"""Score all test chains twice by two causal implementations before reading any grades."""

from __future__ import annotations

import gzip
import time
from pathlib import Path

import torch

from atompile import single_choices as choices
from atompile.fetch import atomic_json, digest
from nanollm.posttrain import backbone
from nanollm.posttrain.encode import save
from nanollm.rival import league

from . import exchange_players as old
from . import single_audit as audit

r, api, fit = audit.run, audit.api, audit.fit
task, cache, blocks, enc = r.task, r.cache, r.blocks, r.enc
STAGES = ("first", "repeat")
PICKS = Path("reports/single-choices.json")
LOGITS = Path("reports/single-scores.json.gz")
MICRO = 8
LAST = 32
LIMIT = 24_000_000


def sealed(pin):
    if not pin or r.FIT.is_symlink() or digest(r.FIT) != pin:
        raise ValueError("Need the published fit first")
    cfg = enc.settings()
    note = fit.read(r.FIT)
    item = note["run"]
    if (
        note["version"] != "single-fit-audit-1"
        or item["version"] != "single-fit-1"
        or note["protocol"] != task.RULES
        or note["audit"] != digest(Path(audit.__file__))
        or note["tokens"] != digest(enc.TOKENS)
        or note["training"] != cfg["pins"][str(enc.TRAINING)]
        or note["inventory"] != cfg["pins"][str(enc.SPECS)]
        or item["source"] != r.source()
        or item["group"] != r.GROUP
        or item["micro"] != r.MICRO
        or set(item["seeds"]) != set(task.BRANCHES)
        or any(set(part) != set(map(str, r.SEEDS)) for part in item["seeds"].values())
        or any(note[k] != item[k] for k in ("protocol", "training", "tokens", "inventory"))
    ):
        raise ValueError("Unexpected training or token record")
    return note


def metadata(pin, training):
    return dict(
        version="single-choices-1",
        protocol=task.RULES,
        inventory=training["inventory"],
        tokens=training["tokens"],
        fit=pin,
        group=r.GROUP,
        native_first=MICRO,
        native_last=LAST,
        source={
            **r.source(),
            **{m.__name__: digest(Path(m.__file__)) for m in (audit, choices, old)},
            __name__: digest(Path(__file__)),
        },
    )


def adapters(folder, training):
    record = training["run"]
    if (
        any(child.is_symlink() for child in folder.iterdir())
        or fit.read(folder / "fit.json") != record
    ):
        raise ValueError("Unexpected models")
    for branch in task.BRANCHES:
        for seed in r.SEEDS:
            sub = folder / f"{branch}-{seed}"
            r.confirm(
                sub,
                record["seeds"][branch][str(seed)],
                seed,
                branch,
                training["training"],
                record["prefix"]["sha256"],
            )

    def load(player, branch, arm, seed):
        r.previous.reload_weights(player, folder / f"{branch}-{seed}" / (arm + ".safetensors"))

    return load


def full_ids(batch):
    """Rebuild all 136 positions on every independent sequence."""
    if batch.header.shape != (1, enc.HEADER) or batch.tails.shape != (
        len(batch.panel.labels),
        enc.TAIL,
    ):
        raise ValueError("Wrong independent inputs")
    return torch.cat([batch.header.expand(len(batch.tails), -1), batch.tails], dim=1)


@torch.no_grad()
def native(agent, states, check, role):
    parts = []
    for rows in states.split(LAST):
        check()
        parts.append(agent.original(rows.cuda(), r.READ[role]).cpu())
    return torch.cat(parts, dim=0)


@torch.no_grad()
def play(net, codec, batch, states, load, check):
    """Keep the unshared computation independent of the shared header and its KV arrays."""
    check(force=True)
    begin = time.monotonic()
    independent = cache.prefill(net, full_ids(batch), check, batch=MICRO)
    check(force=True)
    direct = enc.e.common.raw_digest(independent)
    duration = time.monotonic() - begin
    print("unshared", len(independent), direct, round(duration, 2), flush=True)
    bank = r.Bank.build(states, batch.panel, "cuda")
    torch.manual_seed(r.SEEDS[0])
    agent = r.model.Player(net, codec)
    scores = {way: {} for way in choices.WAYS}
    for key, size in choices.READS.items():
        check(force=True)
        if key in choices.ROLES:
            load(agent, *choices.ROLES[key])
        elif key not in ("base", "sectors"):
            raise ValueError("Unrecognized player")
        role = "design" if size == 2 else "tester"
        shared = r.score(agent, bank, check, role).cpu()
        unshared = native(agent, independent, check, role)
        for method, z in (("shared", shared), ("unshared", unshared)):
            choices.check(z.numpy(), len(batch.panel.labels), key)
            scores[method][key] = z.contiguous()
        print("scored", key, len(shared), round(time.monotonic() - begin, 2), flush=True)
    return scores, dict(
        native_sha256=direct,
        native_seconds=duration,
        seconds=time.monotonic() - begin,
        resources=blocks.stats(),
    )


def predict(output, phase, models, cache_dir, ck, pin, *, reserve):
    roots = (output, models, cache_dir)
    if (
        phase not in STAGES
        or any(p.is_symlink() for p in roots)
        or len({p.resolve() for p in roots}) != 3
    ):
        raise ValueError("Use separate folders for the pass, weights and activations")
    training = sealed(pin)
    info = metadata(pin, training)
    codec, _, batch = enc.checked(ck, "test", training["tokens"])
    with (
        league.lock(models, verify=True),
        league.lock(cache_dir, verify=True),
        league.lock(output, verify=False),
    ):
        if any(output.iterdir()):
            raise FileExistsError("Use a fresh output directory")
        cache.budget(output, reserve, 12_000_000)
        load = adapters(models, training)
        data, note = enc.read(cache_dir, batch.plan)
        with blocks.Guard(mib=fit.CAP_MIB, reserve=fit.RESERVE, local=False) as check:
            net = blocks.Weights(backbone.checkpoint("gpt-oss", ck))
            scores, summary = play(net, codec, batch, data, load, check)
        files = {}
        for method, values in scores.items():
            path = output / (method + ".safetensors")
            save(values, path)
            files[method] = digest(path)
        detail = dict(phase=phase, prefix=note, files=files, **summary)
        atomic_json(output / "run.json", dict(**info, run=detail))


def read_pass(folder, phase, info):
    expected = fit.read(enc.TOKENS)["test"]
    if folder.is_symlink() or phase not in STAGES:
        raise ValueError("Wrong inference directory")
    with league.lock(folder, verify=True):
        if any(p.is_symlink() for p in folder.iterdir()) or set(
            p.name for p in folder.iterdir()
        ) != {"run.json", *(s + ".safetensors" for s in choices.WAYS)}:
            raise ValueError("Different set of logit files")
        report = fit.read(folder / "run.json")
        note = report["run"]
        if (
            note["phase"] != phase
            or note["prefix"]["plan"] != expected
            or set(note["files"]) != set(choices.WAYS)
            or any(report[k] != v for k, v in info.items())
        ):
            raise ValueError("Unexpected inference inputs")
        values = {}
        for method in choices.WAYS:
            path = folder / (method + ".safetensors")
            if path.stat().st_size > 3_000_000 or digest(path) != note["files"][method]:
                raise ValueError("Mismatched saved logits")
            values[method] = choices.encode(
                {k: v.numpy() for k, v in fit.fit.reader(path).items()}, expected["distinct"]
            )
    return note, values


def repeated(runs):
    if set(runs) != set(STAGES):
        raise ValueError("Need two passes")
    first, repeat = (runs[k] for k in STAGES)
    if (
        first["phase"] != "first"
        or repeat["phase"] != "repeat"
        or first["native_sha256"] != repeat["native_sha256"]
        or any(
            first["prefix"][k] != repeat["prefix"][k] for k in ("sha256", "plan", "torch", "cuda")
        )
        or first["prefix"]["differences"] != repeat["prefix"]["differences"]
    ):
        raise ValueError("Different frozen activations")


def publish(folder, again, pin, *, reserve, verify):
    if (
        folder.resolve() == again.resolve()
        or PICKS.is_symlink()
        or LOGITS.is_symlink()
        or PICKS.exists() != verify
    ):
        raise ValueError("Check prediction paths")
    training = sealed(pin)
    info = metadata(pin, training)
    rows = [r for _, r in enc.e.g.read(training["inventory"])["test"]]
    first, raw = read_pass(folder, "first", info)
    second, repeat = read_pass(again, "repeat", info)
    runs = dict(first=first, repeat=second)
    repeated(runs)
    payload = api.canonical(raw)
    if len(payload) > LIMIT or payload != api.canonical(repeat):
        raise ValueError("Oversize results or different scores on repeat")
    decisions, _ = choices.compare(rows, raw)
    if not verify:
        cache.budget(LOGITS.parent, reserve, LIMIT + 4_000_000)
        if not LOGITS.exists():
            old.j.g.atomic(LOGITS, gzip.compress(payload, compresslevel=6, mtime=0))
    if api.canonical(old.read_raw(LOGITS)) != payload:
        raise ValueError("Logits differ from both passes")
    report = dict(**info, runs=runs, logits=digest(LOGITS), **decisions)
    league.ensure(PICKS, report, verify=verify)
    return digest(PICKS), report["readouts"]


def locked(pin):
    if not pin or PICKS.is_symlink() or digest(PICKS) != pin:
        raise ValueError("Need the published predictions")
    note = fit.read(PICKS)
    training = sealed(note["fit"])
    if digest(LOGITS) != note["logits"] or any(
        note[k] != v for k, v in metadata(note["fit"], training).items()
    ):
        raise ValueError("Different scores or program")
    repeated(note["runs"])
    cases = enc.e.g.read(training["inventory"])["test"]
    raw = old.read_raw(LOGITS)
    attacks = choices.verify([r for _, r in cases], raw, note)
    return note, raw, cases, attacks
