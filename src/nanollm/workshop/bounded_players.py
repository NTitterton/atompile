"""Compare existing and bounded adapters on exactly the same unseen endpoint states."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

from atompile import bounded_choices as choices
from atompile.fetch import atomic_json, digest
from nanollm.posttrain import backbone
from nanollm.posttrain.encode import save
from nanollm.rival import league

from . import bounded_fit as b
from . import bounded_inputs as tokens

p, r, w = b.original, b.r, tokens.w
api, fit, cache, blocks = w.t, b.fit, b.cache, r.blocks
PICKS = Path("reports/bounded-choices.json")
LOGITS = Path("reports/bounded-scores.json.gz")
STAGES, LIMIT = p.STAGES, p.LIMIT


def sealed(pin):
    if b.FIT.is_symlink() or digest(b.FIT) != pin:
        raise ValueError("Expected confirmed training receipt")
    report = fit.read(b.FIT)
    ref = b.reference()
    run = report["run"]
    if (
        report["version"] != "bounded-fit-audit-1"
        or report["protocol"] != w.a.RULES
        or report["audit"] != digest(Path(b.__file__))
        or run["source"] != b.source()
        or run["version"] != "bounded-fit-1"
        or run["original"] != digest(r.FIT)
        or set(run["seeds"]) != {b.BRANCH}
        or set(run["seeds"][b.BRANCH]) != set(map(str, r.SEEDS))
        or any(
            run[k] != ref["run"][k]
            for k in ("training", "tokens", "inventory", "prefix", "base", "group", "micro")
        )
        or any(report[k] != run[k] for k in ("protocol", "training", "inventory", "tokens"))
    ):
        raise ValueError("Unmatched models")
    return ref, report


def metadata(plan, dictionary, pin):
    if (
        tokens.TOKENS.is_symlink()
        or digest(tokens.TOKENS) != dictionary
        or fit.read(tokens.TOKENS)["inventory"] != plan
        or digest(w.PLAN) != plan
    ):
        raise ValueError("Incompatible token admission")
    return dict(
        version="bounded-choices-3",
        protocol=w.a.RULES,
        plan=plan,
        dictionary=dictionary,
        fit=pin,
        previous=digest(r.FIT),
        shared_first=r.enc.GROUP,
        shared_last=r.GROUP,
        native_first=p.MICRO,
        native_last=p.LAST,
        source={
            **b.source(),
            **{m.__name__: digest(Path(m.__file__)) for m in (choices, tokens, p.choices)},
            __name__: digest(Path(__file__)),
        },
    )


def load_both(original, models, ref, new):
    old = p.adapters(original, ref)
    record = new["run"]
    if any(f.is_symlink() for f in models.iterdir()) or fit.read(models / "fit.json") != record:
        raise ValueError("Wrong bounded model run")
    for seed in r.SEEDS:
        folder = models / f"{b.BRANCH}-{seed}"
        b.confirm(
            folder, record["seeds"][b.BRANCH][str(seed)], seed, record, record["prefix"]["sha256"]
        )

    def load(player, branch, arm, seed):
        # Reuse the exact execution and batch schedule. No isolated weights enter this game.
        if branch == "guided":
            old(player, branch, arm, seed)
        elif branch == "isolated" and arm in r.ARMS and seed in r.SEEDS:
            r.previous.reload_weights(
                player, models / f"{b.BRANCH}-{seed}" / (arm + ".safetensors")
            )
        else:
            raise ValueError("Unexpected scoring slot")

    return load


def predict(root, phase, original, models, ck, plan, dictionary, pin, *, reserve):
    output = root / phase
    folders = (original, models, root, output)
    if (
        phase not in STAGES
        or any(f.is_symlink() for f in folders)
        or len({f.resolve() for f in folders}) != 4
    ):
        raise ValueError("Use separate inference folders")
    ref, new = sealed(pin)
    info = metadata(plan, dictionary, pin)
    codec, _, batch = tokens.checked(ck, plan, dictionary)
    with (
        league.lock(original, verify=True),
        league.lock(models, verify=True),
        league.lock(output, verify=False),
    ):
        if any(output.iterdir()):
            raise FileExistsError("Use an empty directory")
        cache.budget(output, reserve, 10_000_000)
        load = load_both(original, models, ref, new)
        with blocks.Guard(mib=fit.CAP_MIB, reserve=fit.RESERVE, local=False) as check:
            net = blocks.Weights(backbone.checkpoint("gpt-oss", ck))
            states, note = r.enc.extract(net, batch, check)
            scores, summary = p.play(net, codec, batch, states, load, check)
        files = {}
        for method, values in scores.items():
            path = output / (method + ".safetensors")
            save({choices.translate(k): v for k, v in values.items()}, path)
            files[method] = digest(path)
        detail = dict(phase=phase, prefix=note, files=files, **summary)
        atomic_json(output / "run.json", dict(**info, run=detail))


def read_pass(folder, phase, info):
    expected = fit.read(tokens.TOKENS)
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


def publish(root, plan, dictionary, pin, *, reserve, verify):
    if root.is_symlink() or any(f.is_symlink() or f.exists() != verify for f in (PICKS, LOGITS)):
        raise ValueError("Unexpected output paths")
    sealed(pin)
    info = metadata(plan, dictionary, pin)
    rows, _ = tokens.resolve(plan)
    first, raw = read_pass(root / "first", "first", info)
    second, repeat = read_pass(root / "repeat", "repeat", info)
    runs = dict(first=first, repeat=second)
    p.repeated(runs)
    payload = api.canonical(raw)
    if len(payload) > LIMIT or payload != api.canonical(repeat):
        raise ValueError("Oversize payload or different scores on repeat")
    decision, _ = choices.compare(rows, raw)
    if not verify:
        cache.budget(LOGITS.parent, reserve, LIMIT + 1_000_000)
    w.storage.write_once(LOGITS, gzip.compress(payload, compresslevel=6, mtime=0), verify)
    report = dict(**info, runs=runs, logits=digest(LOGITS), **decision)
    w.storage.write_once(PICKS, api.canonical(report), verify)
    return digest(PICKS), report["readouts"]


def locked(pin):
    if PICKS.is_symlink() or digest(PICKS) != pin:
        raise ValueError("Use the published decisions")
    record = fit.read(PICKS)
    sealed(record["fit"])
    info = metadata(record["plan"], record["dictionary"], record["fit"])
    if (
        any(record[k] != v for k, v in info.items())
        or LOGITS.is_symlink()
        or digest(LOGITS) != record["logits"]
    ):
        raise ValueError("Different choices or inference code")
    p.repeated(record["runs"])
    rows, _ = tokens.resolve(record["plan"])
    with gzip.open(LOGITS, "rb") as f:
        payload = f.read(LIMIT + 1)
    if len(payload) > LIMIT:
        raise ValueError("Oversize logits")
    raw = json.loads(payload)
    if api.canonical(raw) != payload:
        raise ValueError("Unexpected encoding")
    attacks = choices.verify(rows, raw, record)
    return record, rows, raw, attacks
