"""Submit original and corrected repair decisions on new words before measuring any edits."""

from __future__ import annotations

import gzip
import time
from pathlib import Path

import numpy as np
import torch

from atompile import neighbor_actions as moves
from atompile.fetch import atomic_json, digest
from nanollm.posttrain import backbone
from nanollm.posttrain.encode import save
from nanollm.rival import league

from . import blocks, cache
from . import launch_players as original
from . import neighbor_loss as audit
from . import neighbor_trials as trials

s = moves.panel
r, fit, enc = audit.run, audit.fit, audit.run.enc
search = trials.search
game = s.game
PICKS = s.PICKS
LOGITS = PICKS.with_name(PICKS.name + ".gz")
LIMIT = 40_000_000


def source():
    return {
        **r.source(),
        **enc.old.a.modules(
            moves,
            original,
            original.choices,
            original.choices.raw,
            moves.a,
            audit,
            audit.reference,
            audit.checks,
            trials,
        ),
        __name__: digest(Path(__file__)),
    }


def sealed(pin):
    cfg = s.settings()
    old = original.sealed(cfg["sources"][str(original.r.FIT)])
    if not pin or r.FIT.is_symlink() or digest(r.FIT) != pin:
        raise ValueError("Need the published corrected models")
    fitted = search.load(r.FIT)
    if (
        fitted["version"] != "neighbor-fit-1"
        or fitted["audit"] != digest(Path(audit.__file__))
        or fitted["checks_code"] != digest(Path(audit.checks.__file__))
        or fitted["reference_audit"] != digest(Path(audit.reference.__file__))
        or fitted["run"]["source"] != r.source()
        or fitted["rules"] != s.PIN
        or fitted["development"] != digest(s.DEV)
        or any(fitted[k] != old[k] for k in ("tokens", "plan", "training", "rows"))
        or any(
            fitted[k] != fitted["run"][k]
            for k in ("rules", "plan", "training", "tokens", "teacher", "prior", "development")
        )
        or fitted["run"]["prefix"] != old["run"]["prefix"]
        or fitted["run"]["prefix_plan"] != old["run"]["prefix_plan"]
        or fitted["run"]["base"] != old["run"]["base"]
        or any(fitted["checks"][str(seed)]["steps"] != 512 for seed in r.SEEDS)
        or set(fitted["run"]["seeds"]) != set(map(str, r.SEEDS))
    ):
        raise ValueError("Wrong adapter family or training receipt")
    return old, fitted


def observed(plan, pin):
    if digest(s.OUT["initial"]) != pin:
        raise ValueError("Changed observations")
    panel, doc, rows = trials.archive("initial", plan, None, "check")
    prompts = {name: s.prompts(panel, rows, name == "swapped") for name in moves.CASES}
    if doc["prompts"] != {k: game.stamp(v) for k, v in prompts.items()} or any(
        len(set(v)) != s.DRAWS for v in prompts.values()
    ):
        raise ValueError("Changed prompts or duplicated drafts")
    return panel["drafts"], doc, prompts


def metadata(plan, pin, fit_pin, words):
    return dict(
        version="neighbor-choices-1",
        rules=s.PIN,
        plan=plan,
        observed=pin,
        fit=fit_pin,
        reference=digest(original.r.FIT),
        development=digest(s.DEV),
        questions=s.DRAWS,
        words=game.stamp(words),
        source=source(),
    )


def check_context(context, model, texts, mode, doc):
    training = model["run"]["prefix_plan"]
    tokens = context["tokens"]
    previous = training["tokens"]
    if (
        mode not in moves.CASES
        or context["mode"] != mode
        or context["rules"] != s.PIN
        or context["plan"] != doc["plan"]
        or context["observations"] != doc["archive"]
        or context["source"] != source()
        or training["mode"] != "train"
        or any(
            context[k] != training[k]
            for k in ("revision", "tokenizer", "microbatch", "final_batch")
        )
        or any(
            tokens[k] != previous[k]
            for k in ("offsets", "suffix", "vocabulary", "width", "longest", "shortest")
        )
        or tokens["rows"] != s.DRAWS
        or tokens["unique"] != s.DRAWS
        or tokens["tokens"] != s.DRAWS * previous["longest"]
        or tokens["prompts"] != enc.old.a.stamp(texts)
        or game.stamp(texts) != doc["prompts"][mode]
    ):
        raise ValueError("Different batch, prompt or tokenizer")


def prepare(model, inputs, ck, mode, exhaustive=False):
    words, doc, prompts = inputs
    codec, tokenizer = enc.old.common.encoder(ck)
    batch = enc.old.tokenize(prompts[mode], codec, exhaustive=exhaustive)
    context = dict(
        mode=mode,
        revision=codec.revision,
        rules=s.PIN,
        plan=doc["plan"],
        observations=doc["archive"],
        tokens=batch.description,
        tokenizer=tokenizer,
        source=source(),
        microbatch=enc.old.MICRO,
        final_batch=enc.settings()["batch"],
    )
    if not np.array_equal(moves.legal(words), r.original.columns(words)) or batch.lengths.shape != (
        s.DRAWS,
        17,
    ):
        raise ValueError("Different queries")
    check_context(context, model, prompts[mode], mode, doc)
    return codec, batch, context


def loaders(paths, training):
    out = {}
    for kind, folder, note, study in zip(
        moves.FAMILIES, paths, training, (r.original, r), strict=True
    ):
        if (
            any(v.is_symlink() for v in folder.iterdir())
            or fit.read(folder / "fit.json") != note["run"]
        ):
            raise ValueError("Edited or mismatched fitted players")
        for seed in r.SEEDS:
            study.confirm(
                folder / str(seed),
                note["run"]["seeds"][str(seed)],
                seed,
                note["training"],
                note["run"]["prefix"]["sha256"],
            )
        out[kind] = enc.old.common.factors(folder, note["run"])
    return out


def evaluate(net, codec, states, check, load):
    """Use a common activation tensor for both families and the same batched frozen scores."""
    torch.manual_seed(r.SEEDS[0])
    player = r.Player(net, codec)
    outputs = {}
    for name in moves.RAW:
        check(force=True)
        if name != "base":
            family, role, seed = name.split("-")
            player.use(load[family](int(seed), role))
        z, _ = fit.score(net, player, states, check)
        if name != "base":
            z = z[:, 64:] if name in moves.TESTERS else z[:, :64]
        outputs[name] = z.contiguous().cpu()
        print("submitted", name, len(z), flush=True)
    moves.read({k: v.numpy() for k, v in outputs.items()}, len(states))
    return outputs


def predict(paths, output, ck, plan, pin, fit_pin, mode, *, guard=False, reserve=10):
    training = sealed(fit_pin)
    inputs = observed(plan, pin)
    expected = metadata(plan, pin, fit_pin, inputs[0])
    folders = (*paths, output)
    if (
        mode not in moves.CASES
        or len(paths) != 2
        or any(v.is_symlink() for v in folders)
        or any(
            a.resolve().is_relative_to(b.resolve())
            for i, a in enumerate(folders)
            for j, b in enumerate(folders)
            if i != j
        )
    ):
        raise ValueError("Separate model and output directories")
    with (
        league.lock(paths[0], verify=True),
        league.lock(paths[1], verify=True),
        league.lock(output, verify=False),
    ):
        if any(output.iterdir()):
            raise ValueError("Choose a fresh prediction folder")
        cache.budget(output, reserve, 8_000_000)
        load = loaders(paths, training)
        codec, batch, context = prepare(training[1], inputs, ck, mode)
        with blocks.Guard(mib=fit.CAP_MIB, reserve=fit.RESERVE, local=guard) as check:
            net = blocks.Weights(backbone.checkpoint("gpt-oss", ck))
            start = time.monotonic()
            states, info = enc.old.common.features(net, batch, context, check)
            data = evaluate(net, codec, states, check, load)
            elapsed = time.monotonic() - start
            usage = blocks.stats()
        file = output / "scores.safetensors"
        save(data, file)
        atomic_json(
            output / "run.json",
            dict(
                **expected,
                mode=mode,
                prefix=info,
                scores=digest(file),
                seconds=elapsed,
                resources=usage,
            ),
        )


def references():
    _, _, table, _, _ = s.replay()
    return search.load(s.DEV), table


def pack(roots, ck, plan, pin, fit_pin, *, verify=False, reserve=10):
    if (
        len(roots) != 2
        or roots[0].resolve() == roots[1].resolve()
        or any(p.is_symlink() for p in roots)
        or any(p.is_symlink() or p.exists() != verify for p in (PICKS, LOGITS))
    ):
        raise ValueError("Need two complete independent passes")
    _, model = sealed(fit_pin)
    inputs = observed(plan, pin)
    words, _, prompts = inputs
    expected = metadata(plan, pin, fit_pin, words)
    results = {}
    runs = {}
    for mode in moves.CASES:
        _, _, context = prepare(model, inputs, ck, mode, exhaustive=True)
        job = dict(**expected, mode=mode)
        pair = [original.previous(root / mode, job, context) for root in roots]
        results[mode] = original.match(*pair)
        runs[mode] = [p[0] for p in pair]
    estimate, table = references()
    picks, _ = moves.propose(words, estimate, table, results)
    body = search.encode(results)
    if len(body) > LIMIT:
        raise ValueError("Oversized prediction record")
    cache.budget(LOGITS.parent, reserve, 2 * LIMIT)
    if not verify:
        search.src.write_once(LOGITS, gzip.compress(body, mtime=0), False)
    if search.encode(search.raw(LOGITS, LIMIT)) != body:
        raise ValueError("Different submitted predictions")
    doc = dict(
        **expected,
        prompts=prompts,
        picks=picks,
        runs=runs,
        payload=game.stamp(results),
        logits=digest(LOGITS),
    )
    moves.verify(doc, words, estimate, table, results)
    search.src.write_once(PICKS, search.encode(doc), verify)
    print(PICKS, digest(PICKS), doc["questions"], picks["logits"], flush=True)


def locked(pin):
    if PICKS.is_symlink() or digest(PICKS) != pin:
        raise ValueError("Need the published choices")
    note = search.load(PICKS)
    _, model = sealed(note["fit"])
    words, observations, prompts = observed(note["plan"], note["observed"])
    expected = metadata(note["plan"], note["observed"], note["fit"], words)
    if (
        any(note[k] != v for k, v in expected.items())
        or note["prompts"] != prompts
        or note["logits"] != digest(LOGITS)
        or set(note["runs"]) != set(moves.CASES)
    ):
        raise ValueError("Different proposals or submissions")
    seen = set()
    for mode, pair in note["runs"].items():
        if (
            len(pair) != 2
            or any(
                row["mode"] != mode or any(row[k] != v for k, v in expected.items()) for row in pair
            )
            or pair[0]["prefix"]["plan"] != pair[1]["prefix"]["plan"]
            or pair[0]["prefix"]["sha256"] != pair[1]["prefix"]["sha256"]
        ):
            raise ValueError("Mismatched prediction passes")
        seen.add(pair[0]["prefix"]["sha256"])
        check_context(pair[0]["prefix"]["plan"], model, prompts[mode], mode, observations)
    if len(seen) != 2:
        raise ValueError("Unchanged hidden states after swapping feedback")
    data = search.raw(LOGITS, LIMIT)
    logp = moves.verify(note, words, *references(), data)
    return note, words, logp
