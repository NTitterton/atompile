"""Force the fixed-opponent player to use the exact inputs of Protected Starts."""

from __future__ import annotations

import gzip
import time
from pathlib import Path

import numpy as np
import torch

from atompile.fetch import atomic_json, digest
from nanollm.posttrain.encode import save
from nanollm.rival import league

from . import blocks, cache
from . import one_challenge as job
from . import protected_players as original

rules = job.rules
d = rules.play
p, g = rules.p, rules.g
r = job.r
pin = original.pin
enc = original.enc
s = original.s
KEYS = tuple(d.key("observed", i) for i in range(d.CHUNKS))
LIMIT = 15_000_000


def source():
    return {**original.a.modules(rules, job, original), __name__: digest(Path(__file__))}


def sealed(fixed):
    if not fixed:
        raise ValueError("Need the fixed training run")
    pin(rules.FIT, fixed)
    rules.settings()
    model = s.load(rules.FIT)
    if (
        model["version"] != "one-challenge-fit-1"
        or model["study"] != rules.PIN
        or model["original"] != digest(p.FIT)
        or model["recipe"]["source"][job.__name__] != digest(Path(job.__file__))
        or any(model["checks"][str(seed)]["steps"] != 192 for seed in rules.SEEDS)
        or any(not model["run"]["seeds"][str(seed)]["control_equal"] for seed in rules.SEEDS)
    ):
        raise ValueError("Changed supervision or schedule")
    return model


def prepare(args):
    fit = rules.settings()["sources"][str(p.FIT)]
    model = sealed(args.fixed)
    panel, initial, ballot = original.checked(args.plan, args.observed, fit, args.primary)
    raw = s.raw(d.TAPE, d.LIMIT)
    contexts = {name: ballot["runs"][0][name]["prefix"] for name in KEYS}
    identity = dict(
        version="one-challenge-choices-1",
        study=rules.PIN,
        fit=args.fixed,
        plan=args.plan,
        observed=args.observed,
        primary=args.primary,
        source=source(),
        order=list(KEYS),
        population=p.N,
    )
    state = dict(
        panel=panel, initial=initial, ballot=ballot, raw=raw, contexts=contexts, identity=identity
    )
    return model, state


def extract(values, n=d.WIDTH):
    if not 1 <= n <= d.WIDTH or set(values) != {"base", *map(str, rules.SEEDS)}:
        raise ValueError("Require the three fixed continuations and original scores")
    return {
        k: d.m.old.raw.values("base" if k == "base" else "league-" + k, v, n)
        for k, v in values.items()
    }


def one_pass(index, sub, codec, tokenizer, words, training, states, net, check, folder):
    name = KEYS[index]
    expected = states["contexts"][name]
    inputs = expected["plan"]
    texts = words[d.window(index)]
    batch, ctx = original.inputs(codec, tokenizer, inputs["part"], texts, training, exhaustive=True)
    if ctx != inputs:
        raise ValueError("Different tokenization, source or gear inputs")
    start = time.monotonic()
    hidden, note = enc.old.common.features(net, batch, ctx, check)
    if any(note[k] != expected[k] for k in ("torch", "cuda", "sha256", "plan")):
        raise ValueError("Different frozen observations")
    torch.manual_seed(r.SEEDS[0])
    player = r.Player(net, codec)
    result = {}
    for k in ("base", *map(str, r.SEEDS)):
        check(force=True)
        if k != "base":
            r.reload_weights(player, folder / k / "fixed.safetensors")
        z, _ = r.fit.score(net, player, hidden, check)
        result[k] = (z if k == "base" else z[:, :64]).contiguous().cpu()
    elapsed = time.monotonic() - start
    sub.mkdir(mode=0o700)
    file = sub / "scores.safetensors"
    save(result, file)
    return dict(
        group=name,
        transaction=g.stamp(states["identity"]),
        prefix=note,
        scores=digest(file),
        raw=g.stamp({k: v.tolist() for k, v in result.items()}),
        seconds=elapsed,
        resources=blocks.stats(),
    )


def predict(args, model, state):
    paths = args.models, args.output
    if any(
        x.is_symlink() or x.resolve().is_relative_to(y.resolve()) for x, y in (paths, paths[::-1])
    ):
        raise ValueError("Store predictions separately")
    texts = d.panel.prompts(state["panel"], state["initial"])
    with league.lock(args.models, verify=True), league.lock(args.output, verify=False):
        if any(args.output.iterdir()) or job.files(args.models, model["recipe"]) != model["run"]:
            raise ValueError("Check fixed models and output path")
        cache.budget(args.output, args.reserve_gb, 6_000_000)
        codec, tokenizer = enc.old.common.encoder(args.checkpoints)
        training = s.load(p.FIT)
        with blocks.Guard(
            mib=r.fit.CAP_MIB, reserve=r.fit.RESERVE, local=args.guard_service
        ) as check:
            net = blocks.Weights(r.backbone.checkpoint("gpt-oss", args.checkpoints))
            for index, i in enumerate(range(d.CHUNKS)[:: -1 if args.reverse else 1]):
                sub = args.output / KEYS[i]
                row = one_pass(
                    i, sub, codec, tokenizer, texts, training, state, net, check, args.models
                )
                atomic_json(sub / "run.json", dict(**row, index=index))
                print(KEYS[i], index, row["seconds"], row["raw"], flush=True)


def decisions(state, runs, raw):
    if len(runs) != 2 or any(set(row) != set(KEYS) for row in (*runs, raw)):
        raise ValueError("Missing submission groups")
    panel = state["panel"]
    learned = state["ballot"]
    stats = p.Statistics.unpack(p.audit(job.earlier.DEV_PIN)[1]["estimates"])
    values, _ = d.estimates(panel, state["initial"], stats)
    if learned["priors"]["observed"] != g.stamp(
        {k: x.tolist() for k, x in values["observed"].items()}
    ):
        raise ValueError("Different initial prior")
    prior = values["observed"]["prior"]
    choices = []
    for i, name in enumerate(KEYS):
        for j, run in enumerate(runs):
            row = run[name]
            if (
                row["transaction"] != g.stamp(state["identity"])
                or row["index"] != (d.CHUNKS - 1 - i if j else i)
                or row["group"] != name
                or row["raw"] != g.stamp(raw[name])
                or any(
                    row["prefix"][k] != state["contexts"][name][k]
                    for k in ("torch", "cuda", "sha256", "plan")
                )
            ):
                raise ValueError("Replay differs in input values or order")
        actual = extract(raw[name])
        expected = d.unpack(state["raw"][name])["base"]
        if not np.array_equal(actual["base"], expected):
            raise ValueError("Frozen predictions did not repeat")
        sl = d.window(i)
        choices.extend(
            rules.ensemble(
                panel["drafts"][sl], expected, {j: actual[str(j)] for j in rules.SEEDS}, prior[sl]
            )
        )
    if len(choices) != p.N:
        raise ValueError("Wrong number of choices")
    return dict(
        **state["identity"],
        runs=runs,
        choices=choices,
        logits=digest(rules.TAPE),
        changes={
            k: sum(i != j for i, j in zip(choices, learned["actions"]["observed"][k], strict=True))
            for k in ("league", "uniform", "prior")
        },
    )


def collect(folders, state):
    runs = [{}, {}]
    raw = {}
    if any(
        x.is_symlink()
        or x.resolve().is_relative_to(y.resolve())
        or {k.name for k in x.iterdir()} != set(KEYS)
        for x, y in (folders, folders[::-1])
    ):
        raise ValueError("Independent complete replays required")
    for i, name in enumerate(KEYS):
        pair = []
        for j, folder in enumerate(folders):
            row = state["contexts"][name]
            expected = dict(
                group=name,
                index=d.CHUNKS - 1 - i if j else i,
                transaction=g.stamp(state["identity"]),
            )
            recorded, values = original.original.previous(folder / name, expected, row["plan"])
            runs[j][name] = recorded
            pair.append((recorded, values))
        raw[name] = original.original.match(*pair)
    return runs, raw


def pack(args, state):
    verify = args.mode == "verify"
    if any(f.exists() != verify or f.is_symlink() for f in (rules.PICKS, rules.TAPE)):
        raise ValueError("Write an empty record or verify a pair")
    runs, raw = collect((args.output, args.repeat), state)
    if not verify:
        payload = s.encode(raw)
        if len(payload) > LIMIT:
            raise ValueError("Oversized prediction file")
        cache.budget(rules.TAPE.parent, args.reserve_gb, 2 * LIMIT)
        s.src.write_once(rules.TAPE, gzip.compress(payload, mtime=0), False)
    if s.raw(rules.TAPE, LIMIT) != raw:
        raise ValueError("Different raw logits")
    result = decisions(state, runs, raw)
    s.src.write_once(rules.PICKS, s.encode(result), verify)
    return pin(rules.PICKS)


def submitted(state, stamp):
    if not stamp:
        raise ValueError("Need the fixed submission before scoring")
    pin(rules.PICKS, stamp)
    doc = s.load(rules.PICKS)
    pin(rules.TAPE, doc["logits"])
    expected = decisions(state, doc["runs"], s.raw(rules.TAPE, LIMIT))
    if g.stamp(expected) != stamp:
        raise ValueError("Changed proposal or prior")
    return doc


def grade(args, state, results):
    verify = args.mode == "regrade"
    if rules.OUT.is_symlink() or rules.OUT.exists() != verify or not args.score:
        raise ValueError("Provide the primary results, then write once or verify")
    pin(p.REPORT, args.score)
    reference = s.load(p.REPORT)
    if any(
        reference[k] != v
        for k, v in dict(
            study=p.PIN,
            plan=args.plan,
            picks=args.primary,
            observed=args.observed,
            alternatives_report=digest(p.ALTS),
        ).items()
    ):
        raise ValueError("Unexpected primary trial")
    panel, _, rows = original.trials.archive("alternatives", args.plan, args.primary, "check")
    if panel != state["panel"]:
        raise ValueError("Different drawings")
    observed = state["ballot"]["actions"]["observed"]
    choices = dict(fixed=results["choices"], league=observed["league"], uniform=observed["uniform"])
    probabilities = np.vstack([rules.distribution(state["raw"][name]) for name in KEYS])
    doc = rules.summary(state["initial"], rows, choices, probabilities)
    if any(
        doc["policies"][k] != reference["methods"]["observed"][k] for k in ("league", "uniform")
    ):
        raise ValueError("Regraded benchmarks disagree")
    result = dict(
        **doc, primary=args.score, observed=args.observed, fixed=args.picks, code=source()
    )
    s.src.write_once(rules.OUT, s.encode(result), verify)
    print(rules.OUT, digest(rules.OUT), doc["contrasts"], flush=True)


def main(args):
    model, state = prepare(args)
    if args.mode == "predict":
        predict(args, model, state)
        return
    checksum = pack(args, state) if args.mode in ("record", "verify") else args.picks
    doc = submitted(state, checksum)
    print(rules.PICKS, checksum, doc["changes"], flush=True)
    if args.mode in ("grade", "regrade"):
        grade(args, state, doc)
