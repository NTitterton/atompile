"""Make paired predictions on the locked panel before seeing any attempted repair."""

from __future__ import annotations

import gzip
import time
from pathlib import Path

from atompile import protected_choices as d
from atompile.fetch import atomic_json, digest
from nanollm.posttrain import backbone
from nanollm.posttrain.encode import save
from nanollm.rival import league

from . import blocks, cache
from . import protected_fit as audit
from . import protected_trials as trials
from . import repair_order as ref

p, g = d.p, d.g
s = trials.search
r, fit, enc = ref.r, ref.fit, ref.enc
pin = ref.t.pin
original = ref.old.original
order = d.order
a = ref.a


def source():
    return {
        **ref.source(),
        **a.modules(ref, audit, trials, d, p, d.panel),
        __name__: digest(Path(__file__)),
    }


def sealed(fit_pin):
    if not fit_pin:
        raise ValueError("Need the published audit of the protected players")
    pin(p.FIT, fit_pin)
    _, earlier = ref.sealed()
    p.settings()
    current = s.load(p.FIT)
    data = current["run"]
    if (
        current["version"] != "protected-fit-1"
        or current["study"] != p.PIN
        or current["development"] != audit.DEV_PIN
        or current["previous_fit"] != digest(r.FIT)
        or current["audit"] != digest(Path(audit.__file__))
        or data["source"] != {**r.source(), **a.modules(audit, p)}
        or any(
            data[k] != current[k]
            for k in ("rules", "training", "development", "teacher", "tokens", "plan", "prior")
        )
        or data["score"] != current["payoff"]
        or current["rows"] != p.TRAIN
        or set(data["seeds"]) != set(map(str, order.SEEDS))
        or any(current["checks"][str(j)]["steps"] != 512 for j in order.SEEDS)
    ):
        raise ValueError("Different protected policies or game")
    audit.matched(data, earlier["run"])
    return earlier, current


def transaction(plan_pin, observed, fit_pin):
    if not observed or not plan_pin or not fit_pin:
        raise ValueError("Require a committed drawing list, starting reports and fit")
    pin(p.INIT, observed)
    plan, note, rows = trials.archive("initial", plan_pin, None, "check")
    doc, dev = p.audit(audit.DEV_PIN)
    identity = dict(
        version="protected-choices-1",
        rules=p.PIN,
        plan=plan_pin,
        observed=observed,
        fit=fit_pin,
        reference=digest(r.FIT),
        training=audit.DEV_PIN,
        prompts=note["prompts"],
        encoder=source(),
        transition_data=doc["payload"],
        population=p.N,
        matrix="binary32 little endian, row-major, lowercase hex",
    )
    return identity, plan, rows, p.Statistics.unpack(dev["estimates"])


def requests(plan, initial):
    return {arm: d.panel.prompts(plan, initial, arm == "shifted") for arm in d.CASES}


def chunk(identity, arm, i):
    return dict(
        version="protected-logits-1",
        transaction=g.stamp(identity),
        arm=arm,
        group=d.key(arm, i),
        start=d.window(i).start,
        count=d.WIDTH,
    )


def loaders(paths, studies):
    loads = {}
    for label, folder, study in zip(("old", "new"), paths, studies, strict=True):
        if (
            folder.is_symlink()
            or any(item.is_symlink() for item in folder.iterdir())
            or fit.read(folder / "fit.json") != study["run"]
        ):
            raise ValueError("Different training weights")
        for seed in order.SEEDS:
            r.confirm(
                folder / str(seed),
                study["run"]["seeds"][str(seed)],
                seed,
                study["training"],
                study["run"]["prefix"]["sha256"],
            )
        loads[label] = enc.old.common.factors(folder, study["run"])
    return loads


def context_ok(ctx, part, texts, training):
    original = training["run"]["prefix_plan"]
    earlier = original["tokens"]
    actual = ctx["tokens"]
    if (
        ctx["mode"] != "protected-starts"
        or ctx["study"] != p.PIN
        or ctx["part"] != part
        or ctx["source"] != source()
        or ctx["prompts"] != g.stamp(texts)
        or actual["prompts"] != a.stamp(texts)
        or len(texts) != d.WIDTH
        or len(set(texts)) != d.WIDTH
        or actual["unique"] != d.WIDTH
        or actual["rows"] != d.WIDTH
        or any(
            ctx[k] != original[k] for k in ("revision", "tokenizer", "microbatch", "final_batch")
        )
        or any(
            actual[k] != earlier[k]
            for k in ("vocabulary", "longest", "shortest", "width", "offsets", "suffix")
        )
        or actual["tokens"] != d.WIDTH * earlier["longest"]
        or ctx["final_batch"] != p.GROUP
        or actual["bytes"] != d.WIDTH * enc.old.WIDTH * enc.old.prefix.DEPTH * 2
    ):
        raise ValueError("Changed training tokenizer, vocabulary, prompts or row order")


def inputs(codec, tokenizer, part, texts, training, *, exhaustive=False):
    batch = enc.old.tokenize(texts, codec, exhaustive=exhaustive)
    ctx = dict(
        mode="protected-starts",
        study=p.PIN,
        part=part,
        prompts=g.stamp(texts),
        tokens=batch.description,
        revision=codec.revision,
        tokenizer=tokenizer,
        source=source(),
        microbatch=enc.old.MICRO,
        final_batch=enc.settings()["batch"],
    )
    context_ok(ctx, part, texts, training)
    return batch, ctx


def save_part(folder, idx, part, ctx, load, net, codec, batch, check):
    start = time.monotonic()
    states, info = enc.old.common.features(net, batch, ctx, check)
    outputs = ref.evaluate(net, codec, states, check, load, d.WIDTH)
    record = d.pack({k: v.numpy() for k, v in outputs.items()})
    elapsed = time.monotonic() - start
    out = folder / part["group"]
    out.mkdir(mode=0o700)
    dest = out / "scores.safetensors"
    save(outputs, dest)
    atomic_json(
        out / "run.json",
        dict(
            **part,
            index=idx,
            prefix=info,
            source=source(),
            scores=digest(dest),
            raw=g.stamp(record),
            seconds=elapsed,
            resources=blocks.stats(),
        ),
    )
    print("Finished", part["group"], idx, elapsed, flush=True)


def sequence(reverse):
    return tuple(
        (arm, i) for arm in (d.CASES[::-1] if reverse else d.CASES) for i in range(d.CHUNKS)
    )


def predict(args, models, identity, texts):
    paths = (args.reference, args.models)
    folders = (*paths, args.output)
    if any(v.is_symlink() for v in folders) or any(
        a.resolve().is_relative_to(b.resolve())
        for i, a in enumerate(folders)
        for j, b in enumerate(folders)
        if i != j
    ):
        raise ValueError("Separate inputs and outputs")
    with (
        league.lock(paths[0], verify=True),
        league.lock(paths[1], verify=True),
        league.lock(args.output, verify=False),
    ):
        if any(args.output.iterdir()):
            raise ValueError("Choose a fresh prediction folder")
        cache.budget(args.output, args.reserve_gb, 25_000_000)
        load = loaders(paths, models)
        codec, tokenizer = enc.old.common.encoder(args.checkpoints)
        with blocks.Guard(mib=fit.CAP_MIB, reserve=fit.RESERVE, local=args.guard_service) as check:
            net = blocks.Weights(backbone.checkpoint("gpt-oss", args.checkpoints))
            for idx, (arm, i) in enumerate(sequence(args.reverse)):
                part = chunk(identity, arm, i)
                batch, ctx = inputs(codec, tokenizer, part, texts[arm][d.window(i)], models[1])
                cache.budget(args.output, args.reserve_gb, 3_000_000)
                save_part(args.output, idx, part, ctx, load, net, codec, batch, check)


def validate_runs(runs, identity, texts, training, raw):
    if len(runs) != 2 or any(set(records) != set(raw) for records in runs):
        raise ValueError("Missing paired passes")
    for arm, i in d.KEYS:
        part = chunk(identity, arm, i)
        label = part["group"]
        code = g.stamp(raw[label])
        first, second = [records[label] for records in runs]
        if first["prefix"]["sha256"] != second["prefix"]["sha256"]:
            raise ValueError("Disagreement in frozen predictions")
        for j, row in enumerate((first, second)):
            if (
                any(row[k] != v for k, v in part.items())
                or row["index"] != sequence(bool(j)).index((arm, i))
                or row["raw"] != code
                or row["source"] != source()
                or any(row["prefix"][k] != training["run"]["prefix"][k] for k in ("torch", "cuda"))
            ):
                raise ValueError("Mismatched output, scoring code or order")
            context_ok(row["prefix"]["plan"], part, texts[arm][d.window(i)], training)


def collect(roots, identity, contexts):
    expected = {d.key(k, j) for k, j in d.KEYS}
    if (
        any(k.is_symlink() for k in roots)
        or any(u.resolve().is_relative_to(v.resolve()) for u, v in (roots, roots[::-1]))
        or any({v.name for v in folder.iterdir()} != expected for folder in roots)
    ):
        raise ValueError("Use two complete passes stored separately")
    runs = [{}, {}]
    raw = {}
    for k, i in d.KEYS:
        part = chunk(identity, k, i)
        label = part["group"]
        pair = []
        for j, root in enumerate(roots):
            match = dict(**part, source=source(), index=sequence(bool(j)).index((k, i)))
            row, values = original.previous(root / label, match, contexts[label])
            runs[j][label] = row
            pair.append((row, values))
        raw[label] = d.pack(original.match(*pair))
    return runs, raw


def checked(plan, observed, fit_pin, picks):
    if not picks:
        raise ValueError("Need the published predictions")
    pin(p.PICKS, picks)
    models = sealed(fit_pin)
    identity, panel, initial, stats = transaction(plan, observed, fit_pin)
    doc = s.load(p.PICKS)
    pin(d.TAPE, doc["logits"])
    raw = s.raw(d.TAPE, d.LIMIT)
    validate_runs(doc["runs"], identity, requests(panel, initial), models[1], raw)
    result = d.decode(panel, initial, stats, raw)
    if (
        s.encode(dict(**identity, **result, runs=doc["runs"], logits=digest(d.TAPE)))
        != p.PICKS.read_bytes()
    ):
        raise ValueError("Actions or receipts do not match raw scores")
    return panel, initial, doc


def contexts(ck, identity, texts, training):
    codec, tokenizer = enc.old.common.encoder(ck)
    jobs = {}
    for k, i in d.KEYS:
        part = chunk(identity, k, i)
        _, ctx = inputs(codec, tokenizer, part, texts[k][d.window(i)], training, exhaustive=True)
        jobs[part["group"]] = ctx
        print("tokens", part["group"], ctx["tokens"]["rows"], g.stamp(ctx), flush=True)
    return jobs


def pack(args, meta, models, jobs, texts):
    verify = args.mode == "verify"
    if any(path.is_symlink() or path.exists() != verify for path in (p.PICKS, d.TAPE)):
        raise ValueError("Record to an empty location or verify the existing report")
    identity, panel, initial, stats = meta
    runs, raw = collect((args.output, args.repeat), identity, jobs)
    validate_runs(runs, identity, texts, models[1], raw)
    summary = d.decode(panel, initial, stats, raw)
    payload = s.encode(raw)
    if len(payload) > d.LIMIT:
        raise ValueError("Oversized paired scores")
    cache.budget(d.TAPE.parent, args.reserve_gb, 2 * d.LIMIT)
    if not verify:
        s.src.write_once(d.TAPE, gzip.compress(payload, mtime=0), False)
    if s.raw(d.TAPE, d.LIMIT) != raw:
        raise ValueError("Different archived logits")
    result = dict(**identity, **summary, runs=runs, logits=pin(d.TAPE))
    if len(s.encode(result)) > s.LIMIT:
        raise ValueError("Oversized prediction record")
    s.src.write_once(p.PICKS, s.encode(result), verify)
    return pin(p.PICKS)


def play(args):
    checksum = args.picks
    if args.mode != "check":
        models = sealed(args.fit)
        meta = transaction(args.plan, args.observed, args.fit)
        identity, panel, initial, _ = meta
        texts = requests(panel, initial)
        if args.mode == "predict":
            predict(args, models, identity, texts)
            return
        jobs = contexts(args.checkpoints, identity, texts, models[1])
        if args.mode == "tokens":
            return
        checksum = pack(args, meta, models, jobs, texts)
    _, _, doc = checked(args.plan, args.observed, args.fit, checksum)
    print(
        p.PICKS,
        checksum,
        doc["population"],
        doc["logits_per_pass"],
        doc["shifts"]["swap_both"],
        flush=True,
    )
