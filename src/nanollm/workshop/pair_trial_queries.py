"""Seventeen causal queries with one 27-code response slot per start tooth."""

from __future__ import annotations

from pathlib import Path

from atompile.fetch import atomic_json, digest

from . import pair_trial_inputs as data
from . import pattern_prefix as enc

g, b = data.g, data.b
TOKENS = Path("reports/pair-trial-tokens.json")


def prompts(part):
    probes = data.feedback(part)
    blocked = b.t.excluded()
    return [
        g.prompt(req, p, g.guess(p, blocked)[0])
        for req, p in zip(data.h.REQUESTS[part], probes, strict=True)
    ]


def vocabulary(codec):
    tokens = [codec.single(word) for word in g.WORDS]
    if len(tokens) != 35 or len(set(tokens)) != 35:
        raise ValueError("Unexpected pair trial vocabulary")
    text = ""
    for j, marker in enumerate(g.game.MARKERS):
        text += marker
        prefix = codec.encode(text)
        span = slice(27) if j < 16 else slice(27, None)
        for word, code in zip(g.WORDS[span], tokens[span], strict=True):
            if codec.encode(text + word) != prefix + [code]:
                raise ValueError("Ambiguous trial code")
    return tokens


def prepare(part, ck, *, exhaustive=False):
    spec = data.settings()
    cfg = enc.settings()
    codec, tokenizer = enc.common.encoder(ck)
    inputs = prompts(part)
    tokens = vocabulary(codec)
    batch = enc.tokenize(inputs, codec)
    if len(batch.ids) % cfg["batch"] or len(batch.ids) % enc.MICRO:
        raise ValueError("Incomplete prompt batches")
    # The same marker suffix must follow every rendered context. Independently
    # check all legal continuations for each full prompt at record time.
    if exhaustive:
        for i, row in enumerate(inputs):
            text = codec.render(row)
            ids = batch.ids[i].tolist()
            for j, marker in enumerate(g.game.MARKERS):
                text += marker
                prefix = ids[: int(batch.lengths[i, j]) + 1]
                span = slice(27) if j < 16 else slice(27, None)
                if codec.encode(text) != prefix or any(
                    codec.encode(text + word) != prefix + [code]
                    for word, code in zip(g.WORDS[span], tokens[span], strict=True)
                ):
                    raise ValueError("Illegal continuation at a trial marker")
            if i % 128 == 127:
                print("token checks", part, i + 1, flush=True)
    # The generic encoder's vocabulary only serves the legacy single-digit
    # checks. Save the actual 35 output ids as the task vocabulary.
    plan = dict(
        mode=part,
        revision=codec.revision,
        protocol=data.PIN,
        ledger=spec["ledger"],
        feedback=spec["feedback" if part == "train" else "observations"],
        tokens=batch.description,
        actions=tokens,
        tokenizer=tokenizer,
        source=enc.source(),
        study=data.source(),
        queries=digest(Path(__file__)),
        microbatch=enc.MICRO,
        final_batch=cfg["batch"],
    )
    return codec, batch, plan


def record(ck, verify):
    plans = {k: prepare(k, ck, exhaustive=not verify)[2] for k in ("train", "test")}
    a, bg = plans.values()
    if (
        a["actions"] != bg["actions"]
        or a["revision"] != bg["revision"]
        or a["tokens"]["suffix"] != bg["tokens"]["suffix"]
    ):
        raise ValueError("Different trial vocabulary at test time")
    b.sweep.record(TOKENS, plans, verify)


def checked(part, pin, ck):
    history = b.sweep.verify_file(TOKENS, pin)
    result = prepare(part, ck)
    if result[2] != history[part]:
        raise ValueError("Changed observation text, tokenizer or source")
    return result


def precompute(folder, pin, ck, *, reserve, guard, verify):
    _, batch, plan = checked("train", pin, ck)
    if verify:
        return enc.read(folder, plan)[1]
    folder.mkdir(mode=0o700, parents=True, exist_ok=False)
    enc.cache.budget(folder, reserve, plan["tokens"]["bytes"] + 1_000_000)
    with enc.blocks.Guard(mib=enc.fit.CAP_MIB, reserve=enc.fit.RESERVE, local=guard) as check:
        net = enc.blocks.Weights(enc.backbone.checkpoint("gpt-oss", ck))
        hidden, note = enc.common.extract(net, batch, plan, check)
    path = folder / "prefix.safetensors"
    enc.save({"hidden": hidden}, path)
    atomic_json(
        folder / "prefix.json", dict(plan=plan, run=note, source=enc.source(), sha256=digest(path))
    )
    return note
