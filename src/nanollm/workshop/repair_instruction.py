"""Freeze the alternate instruction, record the output twice and grade identical targets."""

from __future__ import annotations

import gzip
from pathlib import Path

import torch

from atompile import repair_instruction as w
from atompile.fetch import digest

from . import protected_players as old

g, p, s = old.g, old.p, old.s
pin, league = old.pin, old.league
LIMIT = 16_000_000


def study():
    cfg = w.rules()
    plan, before, fit = (cfg["sources"][str(v)] for v in (p.PLAN, p.INIT, p.FIT))
    studies = old.sealed(fit)
    identity, panel, initial, stats = old.transaction(plan, before, fit)
    messages = old.requests(panel, initial)["observed"]
    changed = list(map(w.revise, messages))
    binding = dict(
        version="keep-every-pass-1",
        rules=w.PIN,
        original=g.stamp(identity),
        observed=before,
        plan=plan,
        fit=fit,
        earlier=g.stamp(messages),
        prompts=g.stamp(changed),
        reader=digest(Path(w.__file__)),
        driver=digest(Path(__file__)),
    )
    if (
        binding["earlier"] != identity["prompts"]["observed"]
        or binding["earlier"] == binding["prompts"]
    ):
        raise ValueError("Unexpected observation order")
    return binding, studies, (panel, initial, stats), messages, changed


def job(binding, i):
    return dict(**old.chunk(binding, "observed", i), instruction=w.PIN)


def inputs(codec, tokenizer, meta, i, *, check=False):
    binding, models, _, original, changed = meta
    span = w.network.window(i)
    part = job(binding, i)
    reference = old.enc.old.tokenize(original[span], codec)
    batch, ctx = old.inputs(codec, tokenizer, part, changed[span], models[1], exhaustive=check)
    delta = reference.ids != batch.ids
    where = torch.nonzero(delta[0], as_tuple=True)[0].tolist()
    if (
        not where
        or not torch.equal(reference.lengths, batch.lengths)
        or batch.ids.shape != (w.WIDTH, 384)
        or not torch.equal(delta, delta[:1].expand_as(delta))
        or ctx["tokens"]["longest"] != 357
        or ctx["tokens"]["shortest"] != 357
        or batch.lengths.shape != (w.WIDTH, 17)
        or max(where) >= int(batch.lengths[0, 0]) - 2
        or max(where) - min(where) < 140
    ):
        raise ValueError("Unexpected changed positions or shifted anchors")
    return batch, ctx, where


def predict(args, meta):
    paths = (args.reference, args.models)
    folders = (*paths, args.output)
    if any(v.is_symlink() for v in folders) or any(
        a.resolve().is_relative_to(b.resolve())
        for i, a in enumerate(folders)
        for j, b in enumerate(folders)
        if i != j
    ):
        raise ValueError("Separate output directories")
    with (
        league.lock(paths[0], verify=True),
        league.lock(paths[1], verify=True),
        league.lock(args.output, verify=False),
    ):
        if any(args.output.iterdir()):
            raise ValueError("Choose a fresh prediction folder")
        old.cache.budget(args.output, args.reserve_gb, 12_000_000)
        load = old.loaders(paths, meta[1])
        codec, tokenizer = old.enc.old.common.encoder(args.checkpoints)
        with old.blocks.Guard(
            mib=old.fit.CAP_MIB, reserve=old.fit.RESERVE, local=args.guard_service
        ) as guard:
            net = old.blocks.Weights(old.backbone.checkpoint("gpt-oss", args.checkpoints))
            for position, i in enumerate(w.IDS[::-1] if args.reverse else w.IDS):
                batch, ctx, _ = inputs(codec, tokenizer, meta, i)
                old.cache.budget(args.output, args.reserve_gb, 3_000_000)
                old.save_part(
                    args.output, position, job(meta[0], i), ctx, load, net, codec, batch, guard
                )


def contexts(ck, meta):
    codec, tokenizer = old.enc.old.common.encoder(ck)
    plans = {}
    shifted = None
    for i in w.IDS:
        _, ctx, edits = inputs(codec, tokenizer, meta, i, check=True)
        if shifted is not None and shifted != edits:
            raise ValueError("Different token changes across groups")
        plans[w.label(i)] = ctx
        shifted = edits
        print("token check", i, edits, g.stamp(ctx), flush=True)
    return plans, shifted


def collect(meta, folders, plans):
    expected = {w.label(i) for i in w.IDS}
    if (
        len(folders) != 2
        or any(path.is_symlink() for path in folders)
        or any(a.resolve().is_relative_to(b.resolve()) for a, b in (folders, folders[::-1]))
        or any({e.name for e in root.iterdir()} != expected for root in folders)
    ):
        raise ValueError("Use independent passes covering the same groups")
    runs = [{}, {}]
    raw = {}
    for i in w.IDS:
        key = w.label(i)
        pair = []
        for j, root in enumerate(folders):
            match = dict(
                **job(meta[0], i), source=old.source(), index=(w.IDS[::-1] if j else w.IDS).index(i)
            )
            row, values = old.original.previous(root / key, match, plans[key])
            runs[j][key] = row
            pair.append((row, values))
        raw[key] = w.network.pack(old.original.match(*pair))
    return runs, raw


def verified(meta, runs, raw):
    expected = {w.label(i) for i in w.IDS}
    if len(runs) != 2 or set(raw) != expected or any(set(v) != expected for v in runs):
        raise ValueError("Need all pairs")
    for i in w.IDS:
        key = w.label(i)
        part = job(meta[0], i)
        pair = [run[key] for run in runs]
        if (
            pair[0]["prefix"]["plan"] != pair[1]["prefix"]["plan"]
            or pair[0]["prefix"]["sha256"] != pair[1]["prefix"]["sha256"]
        ):
            raise ValueError("Changed features between runs")
        for j, row in enumerate(pair):
            if (
                row["index"] != (w.IDS[::-1] if j else w.IDS).index(i)
                or row["source"] != old.source()
                or any(row[k] != v for k, v in part.items())
                or row["raw"] != g.stamp(raw[key])
                or any(
                    row["prefix"][k] != meta[1][1]["run"]["prefix"][k] for k in ("torch", "cuda")
                )
            ):
                raise ValueError("Different repeated prediction")
            old.context_ok(row["prefix"]["plan"], part, meta[4][w.network.window(i)], meta[1][1])
    return w.decode(*meta[2], raw)


def ballot(meta, runs, raw, changed):
    summary = verified(meta, runs, raw)
    if (
        not changed
        or sorted(set(changed)) != changed
        or any(type(j) is not int or j not in range(307) for j in changed)
    ):
        raise ValueError("Unexpected instruction token indices")
    return dict(**meta[0], **summary, runs=runs, changed_tokens=changed, logits=pin(w.TAPE))


def submit(args, meta):
    if args.mode in ("tokens", "record", "verify"):
        plans, offsets = contexts(args.checkpoints, meta)
        if args.mode == "tokens":
            return
        verify = args.mode == "verify"
        if any(path.is_symlink() or path.exists() != verify for path in (w.PICKS, w.TAPE)):
            raise ValueError("Record once or verify a complete submission")
        runs, raw = collect(meta, (args.output, args.repeat), plans)
        verified(meta, runs, raw)
        body = s.encode(raw)
        if len(body) > LIMIT:
            raise ValueError("Oversized saved scores")
        if not verify:
            old.cache.budget(w.PICKS.parent, args.reserve_gb, 2 * LIMIT)
            s.src.write_once(w.TAPE, gzip.compress(body, mtime=0), False)
        if s.raw(w.TAPE, LIMIT) != raw:
            raise ValueError("Different saved scores")
        doc = ballot(meta, runs, raw, offsets)
        s.src.write_once(w.PICKS, s.encode(doc), verify)
        print(w.PICKS, pin(w.PICKS), doc["logits_per_pass"], flush=True)
        return
    if args.mode == "predict":
        return predict(args, meta)
    pin(w.PICKS, args.picks)
    note = s.load(w.PICKS)
    pin(w.TAPE, note["logits"])
    doc = ballot(meta, note["runs"], s.raw(w.TAPE, LIMIT), note["changed_tokens"])
    s.src.write_once(w.PICKS, s.encode(doc), True)
    if args.mode == "check":
        print(w.PICKS, args.picks, doc["logits_per_pass"], flush=True)
        return
    pin(p.REPORT, args.grade)
    record = s.load(p.REPORT)
    binding = meta[0]
    plan, observed, first, fit = (record[k] for k in ("plan", "observed", "picks", "fit"))
    if (plan, observed, fit) != (binding["plan"], binding["observed"], binding["fit"]):
        raise ValueError("Different primary panel")
    panel, init, orig = old.checked(plan, observed, fit, first)
    if orig["priors"]["observed"] != doc["prior"] or orig["prompts"]["observed"] != doc["earlier"]:
        raise ValueError("Different original prompts or estimates")
    pin(p.ALTS, record["alternatives_report"])
    again, _, answers = old.trials.archive("alternatives", plan, first, "check")
    if again != panel or panel != meta[2][0] or init != meta[2][1]:
        raise ValueError("Need identical inputs")
    comparison = w.compare(
        init, answers, {k: orig["actions"]["observed"][k] for k in p.PLAYERS}, doc["actions"]
    )
    if any(
        v["original"] != record["methods"]["observed"][k] for k, v in comparison["players"].items()
    ):
        raise ValueError("Inconsistent original scores")
    result = dict(
        version="keep-every-pass-result-1",
        rules=w.PIN,
        grade=args.grade,
        explicit=args.picks,
        original=first,
        **comparison,
    )
    s.src.write_once(w.SCORES, s.encode(result), args.mode == "regrade")
    print(w.SCORES, pin(w.SCORES), result["primary"], flush=True)
