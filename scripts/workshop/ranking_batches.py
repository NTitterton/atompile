"""Replay a subsample of the published edit ratings at different inference batch sizes."""

from __future__ import annotations

import gzip
import hashlib
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch

from atompile import ranking_batches as b
from atompile.fetch import digest
from nanollm.posttrain import backbone
from nanollm.rival import league
from nanollm.workshop import ranking_replay as replay

p, r, c, fit, pkg = replay.p, replay.r, replay.c, replay.fit, replay.pkg
k, v = p.k, pkg.v
TABLE = Path("reports/ranking-batches.json.gz")
OUT = Path("reports/ranking-batches.json")


def fields(indices, data):
    return {name: [values[i] for i in indices] for name, values in data.items()}


def equal_rows(x, groups):
    return [all(torch.equal(x[i], x[loc[0]]) for i in loc[1:]) for loc in groups]


@torch.no_grad()
def probe(net, codec, batch, mode, check, load, groups):
    n = len(batch)
    order = b.schedule(n, mode)
    inputs = batch.part(slice(0, n))
    if not all(equal_rows(inputs, groups)):
        raise ValueError("Repeated token sequences do not match")
    hidden = p.cache.prefill(net, inputs[order], check, batch=1 if mode == "one" else 6)
    p.enc.validate(hidden, n)
    if mode == "mixed":
        hidden = hidden[np.argsort(order)]
    same = equal_rows(hidden, groups)
    if mode == "one" and not all(same):
        raise ValueError("Isolated identical questions diverge")
    info = dict(
        inputs=hashlib.sha256(inputs.numpy().tobytes()).hexdigest(),
        states=p.enc.fingerprint(hidden),
        equal=same,
    )
    torch.manual_seed(r.seeds()[0])
    model = r.Player(net, codec)
    outputs = {mode + "." + layout: {} for layout in ("menu", "one")}
    features, lengths = hidden.cuda(), batch.lengths.flatten().cuda()
    for key in c.PLAYERS:
        if key != "base":
            seed, policy = key.split("-")
            model.use(load(int(seed), policy))
        for layout, width in (("menu", 6), ("one", 1)):
            check(force=True)
            pieces = []
            for i in range(0, 6 * n, width):
                check()
                sl = slice(i, i + width)
                # Use the same fourteen rows of the output projection for both.
                pieces.append(fit.Player.forward(model, features[sl], lengths[sl]))
            out = torch.cat(pieces).reshape(n, 6, 14)
            if out.dtype != torch.float32 or not torch.isfinite(out).all():
                raise ValueError("Invalid raw logits")
            outputs[mode + "." + layout][key] = c.compress(out.cpu().numpy(), key).tolist()
        print(mode, key, n, flush=True)
    return info, outputs


def run(folder, model, checkpoints, guard):
    stamp = pkg.verify(folder, model)
    doc = k.read(k.DECISIONS)
    training = k.read(k.FIT)
    obs = pkg.observations(folder, doc)
    subset = [obs[i] for i in b.SAMPLE]
    data = {}
    with p.blocks.Guard(mib=fit.CAP_MIB, reserve=fit.RESERVE, local=guard) as check:
        net = p.blocks.Weights(backbone.checkpoint("gpt-oss", checkpoints))
        for view in c.rank.VIEWS:
            codec, _, plan = p.readers(None, checkpoints, view, obs, training)
            if any(
                doc["runs"][view]["prefix"][key] != val for key, val in p.enc.expected(plan).items()
            ):
                raise ValueError("Changed training or runtime")
            batch = p.enc.tokenize(subset, codec, view)
            groups = b.repeated(subset, view)
            load = replay.loader(folder, None, view)
            readings, notes = {}, {}
            for mode in ("menu", "one", "mixed"):
                print("starting", view, mode, flush=True)
                notes[mode], outputs = probe(net, codec, batch, mode, check, load, groups)
                readings.update(outputs)
                if mode == "menu" and readings["menu.menu"] != fields(
                    b.SAMPLE, pkg.logits(folder, view)
                ):
                    raise ValueError("Changed original logits")
            data[view] = dict(notes=notes, readings=readings)
    return dict(
        model=stamp["sha256"],
        choices=digest(k.DECISIONS),
        script=digest(Path(__file__)),
        scorer=digest(Path(b.__file__)),
        views=data,
        indices=list(b.SAMPLE),
    )


def grade(model, data):
    if (
        data["model"] != model
        or data["choices"] != digest(k.DECISIONS)
        or data["script"] != digest(Path(__file__))
        or data["scorer"] != digest(Path(b.__file__))
        or data["indices"] != list(b.SAMPLE)
        or set(data["views"]) != set(c.rank.VIEWS)
    ):
        raise ValueError("Wrong batch experiment")
    rows, _, doc, original = v.sealed(data["choices"])
    scores = k.read(k.REPORT)
    if scores["choices"] != data["choices"] or scores["test"] != digest(k.MEASURES):
        raise ValueError("Different grading files")
    matrices = v.load(data["choices"], rows)
    utility = np.stack([c.game.score(c.game.outcomes(matrices[i])) for i in b.SAMPLE])
    obs = [c.game.observe(rows[i]) for i in b.SAMPLE]
    result = {}
    for view in c.rank.VIEWS:
        current = data["views"][view]
        ref = fields(b.SAMPLE, original[view])
        if c.duplicates(obs, view) != [
            [[b.SAMPLE.index(i), j] for i, j in group] for group in doc["duplicates"][view]
        ]:
            raise ValueError("Missing a repeated prompt")
        item = b.compare(obs, view, current["readings"], ref, utility)
        for name, actor in item["menu.menu"].items():
            if actor["choices"] != [doc["views"][view]["choices"][name][i] for i in b.SAMPLE]:
                raise ValueError("Different original choices")
        notes = current["notes"]
        if (
            set(notes) != {"menu", "mixed", "one"}
            or len({u["inputs"] for u in notes.values()}) != 1
            or not all(notes["one"]["equal"])
            or any(len(a["equal"]) != len(doc["duplicates"][view]) for a in notes.values())
        ):
            raise ValueError("Inconsistent comparison")
        result[view] = dict(prefix=notes, actions=item)
    return {k: v for k, v in data.items() if k != "views"} | dict(
        version="ranking-batches-1",
        grades=digest(k.REPORT),
        payload=k.q.fingerprint(data),
        views=result,
    )


def main():
    a = ArgumentParser(description=__doc__)
    a.add_argument("--folder", type=Path, default=pkg.STAGE)
    a.add_argument("--model-sha256", required=True)
    a.add_argument("--checkpoints", type=Path, default=backbone.CHECKPOINTS)
    a.add_argument("--guard-service", action="store_true")
    a.add_argument("--reserve-gb", type=float, default=10)
    g = a.add_mutually_exclusive_group(required=True)
    g.add_argument("--record", action="store_true")
    g.add_argument("--verify", action="store_true")
    g.add_argument("--check", action="store_true")
    args = a.parse_args()
    if args.record and any(path.exists() or path.is_symlink() for path in (OUT, TABLE)):
        a.error("Provide fresh paths")
    if args.check:
        data = k.q.read(TABLE)
    else:
        p.cache.budget(TABLE.parent, args.reserve_gb, 24_000_000)
        data = run(args.folder, args.model_sha256, args.checkpoints, args.guard_service)
    report = grade(args.model_sha256, data)
    if args.record:
        payload = k.c.encode(data)
        if len(payload) > k.q.LIMIT:
            raise ValueError("Oversized output")
        with TABLE.open("xb") as f:
            f.write(gzip.compress(payload, mtime=0))
    if k.q.read(TABLE) != data:
        raise ValueError("Different batch readouts")
    league.ensure(OUT, report, verify=not args.record)
    print("checked", digest(OUT))


if __name__ == "__main__":
    main()
