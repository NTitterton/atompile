"""Blind decisions and verification for three views of the same exchanges."""

from __future__ import annotations

import gzip
import time
from pathlib import Path

import numpy as np
import torch

from atompile import ranking_choices as choices
from atompile.fetch import atomic_json, digest
from nanollm.posttrain import backbone
from nanollm.posttrain.encode import save
from nanollm.rival import league

from . import blocks, cache, role_io
from . import ranking_fit as r
from . import regrow_players as original

k, p, fit, enc = r.k, r.p, r.fit, r.enc
LOGITS = Path("reports/ranking-logits.json.gz")


def source():
    modules = (choices, choices.prior, original, role_io)
    return {
        **r.source(),
        **{m.__name__: digest(Path(m.__file__)) for m in modules},
        __name__: digest(Path(__file__)),
    }


def sealed(pin):
    if digest(k.FIT) != pin:
        raise ValueError("Publish both fits before gathering responses")
    report = k.read(k.FIT)
    cfg = k.settings()
    if (
        report["protocol"] != k.PIN
        or report["menus"] != r.MENUS
        or report["source"] != r.source()
        or report["original"] != digest(k.a.FIT)
        or cfg["original_model"] != original.tape.MODEL
        or set(report["views"]) != set(r.rank.VIEWS)
    ):
        raise ValueError("Different fitted players")
    return report


def readers(folder, ck, view, obs, report):
    if view == "original":
        codec, language = original.language(folder, ck)
        batch = original.tokenize(obs, codec, language)
        plan = dict(
            mode="original",
            model=language["model"],
            tokenizer=language["tokenizer"],
            revision=codec.revision,
            observations=k.q.fingerprint(obs),
            tokens=batch.description,
            microbatch=1,
            final_batch=1,
        )
        return codec, batch, plan
    codec, batch, plan = enc.prepare(obs, "test", r.MENUS, view, ck)
    train = report["views"][view]["run"]["prefix_plan"]
    if any(
        plan[s] != train[s]
        for s in ("protocol", "source", "revision", "tokenizer", "microbatch", "view")
    ):
        raise ValueError("Unmatched training tokenizer or revision")
    return codec, batch, plan


def parameters(root, folder, view, training):
    if view == "original":

        def weights(s, role):
            return fit.fit.reader(role_io.weights(folder, s, role))

        return weights
    return p.common.factors(root / view, training["views"][view]["run"])


@torch.no_grad()
def grouped(net, codec, states, check, weights):
    """One physical menu at once on the final layer, including the frozen base."""
    torch.manual_seed(r.seeds()[0])
    model = r.Player(net, codec)
    data = {}
    for key in choices.PLAYERS:
        check(force=True)
        if key != "base":
            seed, role = key.split("-")
            model.use(weights(int(seed), role))
        items = []
        for i in range(len(states)):
            check()
            items.append(model.ratings(*states.take(slice(i, i + 1))))
        raw = torch.cat(items)
        if not torch.isfinite(raw).all():
            raise ValueError("Invalid readout")
        scores = choices.compress(raw.cpu().numpy(), key)
        compare = r.combine(raw).cpu().numpy()
        column = (
            slice(None)
            if key == "base"
            else slice(6, None)
            if key in choices.TESTERS
            else slice(None, 6)
        )
        if not np.array_equal(choices.aggregate(scores, key, len(states)), compare[:, column]):
            raise ValueError("Different CPU and GPU reductions")
        data[key] = torch.from_numpy(scores.copy())
        print("grouped", key, len(states), flush=True)
    return data


def extract(net, batch, plan, check, view):
    if view == "original":
        return p.common.features(net, batch, plan, check)
    parts = list(batch.chunks())
    if len(parts) != 1:
        raise ValueError("Expected one evaluation chunk")
    hidden, stats = enc.extract(net, batch, parts[0], check)
    states = fit.States(
        hidden.cuda().view(len(batch), 6, enc.WIDTH, enc.DEPTH), batch.lengths.cuda()
    )
    return states, dict(
        **enc.expected(plan),
        sha256=stats["activations"],
        seconds=stats["seconds"],
        resources=stats["resources"],
    )


@torch.no_grad()
def calculate(net, prepared, view, check, weights):
    codec, batch, plan = prepared
    states, note = extract(net, batch, plan, check, view)
    method = p.common.one_at_a_time if view == "original" else grouped
    outputs = method(net, codec, states, check, weights)
    return outputs, note


def paths(folder, view):
    if view not in choices.VIEWS:
        raise ValueError("Unknown presentation")
    return folder / (view + ".json"), folder / (view + ".safetensors")


def spec(obs, pin):
    return dict(
        version="ranking-inference-v1",
        protocol=k.PIN,
        menus=r.MENUS,
        fit=pin,
        observations=k.q.fingerprint(obs),
        source=source(),
    )


def predict(root, folder, ck, pin, obs, training, *, guard=False, reserve=10):
    target = root / "predict"
    plan = spec(obs, pin)
    with league.lock(target, verify=False):
        cache.budget(target, reserve, 5_000_000)
        league.ensure(target / "plan.json", plan, verify=False)
        with blocks.Guard(mib=fit.CAP_MIB, reserve=fit.RESERVE, local=guard) as check:
            net = blocks.Weights(backbone.checkpoint("gpt-oss", ck))
            for view in choices.VIEWS:
                meta, file = paths(target, view)
                if meta.exists():
                    continue
                prepared = readers(folder, ck, view, obs, training)
                weights = parameters(root, folder, view, training)
                start = time.monotonic()
                outputs, prefix = calculate(net, prepared, view, check, weights)
                choices.describe(view, obs, {name: z.tolist() for name, z in outputs.items()})
                save(outputs, file)
                atomic_json(
                    meta,
                    dict(
                        **plan,
                        prefix=prefix,
                        scores=digest(file),
                        seconds=time.monotonic() - start,
                        resources=blocks.stats(),
                    ),
                )


def proposals(root, folder, ck, pin, obs, training):
    target = root / "predict"
    plan = spec(obs, pin)
    if k.read(target / "plan.json") != plan or sealed(pin) != training:
        raise ValueError("Different prediction assignment")
    data, decisions, rec, duplicates = {}, {}, {}, {}
    for view in choices.VIEWS:
        meta, file = paths(target, view)
        record = k.read(meta)
        _, _, expected = readers(folder, ck, view, obs, training)
        if (
            any(record[name] != v for name, v in plan.items())
            or any(record["prefix"][name] != v for name, v in enc.expected(expected).items())
            or digest(file) != record["scores"]
        ):
            raise ValueError("Unmatched ranking inputs or logits")
        raw = fit.fit.reader(file)
        data[view] = {name: z.tolist() for name, z in raw.items()}
        decisions[view] = choices.describe(view, obs, data[view])
        rec[view] = record
        duplicates[view] = choices.duplicates(obs, view)
    return dict(
        **plan,
        payload=k.q.fingerprint(data),
        runs=rec,
        views=decisions,
        controls=choices.controls(obs, training),
        duplicates=duplicates,
    ), data


def write(report, data, verify, *, choices_path=k.DECISIONS, logits=LOGITS):
    if (
        choices_path.is_symlink()
        or logits.is_symlink()
        or logits.resolve() == choices_path.resolve()
    ):
        raise ValueError("Unsafe prediction path")
    if report["payload"] != k.q.fingerprint(data):
        raise ValueError("Mismatched logits")
    if not verify and not logits.exists():
        raw = k.c.encode(data)
        if len(raw) > k.q.LIMIT:
            raise ValueError("Oversized logits")
        with logits.open("xb") as f:
            f.write(gzip.compress(raw, mtime=0))
    if k.q.read(logits) != data:
        raise ValueError("Changed prediction archive")
    league.ensure(choices_path, report, verify=verify)
