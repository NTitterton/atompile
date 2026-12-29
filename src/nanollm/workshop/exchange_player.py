"""Read a physical carbon exchange from frozen scores or an exported final layer."""

from __future__ import annotations

import numpy as np
import torch

from atompile import exchange_tables as db
from nanollm.posttrain import backbone

from . import blocks
from . import exchange_players as p

api, t, r, fit, enc = db.api, db.t, p.r, p.fit, p.enc


def key(policy, seed):
    if policy == "base" and seed is None:
        return "base"
    if policy not in t.ARMS[:3] or type(seed) is not int or seed not in t.SEEDS:
        raise ValueError("Use base alone or a trained designer with its seed")
    return f"{policy}-{seed}"


def values(raw, n):
    z = np.asarray(raw)
    with np.errstate(over="ignore", invalid="ignore"):
        if (
            z.shape != (n,)
            or z.dtype.kind != "f"
            or not np.isfinite(z).all()
            or not np.array_equal(z.astype(np.float32), z)
        ):
            raise ValueError("Expected exact finite float32 readouts")
    return z.astype(np.float32)


def describe(row, view, policy, seed, scores):
    name = key(policy, seed)
    prompt, tail = db.prompts.prompt(row, view)
    n = len(row["chains"])
    z = values(scores[name], db.c.width(name, n))[:n]
    choices = db.strategy.joint(z, row["pairs"], view == "reverse")
    winner = int(choices.argmax())
    remove, fill = api.exchange(row, winner)
    answer = dict(
        policy=policy,
        seed=seed,
        action=winner,
        remove=list(remove),
        fill=list(fill),
        ties=int((choices == choices.max()).sum()),
        sum=float(choices[winner]),
        ratings=z.tolist(),
    )
    if policy == "league":
        raw = values(scores[f"tester-{seed}"], 8)
        base = values(scores["base"], n + 8)[-8:]
        delta = db.strategy.test_logits(raw[None], base[None])[0]
        answer["tester"] = dict(
            index=int(delta.argmax()), logits=delta.tolist(), raw=raw.tolist(), base=base.tolist()
        )
    return dict(
        id=row["id"],
        parent=row["parent"],
        view=view,
        prompt=prompt,
        continuation=tail,
        decision=answer,
    )


def recorded(cases, note, raw, view, policy, seed, i=0):
    """Check one entry against the sealed action without loading test responses."""
    name = key(policy, seed)
    if type(i) is not int or i < 0 or i >= len(cases) or view not in t.VIEWS:
        raise ValueError("Invalid index or order")
    row = cases[i][1]
    item = describe(row, view, policy, seed, {k: v[i] for k, v in raw[view].items()})
    answer = item["decision"]
    expected = note["answers"][view]
    if (
        row["id"] != note["ids"][i]
        or expected["designers"][name][i] != answer["action"]
        or policy == "league"
        and expected["testers"][f"tester-{seed}"][i] != answer["tester"]["index"]
    ):
        raise ValueError("Changed action or request")
    return dict(index=i, **item)


@torch.no_grad()
def single(net, codec, states, row, view, policy, seed, load, check):
    """Read one inventory at the same batch size as the original submission."""
    name = key(policy, seed)
    if len(states) != 1:
        raise ValueError("One request per call")
    torch.manual_seed(t.SEEDS[0])
    agent = r.Player(net, codec)
    n = len(row["chains"])

    def get(role):
        check(force=True)
        if role != "base":
            agent.use(load(seed, role))
        z = r.score(agent, states, check, role=role, chunk=1)[0]
        if role == "tester":
            return z.tolist()
        if z[n : api.MAX_CHAINS].count_nonzero().item():
            raise ValueError("Padding affected scores")
        return z[:n].tolist() + (z[-8:].tolist() if role == "base" else [])

    raw = {}
    if policy == "league":
        raw["base"] = get("base")
        raw[f"tester-{seed}"] = get("tester")
    raw[name] = get(policy)
    return describe(row, view, policy, seed, raw)


@torch.no_grad()
def predict(row, view, policy, seed, folder, checkpoints, *, sha256=None, guard=False):
    """Accept a checked game inventory. No child measurements enter the network."""
    from . import exchange_package as pkg

    key(policy, seed)
    api.check(row)
    if not row["pairs"] or view not in t.VIEWS:
        raise ValueError("Missing legal exchange or unknown view")
    stamp = pkg.verify(folder, sha256)
    codec, tokenizer = enc.common.encoder(checkpoints)
    batch = enc.tokenize([row], view, codec, full=True)
    plan = fit.read(folder / "training.json")["run"]["prefix_plan"]
    if (
        tokenizer != plan["tokenizer"]
        or codec.revision != plan["revision"]
        or any(
            batch.description[k] != plan["tokens"][k]
            for k in ("width", "queries", "vocabulary", "header")
        )
    ):
        raise ValueError("Different query vocabulary or tokenizer")

    def load(s, role):
        return fit.fit.reader(pkg.weights(folder, s, role))

    with blocks.Guard(mib=fit.CAP_MIB, reserve=fit.RESERVE, local=guard) as check:
        net = blocks.Weights(backbone.checkpoint("gpt-oss", checkpoints))
        hidden = enc.cache.prefill(net, batch.ids, check, batch=1)
        enc.validate(hidden, 1)
        result = single(
            net,
            codec,
            fit.States(hidden.cuda(), batch.lengths.cuda()),
            row,
            view,
            policy,
            seed,
            load,
            check,
        )
    return dict(model=stamp["sha256"], **result)
