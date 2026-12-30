"""Read a repairer's single decision using only the observed draft and saved logits."""

from __future__ import annotations

import numpy as np

from . import start_repairs as games

c, g, s = games.c, games.g, games.s
SEEDS = c.SEEDS
POLICIES = ("base", *c.ARM, "ensemble")


def name(policy, seed):
    if policy not in POLICIES:
        raise ValueError("Unknown one-tooth player")
    if policy in ("base", "ensemble"):
        if seed is not None:
            raise ValueError("Only individual adapters have a seed")
        return policy
    if type(seed) is not int:
        raise ValueError("Pick an adapter seed")
    return c.a.label(seed, policy)


def required(policy, seed):
    """Name exactly the raw outputs needed for one designer and its optional tester."""
    k = name(policy, seed)
    result = ["base"]
    if k == "ensemble":
        result.extend(c.a.label(i, "league") for i in SEEDS)
    elif k != "base":
        result.append(k)
        if policy == "league":
            result.append(c.a.label(seed, "tester"))
    return result


def question(word, passed):
    """Accept exactly the original 128 flags, or the 32-digit low-bit-first mask."""
    s.number(word)
    if isinstance(passed, str):
        if len(passed) != 32 or set(passed) - set("0123456789abcdef"):
            raise ValueError("Need 32 lowercase hex digits")
        flags = int(passed, 16)
    else:
        flags = s.mask(np.asarray(passed))
    row = games.request(0, word, s.Outcome(flags, 0, "0" * 64))
    row.pop("id")
    return row


def observed(request):
    if request != question(request["draft"], request["passed"]):
        raise ValueError("Inconsistent question or extra feedback")
    return request


def reserved(db, split, index):
    if split not in games.WITH_CHOICES:
        raise ValueError("Pick test or example")
    row = games.ask(db, split, index)
    return question(row["draft"], row["passed"])


def describe(request, policy, seed, logits):
    """Subtract the matching frozen model in float32 before selecting legal digits."""
    w = observed(request)["draft"]
    k = name(policy, seed)
    z = {label: c.raw.values(label, [logits[label]], 1) for label in required(policy, seed)}
    ids = c.inputs([w])
    baseline = z["base"][:, :64]

    def restricted(label):
        row = baseline if label == "base" else c.difference(z[label], baseline)
        return np.take_along_axis(row, ids, axis=1)

    if k == "ensemble":
        scores = np.stack([c.a.logp(restricted(c.a.label(i, "league"))) for i in SEEDS]).mean(0)
    else:
        scores = restricted(k)
    j = int(scores[0].argmax())
    tooth, digit = g.action(w, j)
    result = dict(
        player=k,
        choice=j,
        word=g.edits(w)[j + 1],
        tooth=tooth,
        cut=digit,
        tied=int((scores[0] == scores[0, j]).sum()),
        scores=scores[0].tolist(),
    )
    if policy == "league":
        tester = c.a.label(seed, "tester")
        values = c.difference(z[tester], z["base"][:, 64:])
        index = int(values[0].argmax())
        result["tester"] = dict(
            player=tester, choice=index, condition=g.CONDITIONS[index], scores=values[0].tolist()
        )
    return dict(request=request, prompt=request["prompt"], decision=result)


def match(response, expected):
    d = response["decision"]
    w = response["request"]["draft"]
    for proposal in [d] + ([d["tester"]] if "tester" in d else []):
        row = expected[proposal["player"]]
        if (
            row["draft"] != w
            or row["choice"] != proposal["choice"]
            or any(row[key] != proposal.get(key) for key in ("word", "tooth", "cut"))
        ):
            raise ValueError("Different recorded repair or tester")
    return response


def recorded(db, split="test", index=0, policy="league", seed=SEEDS[0]):
    """Reads the requests and decisions tables. It never opens the trials."""
    request = reserved(db, split, index)
    which = games.number(split, index)
    entries = [v for v in games.proposals(db, split) if v["id"] == which]
    if [r["player"] for r in entries] != list(games.SEATS):
        raise ValueError("Incomplete player list")
    logits = {r["player"]: r["logits"] for r in entries}
    result = describe(request, policy, seed, logits)
    return match(result, {r["player"]: r for r in entries})
