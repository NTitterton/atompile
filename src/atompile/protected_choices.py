"""Read paired float32 predictions for all legal edits without loading model weights."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from . import protected_panels as panel
from . import repair_order as order
from .fetch import digest

p, g, s = panel.p, panel.game, panel.screen
c, m = order.c, order.m
SEEDS = order.SEEDS
ROW = 864
WIDTH = m.WIDTH
CHUNKS = p.N // WIDTH
CASES = ("observed", "shifted")
KEYS = tuple((name, j) for name in CASES for j in range(CHUNKS))
ROLES = {
    "net": ("old", "league"),
    "supervised": ("new", "supervised"),
    "uniform": ("new", "direct"),
    "league": ("new", "league"),
}
TAPE = p.PICKS.with_name(p.PICKS.name + ".gz")
LIMIT = 31_000_000


def key(arm, i):
    if type(i) is not int or (arm, i) not in KEYS:
        raise ValueError("Unknown observation group")
    return f"{arm}-{i}"


def window(i):
    key("observed", i)
    return slice(i * WIDTH, (i + 1) * WIDTH)


def dims(name):
    if name not in order.SCORES:
        raise ValueError("Unknown model")
    return m.old.raw.width(name.partition("-")[2] if "-" in name else name)


def pack(records, n=WIDTH):
    """Store the exact low-order bits. Each hex string is a row-major little-endian array."""
    data = order.extract(records, n)
    if sum(z.size for z in data.values()) != ROW * n or n <= 0:
        raise ValueError("Incomplete readouts")
    return {k: z.astype("<f4", copy=False).tobytes().hex() for k, z in data.items()}


def unpack(records, n=WIDTH):
    if (
        type(n) is not int
        or not 1 <= n <= WIDTH
        or set(records) != set(order.SCORES)
        or any(type(v) is not str or len(v) != 8 * n * dims(k) for k, v in records.items())
    ):
        raise ValueError("Incomplete raw scores")
    data = {}
    for k, v in records.items():
        row = bytes.fromhex(v)
        if row.hex() != v:
            raise ValueError("Have to use canonical little-endian bytes")
        data[k] = np.frombuffer(row, dtype="<f4").reshape(n, dims(k))
    return order.extract(data, n)


def read_network(words, raw, priors):
    if len(words) != len(set(words)) or not 1 <= len(words) <= WIDTH:
        raise ValueError("Mismatched draft list")
    data = unpack(raw, len(words))
    cols = m.legal(words)
    frozen = np.take_along_axis(data["base"][:, :64], cols, axis=1)
    out = {"base": frozen.argmax(axis=1)}
    detail = {}
    for k, (family, role) in ROLES.items():
        prior = priors["neighbors" if k == "net" else "prior"]
        ensemble = []
        saturated = []
        for seed in SEEDS:
            z = data[f"{family}-{role}-{seed}"]
            v = np.take_along_axis(z, cols, axis=1)
            shift = m.old.difference(v, frozen)
            logp, stats = c.correction(shift, prior, True)
            ensemble.append(logp)
            saturated.append(stats["saturated"])
        averaged = np.stack(ensemble).mean(axis=0)
        act = averaged.argmax(1)
        idx = np.arange(len(words)), act
        if (prior.max(1) - prior[idx] > p.SCALE).any():
            raise ValueError("Exceeded the policy bound")
        detail[k] = dict(
            tied=int(((averaged == averaged.max(1, keepdims=True)).sum(1) > 1).sum()),
            saturated=saturated,
            changed=int((act != prior.argmax(1)).sum()),
            seed_choices=[x.argmax(1).tolist() for x in ensemble],
        )
        out[k] = act
    return out, detail


def estimates(plan, initial, stats):
    words = plan["drafts"]
    if (
        len(words) != p.N
        or len(set(words)) != p.N
        or len(initial) != p.N
        or any(len(row) != 1 for row in initial)
    ):
        raise ValueError("Use every original drawing and no candidate outcomes")
    geometry, table = p.previous.conditions()
    masks = np.stack([s.flags(row[0].passed) for row in initial])
    base = np.vstack([geometry.scores(words[window(i)]) for i in range(CHUNKS)])
    if base.shape != (p.N, g.ACTIONS):
        raise ValueError("Different geometry score matrix")
    rules = {}
    for shift, k in enumerate(CASES):
        rules[k] = p.score_rows(stats, words, np.roll(masks, -shift, axis=0), base)
    return rules, [g.suggest(table, w) for w in words]


def variants(mode):
    if mode not in p.MODES:
        raise ValueError("Unknown combination")
    network = CASES[int(mode in ("swap_model", "swap_both"))]
    rule = CASES[int(mode in ("swap_rule", "swap_both"))]
    return network, rule


def decode(plan, initial, stats, raw):
    if set(raw) != {key(k, j) for k, j in KEYS}:
        raise ValueError("Use all paired predictions")
    rules, table = estimates(plan, initial, stats)
    actions = {}
    results = {}
    for mode in p.MODES:
        network, rule = variants(mode)
        scores = rules[rule]
        moves = dict(table=table, **{k: v.argmax(1).tolist() for k, v in scores.items()})
        moves.update({k: [] for k in p.PLAYERS})
        info = {
            k: dict(changed=0, tied=0, saturated=[0] * len(SEEDS), seed_choices=[[] for _ in SEEDS])
            for k in ROLES
        }
        for i in range(CHUNKS):
            sl = window(i)
            priors = {k: v[sl] for k, v in scores.items()}
            out, detail = read_network(plan["drafts"][sl], raw[key(network, i)], priors)
            for k, act in out.items():
                moves[k].extend(act.tolist())
            for k, row in detail.items():
                obj = info[k]
                obj["changed"] += row["changed"]
                obj["tied"] += row["tied"]
                for j in range(len(SEEDS)):
                    obj["saturated"][j] += row["saturated"][j]
                    obj["seed_choices"][j].extend(row["seed_choices"][j])
        if set(moves) != set(p.METHODS) or any(len(a) != p.N for a in moves.values()):
            raise ValueError("Missing choices")
        actions[mode] = moves
        results[mode] = info
    changed = {
        mode: {
            k: sum(a != b for a, b in zip(v, actions["observed"][k], strict=True))
            for k, v in methods.items()
        }
        for mode, methods in actions.items()
    }
    for mode in p.MODES:
        network, rule = variants(mode)
        lhs, rhs = actions[mode], actions["observed"]
        invariant = ["neighbors", "table", "turnover", "frequency"]
        if any(lhs[k] != rhs[k] for k in invariant):
            raise ValueError("A report altered a report-blind estimate")
        if any(
            lhs[k] != actions["observed" if network == "observed" else "swap_model"][k]
            for k in ("base", "net")
        ):
            raise ValueError("A geometric model used a conditional estimate")
        if any(
            lhs[k] != actions["observed" if rule == "observed" else "swap_rule"][k] for k in p.RULES
        ):
            raise ValueError("Prediction feedback changed the rule")
    return dict(
        reader=digest(Path(__file__)),
        actions=actions,
        diagnostics=results,
        shifts=changed,
        logits_per_pass=ROW * 2 * p.N,
        cases=list(CASES),
        priors={k: g.stamp({name: x.tolist() for name, x in v.items()}) for k, v in rules.items()},
    )
