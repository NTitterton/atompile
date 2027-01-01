"""Recover complete edit and inspection rankings without loading any edited outcomes."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import tooth_context as near
from .fetch import digest

c = near.c
a, p, r, dev = c.a, c.p, c.p.r, c.dev
D, T = c.D, c.T
CONFIG = Path("configs/repair-budget.json")
PIN = "9af56994cbe1aeff7a517d8165553b18228cff4e41cfdce362fd382ecc67d790"
PLAN = Path("reports/repair-orders.json")
CONTEXT = Path("reports/tooth-context-choices.json")
PRIMARY = ("league", "ridge")
BUDGETS = (128, 256, 512, 1024, 6144)
TEAMS = {
    "base": ["base", "base"],
    "neighbors": ["neighbors", "ridge"],
    "margin": ["margin", "margin"],
    "ridge": ["margin", "ridge"],
    "adjacent": ["margin", "adjacent-ridge"],
    "supervised": ["supervised", "supervised"],
    "fixed": ["fixed", "fixed"],
    "league": ["league", "league"],
    "league-ridge": ["league", "ridge"],
    "league-adjacent": ["league", "adjacent-ridge"],
    "margin-league": ["margin", "league"],
}
DESIGN = tuple(sorted({k for k, _ in TEAMS.values()}))
PROBE = tuple(sorted({k for _, k in TEAMS.values()}))


def settings():
    cfg = c.bound(CONFIG, PIN)
    if (
        cfg["version"] != "repair-budget-1"
        or cfg["teams"] != TEAMS
        or tuple(cfg["primary"]) != PRIMARY
        or cfg["budget"] != T
        or tuple(cfg["sensitivity"]) != BUDGETS
        or (p.EVAL, D, T) != (2048, 48, 128)
    ):
        raise ValueError("Changed comparison")
    for path, key in cfg["sources"].items():
        if Path(path).is_symlink() or digest(Path(path)) != key:
            raise ValueError("Changed input " + path)
    return cfg


def ranking(values):
    """Break ties at the lower original action index, including ties among failures."""
    if (
        values.ndim < 1
        or values.shape[-1] not in (D, T)
        or values.dtype.kind not in "fi"
        or not np.isfinite(values).all()
    ):
        raise ValueError("Invalid scores")
    if values.dtype.kind == "i" and np.any(values == np.iinfo(values.dtype).min):
        raise ValueError("Negation would overflow")
    return np.argsort(-values, axis=-1, kind="stable").astype(np.uint8)


def timing(ok, loss, gain):
    """Number of old passes to try before checking for one new pass.

    The historical loss rates determine *how many*, while the tester decides
    *which*. An independent block with rejection probability q and mean cost
    c belongs before a unit-cost check of loss probability p when q > p*c.
    The outcome of each query still comes from the simulator.
    """
    if (
        loss.shape != gain.shape
        or loss.ndim != 3
        or ok.shape != (len(loss), loss.shape[2])
        or ok.dtype != bool
        or loss.shape[2] > T
        or loss.shape[2] == 0
        or not np.isfinite(loss).all()
        or not np.isfinite(gain).all()
        or np.any((loss < 0) | (loss > 1) | (gain < 0) | (gain > 1))
        or np.any(np.where(ok[:, None], gain, loss) != 0)
    ):
        raise ValueError("Invalid loss or gain probabilities")
    ordered = np.sort(gain.astype(np.float64), axis=-1)[..., ::-1]
    # Zero recovery rates at working starts drop to the end. Ignore
    # those positions even when there are also zero rates at failed starts.
    survive = np.cumprod(1.0 - ordered, axis=-1)
    cost = np.ones_like(survive)
    cost[..., 1:] = survive[..., :-1]
    count = (~ok).sum(axis=1)
    cost *= np.arange(loss.shape[-1]) < count[:, None, None]
    duration = cost.sum(-1)
    out = ok[:, None] & (loss * duration[..., None] >= survive[..., -1:])
    return out.sum(-1).astype(np.uint8)


def inspect(ok, score, gain):
    """All old passes by tester preference, then old misses by recovery estimate."""
    if (
        score.shape != gain.shape
        or score.shape != (len(ok), D, T)
        or ok.shape != (len(ok), T)
        or ok.dtype != bool
    ):
        raise ValueError("Missing tester scores or launch flags")
    prefer = ranking(score)
    recover = ranking(gain)
    slots = np.arange(T, dtype=np.uint8)
    rows = np.empty_like(prefer)
    np.put_along_axis(rows, prefer, slots, axis=2)
    fallback = np.empty_like(recover)
    np.put_along_axis(fallback, recover, slots, axis=2)
    indices = np.where(ok[:, None], rows, fallback.astype(np.int16) + T)
    return np.argsort(indices, axis=-1, kind="stable").astype(np.uint8)


def readouts(role, raw, seen, prior):
    """Use exactly the original single-step readout, retaining the lower ranks too."""
    testing = role == "tester"
    base = raw["base"][:, a.parts(T if testing else D)]
    keep = seen > 0 if testing else None
    yield "base", np.broadcast_to(base[:, None, :], prior.shape) if testing else base
    for method in p.PHASES:
        total = np.zeros(prior.shape, dtype=np.float64)
        for seed in p.SEEDS:
            current = raw[f"{role}-{method}-{seed}"]
            total += a.policy(current, base, prior, keep).log
        yield method, total / len(p.SEEDS)


@dataclass
class Order:
    words: list[str]
    seen: np.ndarray
    design: dict
    probe: dict
    first: np.ndarray

    def stamp(self):
        return dict(
            version="repair-orders-1",
            protocol=PIN,
            reader=digest(Path(__file__)),
            drafts=p.game.stamp(self.words),
            seen=dev.mark(self.seen),
            designers={k: dev.mark(x) for k, x in self.design.items()},
            testers={k: dev.mark(x) for k, x in self.probe.items()},
            placement=dev.mark(self.first),
            placement_total=int(self.first.sum()),
            rows=len(self.words),
            edits=D,
            starts=T,
        )


def rankings(reverse=False):
    """The only measured test input allowed here is the original launch matrix."""
    cfg = settings()
    family = near.settings()
    if family["panel"] != cfg["sources"][str(p.PLAN)]:
        raise ValueError("Mismatched drafts")
    panel, seen, choices = c.verify_picks(family["panel"], cfg["players"])
    old = c.bound(CONTEXT, cfg["neighbors"])
    votes = choices["observed"]
    if (
        old["protocol"] != near.PIN
        or old["inspection"] != cfg["players"]
        or old["seen"] != dev.mark(seen)
        or old["model"] != digest(Path(near.__file__))
    ):
        raise ValueError("Changed tooth context model")
    adjacent = c.unpacked(old["choices"]["adjacent-ridge"], np.uint8, (p.EVAL, D))
    expected = dict(votes["tester"], **{"adjacent-ridge": adjacent})
    raw = c.read_archive(c.bound(p.PICKS, cfg["players"])["archive"])["observed"]
    train, status = p.h.training()
    ctl = dev.deploy(c.bound(p.DEV, family["training"]))
    neighbor = near.fit(train, status, ctl.rates, near.ACTIVE, reverse=reverse)
    if old["tables"][near.ACTIVE] != [dev.mark(neighbor.exposure), dev.mark(neighbor.switches)]:
        raise ValueError("Changed neighbor observations")
    words = panel["drafts"]
    design = {k: np.empty((p.EVAL, D), np.uint8) for k in DESIGN}
    checks = {k: np.empty((p.EVAL, D, T), np.uint8) for k in PROBE}
    first = np.empty((p.EVAL, D), np.uint8)
    for i in reversed(c.GROUPS) if reverse else c.GROUPS:
        sl = p.group(i, False)
        q = words[sl]
        states = seen[sl]
        ok = states > 0
        logits = c.unpack(raw[str(i)])
        prior, _, hazard = ctl.predict(q, states)
        loss, gain = ctl.rates.conditional(q, states)
        first[sl] = timing(ok, loss, gain)
        adjust = np.exp(np.clip(ctl.margin.predict(q, states), -4, 4))[:, None, :]
        local = neighbor.risks(q, states, loss, family["shrink"])
        for k in ("margin", "neighbors"):
            design[k][sl] = ranking(prior[k])
        for k, scores in readouts("designer", logits, states, prior["margin"]):
            design[k][sl] = ranking(scores)
        for k, v in (
            ("margin", loss),
            ("ridge", loss * adjust),
            ("adjacent-ridge", local * adjust),
        ):
            checks[k][sl] = inspect(ok, v, gain)
        for k, scores in readouts("tester", logits, states, hazard):
            checks[k][sl] = inspect(ok, scores, gain)
    if any(not np.array_equal(v[:, 0], votes["designer"][k]) for k, v in design.items()) or any(
        not np.array_equal(v[:, :, 0], expected[k]) for k, v in checks.items()
    ):
        raise ValueError("Every first move and first inspection must match its published vote")
    return Order(words, seen, design, checks, first)
