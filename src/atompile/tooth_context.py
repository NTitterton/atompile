"""Estimate what a tooth change will break using its two unchanged flanks.

Training sees old drawings and all 48 changes. A query contains only an
original drawing and its pre-edit statuses. Each row is one working start
to inspect on each of the 48 alternatives, in the One Inspection order.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import inspection_choices as c
from .fetch import digest

p, dev, r = c.p, c.dev, c.p.r
D, T = c.D, c.T
CONFIG = Path("configs/tooth-context.json")
PIN = "97ec8c5c4fc68088e61d857d3f136c910558d3da7913350428674178722b4aca"
SCOPE = {"left": (-1,), "right": (1,), "adjacent": (-1, 1), "second": (-2, 2), "third": (-3, 3)}
STRENGTHS = (8, 32, 128)
NAMES = (
    "margin",
    "ridge",
    "league",
    "adjacent",
    "adjacent-ridge",
    "adjacent-league",
    "second-ridge",
    "third-ridge",
)
MAIN = ("adjacent-ridge", "ridge")
ACTIVE = "adjacent"


def settings():
    p.settings()
    spec = c.bound(CONFIG, PIN)
    pilot = spec["pilot"]
    cfg = spec["evaluation"]
    if (
        spec["version"] != "tooth-context-1"
        or pilot["neighbors"] != {k: list(v) for k, v in SCOPE.items()}
        or tuple(pilot["shrink"]) != STRENGTHS
        or tuple(cfg["terms"]) != NAMES
        or cfg["bootstrap"] != p.BOOTSTRAP
        or cfg["drafts"] != p.EVAL
        or cfg["changes"] != D
        or cfg["players"] != "observed"
        or cfg["shrink"] != 8
        or tuple(cfg["primary"]) != MAIN
    ):
        raise ValueError("Use the frozen flanking tooth study")
    return cfg


def patterns(words, name):
    """Read the unedited digits on a 16-tooth circle. Left is the previous index."""
    if name not in SCOPE:
        raise ValueError("Choose a declared offset")
    for word in words:
        p.screen.number(word)
    digits = (
        np.frombuffer("".join(words).encode("ascii"), np.uint8).reshape(-1, 16).astype(np.int64)
        - 48
    )
    t = np.arange(D) // 3
    return sum(4**j * digits[:, (t + offset) % 16] for j, offset in enumerate(SCOPE[name]))


@dataclass(frozen=True)
class Local:
    name: str
    exposure: np.ndarray
    switches: np.ndarray

    def validate(self, base):
        """Collapsing the added dimensions must reproduce every historical count."""
        if self.name not in SCOPE:
            raise ValueError("Unknown tooth offsets")
        for values, ref in [(self.exposure, base.seen), (self.switches, base.flipped)]:
            if (
                values.shape != (256, 4 ** len(SCOPE[self.name]), 3, T)
                or values.dtype != np.int32
                or values.min() < 0
                or values.max() > r.NTRAIN
                or not np.array_equal(values.sum(1), ref)
            ):
                raise ValueError("Changed frequencies after pooling by tooth")
        if np.any(self.switches > self.exposure):
            raise ValueError("More switches than attempts")

    def risks(self, words, seen, prior, strength):
        if (
            prior.shape != (len(words), D, T)
            or prior.dtype != np.float64
            or not np.isfinite(prior).all()
            or np.any(prior < 0)
            or np.any(prior > 1)
            or len(words) > p.WIDTH
            or type(strength) is not int
            or strength not in STRENGTHS
        ):
            raise ValueError("Expected original marginal risks and a declared strength")
        r.check(words, seen, False)
        index = (
            r.keys(words)[0][:, :, None],
            patterns(words, self.name)[:, :, None],
            seen[:, None, :],
            np.arange(T),
        )
        f, n = self.switches[index], self.exposure[index]
        return np.where(seen[:, None, :] > 0, (f + strength * prior) / (n + strength), 0.0)


def fit(words, states, base, name, *, reverse=False):
    """Read both directions. None of the flanking digits change in the reverse edit."""
    r.check(words, states, True)
    group = patterns(words, name)
    size = 4 ** len(SCOPE[name])
    cnt = np.zeros((256, size, 3, T), np.int32)
    turns = np.zeros_like(cnt)
    old, new = np.broadcast_to(states[:, :1], states[:, 1:].shape), states[:, 1:]
    keys = r.keys(words)
    for k in (1, 0) if reverse else (0, 1):
        first, second = (new, old) if k else (old, new)
        if not reverse:
            for i in range(0, len(words), 128):
                seg = slice(i, i + 128)
                loc = (keys[k][seg, :, None], group[seg, :, None], first[seg], np.arange(T))
                np.add.at(cnt, loc, 1)
                np.add.at(turns, loc, (first[seg] > 0) != (second[seg] > 0))
        else:
            # Independent indexing by launch, with scalar digit lookup and an
            # integer histogram in place of scatter-add. No prediction input.
            rows = []
            for word in words:
                codes = []
                for tooth, old_digit in enumerate(map(int, word)):
                    pair = sum(
                        4**j * int(word[(tooth + offset) % 16])
                        for j, offset in enumerate(SCOPE[name])
                    )
                    for new_digit in range(4):
                        if new_digit == old_digit:
                            continue
                        x, y = (new_digit, old_digit) if k else (old_digit, new_digit)
                        codes.append(((16 * tooth + 4 * x + y) * size + pair) * 3)
                rows.append(codes)
            index = np.asarray(rows).ravel()
            for col in range(T - 1, -1, -1):
                initial = first[:, :, col].ravel()
                cells = index + initial
                change = (initial > 0) != (second[:, :, col].ravel() > 0)
                for a, items in ((cnt, cells), (turns, cells[change])):
                    a[:, :, :, col] += (
                        np.bincount(items, minlength=a.size // T)
                        .reshape(a.shape[:-1])
                        .astype(np.int32)
                    )
    rates = Local(name, cnt, turns)
    rates.validate(base)
    return rates


def historical_offsets(states):
    changes = r.changes(states)[0].reshape(-1, 16, 3, 16, 8).sum((0, 2))
    out = np.stack([sum(changes[i, (i + j) % 16] for i in range(16)) for j in range(16)])
    if np.any(out.sum(0) != changes.sum((0, 1))):
        raise ValueError("Unmatched offsets")
    return out.T.tolist()


def pilot(*, reverse=False):
    """Complete development sweep on already published data only."""
    settings()
    train, states = p.h.launch()
    words, bank = p.h.preserve()
    base = r.estimate(train, states)
    model = r.correct(train, states, base)
    loss = r.changes(bank)[0]
    estimates = []
    for start in range(0, len(words), 128):
        z = slice(start, start + 128)
        seen = bank[z, 0]
        local = base.conditional(words[z], seen)[0]
        factor = np.exp(np.clip(model.predict(words[z], seen), -4, 4))[:, None, :]
        estimates.append((z, seen, local, factor))

    def run(table=None, strength=None):
        total = [0, 0]
        for z, seen, local, factor in estimates:
            q = local if table is None else table.risks(words[z], seen, local, strength)
            for i, v in enumerate((q, q * factor)):
                total[i] += int(r.hits(loss[z], r.top(v, seen)).sum())
        return dict(zip(("none", "ridge"), total, strict=True))

    rows = {}
    for name in reversed(SCOPE) if reverse else SCOPE:
        table = fit(train, states, base, name, reverse=reverse)
        rows[name] = dict(
            exposure=dev.mark(table.exposure),
            switches=dev.mark(table.switches),
            methods={str(s): run(table, s) for s in STRENGTHS},
        )
    if run() != dict(none=48837, ridge=51178):
        raise ValueError("Expected both earlier pilot counts")
    return dict(
        version="tooth-context-pilot-1",
        protocol=PIN,
        source=digest(Path(__file__)),
        reader=c.source(),
        training=len(train),
        drafts=len(words),
        edits=len(words) * D,
        possible=int(loss.any(2).sum()),
        offsets=historical_offsets(states),
        reference=run(),
        pilot=rows,
    )


def neural(raw, seen, risk):
    """Same three saved self-play models, changing only the estimate in the prior."""
    base = raw["base"][:, D:]
    prior = r.quantize(np.log(np.maximum(p.FLOOR, risk)))
    out = np.zeros_like(risk, dtype=np.float64)
    for seed in p.SEEDS:
        value = raw[f"tester-league-{seed}"]
        out += c.a.policy(value, base, prior, seen > 0).log
    return r.top(out / len(p.SEEDS), seen)


def check(probes, seen):
    if (
        set(probes) != set(NAMES)
        or seen.shape != (p.EVAL, T)
        or seen.dtype != np.uint8
        or seen.max() > 2
    ):
        raise ValueError("Need all original observations and all testers")
    for v in probes.values():
        if (
            v.shape != (p.EVAL, D)
            or v.dtype != np.int64
            or v.min() < 0
            or v.max() >= T
            or not np.take_along_axis(seen, v, axis=1).all()
        ):
            raise ValueError("Every nominated start must pass before the edit")


def forecasts(inspection, *, reverse=False):
    cfg = settings()
    submitted = c.bound(p.PICKS, inspection)
    if (
        submitted["initial"] != cfg["initial"]
        or c.bound(p.FIT, submitted["training"])["plan"]["inputs"] != cfg["training"]
    ):
        raise ValueError("Use the original observations and training inputs")
    panel, seen, original = c.verify_picks(cfg["panel"], inspection)
    raw = c.read_archive(submitted["archive"])[cfg["players"]]
    draft = panel["drafts"]
    train, states = p.h.training()
    receipt = c.bound(p.DEV, cfg["training"])
    if dev.mark(states) != receipt["states"] or p.game.stamp(list(train)) != receipt["drafts"]:
        raise ValueError("Changed historical cases")
    base = r.estimate(train, states)
    reg = r.correct(train, states, base)
    votes = {k: np.full((p.EVAL, D), -1, np.int64) for k in NAMES}
    digests = {}
    order = ("adjacent", "second", "third")
    for name in order[::-1] if reverse else order:
        table = fit(train, states, base, name, reverse=reverse)
        digests[name] = [dev.mark(tab) for tab in (table.exposure, table.switches)]
        for i in reversed(c.GROUPS) if reverse else c.GROUPS:
            sl = p.group(i, False)
            words, obs = draft[sl], seen[sl]
            loss = base.conditional(words, obs)[0]
            adjustment = np.exp(np.clip(reg.predict(words, obs), -4, 4))[:, None, :]
            context = table.risks(words, obs, loss, cfg["shrink"])
            votes[name + "-ridge"][sl] = r.top(context * adjustment, obs)
            if name == ACTIVE:
                scores = c.unpack(raw[str(i)])
                votes["adjacent"][sl] = r.top(context, obs)
                votes["adjacent-league"][sl] = neural(scores, obs, context)
                votes["margin"][sl] = r.top(loss, obs)
                votes["ridge"][sl] = r.top(loss * adjustment, obs)
                votes["league"][sl] = neural(scores, obs, loss)
    check(votes, seen)
    for key in ("margin", "ridge", "league"):
        if not np.array_equal(votes[key], original["observed"]["tester"][key]):
            raise ValueError("The comparison must recover every original inspection")
    return dict(
        version="tooth-context-choices-1",
        protocol=PIN,
        reader=c.source(),
        model=digest(Path(__file__)),
        tables=digests,
        inspection=inspection,
        seen=dev.mark(seen),
        choices={k: c.packed(x.astype(np.uint8)) for k, x in votes.items()},
        disagreement={
            k: {j: int((a != b).sum()) for j, b in votes.items()} for k, a in votes.items()
        },
    )
