"""Build fixed training inputs from retired panels, without reading any new answers."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np

from . import one_inspection as p
from .fetch import digest

r = p.r
model = r.p.model
FOLDS = model.FOLDS


def mark(data):
    """An array digest includes the shape and exact little endian dtype."""
    if data.dtype.kind not in "biu":
        raise ValueError("Hash integer arrays only")
    a = np.ascontiguousarray(data, dtype=data.dtype.newbyteorder("<"))
    header = f"{a.dtype.str}/{a.shape}/".encode("ascii")
    d = sha256(header)
    d.update(a.view(np.uint8))
    return d.hexdigest()


def teaching(lost, gained):
    if (
        lost.shape != gained.shape
        or lost.shape != (len(lost), r.MOVES, r.N)
        or lost.dtype != bool
        or gained.dtype != bool
        or np.any(lost & gained)
    ):
        raise ValueError("Invalid training transitions")
    deletions = lost.sum(2)
    added = gained.sum(2)
    strict = (deletions == 0) & (added > 0)
    near = (deletions == 1) & (added > 1)
    return strict, strict | (~strict.any(1, keepdims=True) & near)


def guesses(rates, words, seen, local, *, rich=True):
    loss, gain = rates.conditional(words, seen, rich=rich)
    hazard = r.quantize(np.log(np.maximum(p.FLOOR, loss)))
    protect = r.protection(loss, gain, local)
    return protect, hazard


def subset(words, indexes):
    return [words[i] for i in indexes]


def solve(words, states, *, subtract=False):
    """Withhold a draft and all its reverse exchanges from both priors.

    For a separate reconstruction, subtract each held-out set of counts
    from the full table and fit the geometric model on the complement.
    """
    r.check(words, states, True)
    if len(words) != p.TRAIN or type(subtract) is not bool:
        raise ValueError("Expected the full historical bank")
    lost, gained = r.changes(states)
    net = gained.sum(2) - lost.sum(2)
    full, geometric = model.solve(words, net, validate=not subtract)
    if subtract:
        geometric = np.empty_like(net)
    rates = r.estimate(words, states)
    designer = np.empty_like(net)
    tester = np.empty_like(lost, dtype=np.int64)
    folds = []
    groups = np.arange(len(words), dtype=np.int64)
    for j in reversed(range(FOLDS)) if subtract else range(FOLDS):
        mask = groups % FOLDS == j
        test = groups[mask]
        train = groups[~mask]
        drafts = subset(words, test)
        if subtract:
            removed = r.estimate(drafts, states[test])
            fit = r.Rates(rates.seen - removed.seen, rates.flipped - removed.flipped)
            own, _ = model.solve(subset(words, train), net[train], validate=False)
            geometric[test] = own.scores(drafts)
        else:
            fit = r.estimate(subset(words, train), states[train])
        if fit.seen.sum() != len(train) * r.MOVES * r.N * 2:
            raise ValueError("Expected both directions in training counts")
        designer[test], tester[test] = guesses(fit, drafts, states[test, 0], geometric[test])
        folds.append(
            dict(
                index=j,
                size=len(test),
                ids=mark(test),
                seen=mark(fit.seen),
                changes=mark(fit.flipped),
                geometry=mark(geometric[test]),
                designer=mark(designer[test]),
                tester=mark(tester[test]),
            )
        )
    strict, targets = teaching(lost, gained)
    return Inputs(
        tuple(words),
        states[:, 0].copy(),
        designer,
        tester,
        lost,
        strict,
        targets,
        dict(
            protocol=p.PIN,
            sources={m.__name__: digest(Path(m.__file__)) for m in (p, r, p.h, model)},
            builder=digest(Path(__file__)),
            training=p.h.exposure(states),
            drafts=p.game.stamp(list(words)),
            states=mark(states),
            folds=sorted(folds, key=lambda row: row["index"]),
            full=dict(
                seen=mark(rates.seen),
                changes=mark(rates.flipped),
                geometry=mark(np.asarray(full.weights, dtype=np.int64)),
            ),
            designer=mark(designer),
            tester=mark(tester),
            losses=mark(lost),
            strict=mark(strict),
            targets=mark(targets),
            teaching=dict(
                strict=int(strict.any(1).sum()),
                fallback=int((~strict.any(1) & targets.any(1)).sum()),
                skip=int((~targets.any(1)).sum()),
                choices=int(targets.sum()),
                probes=int(lost.any(2).sum()),
            ),
        ),
    )


@dataclass(frozen=True)
class Inputs:
    words: tuple[str, ...]
    observed: np.ndarray
    designer: np.ndarray
    tester: np.ndarray
    lost: np.ndarray
    strict: np.ndarray
    targets: np.ndarray
    receipt: dict


def build(*, subtract=False):
    p.settings()
    return solve(*p.h.training(), subtract=subtract)


def checked(pin):
    import json

    if p.DEV.is_symlink() or digest(p.DEV) != pin:
        raise ValueError("Different training input receipt")
    bank = build()
    if json.loads(p.DEV.read_bytes()) != bank.receipt:
        raise ValueError("Historical inputs failed to reproduce")
    return bank


@dataclass(frozen=True)
class Rules:
    geometry: model.Prior
    rates: r.Rates
    simple: r.Regression
    margin: r.Regression

    def predict(self, words, seen):
        """All baselines use the original measurements. No edit outcomes are accepted."""
        r.check(words, seen, False)
        if len(words) > p.WIDTH:
            raise ValueError("At most one evaluation block")
        local = self.geometry.scores(words)
        design = {"neighbors": local}
        probe = {}
        for rich, label, alt, reg in (
            (False, "binary", "binary-ridge", self.simple),
            (True, "margin", "ridge", self.margin),
        ):
            loss, gain = self.rates.conditional(words, seen, rich=rich)
            design[label] = r.protection(loss, gain, local)
            probe[label] = r.top(loss, seen)
            adjust = np.exp(np.clip(reg.predict(words, seen), -4, 4))[:, None]
            probe[alt] = r.top(loss * adjust, seen)
        return design, probe, r.quantize(np.log(np.maximum(p.FLOOR, loss)))


def deploy(receipt):
    """Fit the controls once on every historical draft. Never use the evaluation panel."""
    p.settings()
    words, states = p.h.training()
    lost, gained = r.changes(states)
    geometry, _ = model.solve(words, gained.sum(2) - lost.sum(2), validate=False)
    rates = r.estimate(words, states)
    expected = dict(
        seen=mark(rates.seen),
        changes=mark(rates.flipped),
        geometry=mark(np.asarray(geometry.weights, dtype=np.int64)),
    )
    if (
        receipt["protocol"] != p.PIN
        or mark(states) != receipt["states"]
        or p.game.stamp(list(words)) != receipt["drafts"]
        or receipt["full"] != expected
    ):
        raise ValueError("Historical controls do not reproduce")
    return Rules(
        geometry,
        rates,
        r.correct(words, states, rates, False),
        r.correct(words, states, rates, True),
    )
