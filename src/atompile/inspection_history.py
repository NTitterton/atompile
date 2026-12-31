"""Build a new training pool only from two earlier, already public panels."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import inspection_rules as rules
from . import neighbor_results
from . import protected_panels as old
from .fetch import digest

p = old.p
OUT = Path("reports/inspection-pilot.json")
PLAN = "a4159284a87ba67a44cdd43139b7eb685e453849c75bee8bbd9539be48dd68a0"
SOURCES = {
    "initial": (
        "2e4af3a578bde8332004fe4bde3c1ca1fdce10327700e246206ba825439c567e",
        "52f2a045a80e4b2bad68790e76c946aabce9368357c1f1179c331ac49d0fe6dd",
    ),
    "alternatives": (
        "546179ce1e37ca81cdbeafa70f143c699359c488c0475fbe6851b77279711c19",
        "10f8a14fbd73e7629d1b00b3686885782639e7f6e7f38e825b963691e3fbf672",
    ),
}
REPORT = "8f50dc4e51c5f44beb73582e0844a2e48e427eca41b2f566a7a1e126786890d5"


def states(outcomes):
    passed = np.stack([p.s.flags(v.passed) for v in outcomes])
    reserves = np.stack([p.s.flags(v.reserve) for v in outcomes])
    return rules.flags(passed, reserves)


def launch():
    cfg = p.settings()
    words, passed = p.train_masks()
    path = p.old.TRAINING.with_name(p.old.TRAINING.name + ".gz")
    data = neighbor_results.archive(path, cfg["sources"][str(path)], p.old.LIMIT)
    readings = [row for batch in data[: p.TRAIN // p.old.SIZE] for row in batch]
    values = states([p.s.Outcome.unpack(row[1]) for row in readings]).reshape(p.TRAIN, 49, 128)
    if [r[0] for r in readings] != [q for w in words for q in p.g.edits(w)] or not np.array_equal(
        values > 0, passed
    ):
        raise ValueError("Different launch training mask or order")
    return words, values


def preserve():
    if (
        old.PLAN.is_symlink()
        or digest(old.PLAN) != PLAN
        or p.REPORT.is_symlink()
        or digest(p.REPORT) != REPORT
    ):
        raise ValueError("Changed historical panel")
    panel = json.loads(old.PLAN.read_bytes())
    records = []
    for split, (pin, raw_pin) in SOURCES.items():
        file = old.OUT[split]
        if file.is_symlink() or digest(file) != pin:
            raise ValueError("Changed historical results")
        meta = json.loads(file.read_bytes())
        archive = file.with_name(file.name + ".gz")
        groups = neighbor_results.archive(archive, raw_pin, old.LIMIT)
        if (
            meta["plan"] != PLAN
            or meta["split"] != split
            or meta["rules"] != p.PIN
            or meta["archive"] != raw_pin
            or meta["payload"] != p.g.stamp(groups)
        ):
            raise ValueError("Different historical group order or fingerprints")
        records.append(old.rows(panel, split, groups))
    values = states([row for a, b in zip(*records, strict=True) for row in (*a, *b)])
    values = values.reshape(p.N, 49, 128)
    lost, gain = rules.changes(values)
    report = json.loads(p.REPORT.read_bytes())
    if int((~lost.any(2) & gain.any(2)).sum()) != report["strict_wins"]:
        raise ValueError("Historical reference not reproduced")
    return panel["drafts"], values


def training():
    left, a = launch()
    right, b = preserve()
    all_words = left + right
    raw = np.concatenate((a, b))
    rules.check(all_words, raw, True)
    if len(raw) != rules.NTRAIN or len({min(p.g.spins(w)) for w in all_words}) != len(raw):
        raise ValueError("Different training groups")
    return all_words, raw


def exposure(boards):
    lost, gain = rules.changes(boards)
    strict = ~lost.any(2) & gain.any(2)
    groups = []
    for status in [1, 2]:
        eligible = boards[:, 0] == status
        groups.append(
            dict(
                status=status,
                eligible=int(eligible.sum()),
                trials=int(eligible.sum()) * 48,
                broken=int((lost & eligible[:, None]).sum()),
            )
        )
    return dict(
        drafts=len(boards),
        proposals=len(boards) * 48,
        any_loss=int(lost.any(2).sum()),
        broken_starts=int(lost.sum()),
        strict_wins=int(strict.sum()),
        classes=groups,
    )


def tally(status, lost, scores):
    probes = rules.top(scores, status)
    hits = rules.hits(lost, probes)
    return dict(
        caught=int(hits.sum()),
        openings=np.bincount(probes.ravel() // 8, minlength=16).tolist(),
        conditions=np.bincount(probes.ravel() % 8, minlength=8).tolist(),
    )


def sweep(train, boards, words, observed, rates, rich):
    """Include the settings explored on this historical comparison, including poor ones."""
    tuning = []
    for loss in ("ratio", "excess"):
        for penalty in (1, 25, 100):
            reg = rules.correct(train, boards, rates, rich, penalty, scale=loss)
            tuning.append((reg, dict(target=loss, penalty=penalty, caught=[0] * 5)))
    steps = [0.125, 0.25, 0.5, 1.0, 2.0]
    for i in range(0, len(words), 256):
        rows = slice(i, i + 256)
        w = words[rows]
        status = observed[rows, 0]
        lost = rules.changes(observed[rows])[0]
        prior = rates.conditional(w, status, rich=rich)[0]
        for reg, entry in tuning:
            delta = reg.predict(w, status)
            for j, weight in enumerate(steps):
                score = prior * np.exp(np.clip(weight * delta[:, None, :], -4.0, 4.0))
                entry["caught"][j] += tally(status, lost, score)["caught"]
    return dict(gain=steps, rows=[d for _, d in tuning])


def pilot():
    names, values = training()
    train, words = names[: p.TRAIN], names[p.TRAIN :]
    boards, observed = values[: p.TRAIN], values[p.TRAIN :]
    rates = rules.estimate(train, boards)
    status = observed[:, 0]
    lost = rules.changes(observed)[0]
    table = p.tabulate(train, boards > 0)
    risk = table.rates(*p.keys(words))[0]
    # Removing information about the proposed edit is a diagnostic on this
    # population. A global average uses all *unmodified* draft codes.
    n = len(words)

    def apply(q):
        return tally(status, lost, np.broadcast_to(q, (n, 48, 128)))

    estimates = dict(
        conditional=apply(risk),
        without_action=apply(risk.mean(1, keepdims=True)),
        most_at_risk=apply(risk.max(1, keepdims=True)),
        overall=apply(risk.mean((0, 1))),
        action_id=apply(risk.mean(0)),
    )
    # A diagnostic on this particular class of multiplicative corrections.
    # The following curve uses the answers. It can never compete as a policy.
    current = status > 0
    adjustment = np.log(lost.mean(1) + rules.SMALL) - np.log(risk.mean(1) + rules.SMALL)
    visible = [
        apply(risk * np.exp(np.clip(x * adjustment[:, None], -4.0, 4.0)))["caught"]
        for x in (0.125, 0.25, 0.5, 1.0, 2.0)
    ]
    uptake = []
    for shrink in (0, 0.5, 2, 5, 20, 100):
        # In the exploratory zero case use the pooled estimate at one
        # percent weight wherever the class-specific frequency is zero.
        current_hits = 0
        for i in range(0, n, 256):
            batch = slice(i, i + 256)
            rows = words[batch]
            obs = status[batch]

            chance = rates.conditional(rows, obs, shrink=shrink)[0]
            if shrink == 0:
                chance = np.where(chance > 0, chance, risk[batch] * 0.01)
            simple = rates.conditional(rows, obs, rich=False)[0]
            if not np.array_equal(simple, np.where(obs[:, None] > 0, risk[batch], 0)):
                raise ValueError("The binary report must reproduce the original risk table")
            current_hits += tally(obs, lost[batch], chance)["caught"]
        uptake.append(dict(pooled_weight=shrink, caught=current_hits))
    avg = np.mean(lost.sum(2) / current.sum(1)[:, None])
    return dict(
        version="inspection-pilot-1",
        limits="development",
        original=digest(p.old.TRAINING),
        history=PLAN,
        verification=REPORT,
        code={q.__name__: digest(Path(q.__file__)) for q in (rules, p, p.s, old)},
        pilot=digest(Path(__file__)),
        training=exposure(boards),
        evaluation=exposure(observed),
        uniform_rate=round(float(avg), 12),
        estimates=estimates,
        pooling=uptake,
        oracle_log_ratio=visible,
        binary=sweep(train, boards, words, observed, rates, False),
        margins=sweep(train, boards, words, observed, rates, True),
    )
