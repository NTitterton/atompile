"""CPU access to paired prompts, local contact tables and complete trial menus."""

from __future__ import annotations

import re
from itertools import islice

import numpy as np

from . import feedback_results as score
from . import guide, tables
from . import pair_tables as prior
from .shim_results import rows
from .snapshot import Snapshot

api, m, g = score.api, score.m, score.g
q, K, W = prior.q, prior.K, prior.W
train = prior.source.REQUESTS["train"]
ROOT = tables.DEFAULT / "load-feedback"
COUNTS = {k: prior.COUNTS[k] for k in ("rotors", "edits", "layouts", "excluded")}
SIZES = dict(train=len(train), test=api.QUESTIONS)
COUNTS.update(
    games=SIZES,
    trials={part: W * n for part, n in SIZES.items()},
    checks=SIZES,
    panels={"test": len(api.JOBS) * api.c.ANGLES},
    decisions={"test": sum(len(m.columns(p)) for p in m.VIEWS) * api.QUESTIONS},
)


def evidence(root=ROOT, *, sha256=None):
    if sha256 is None:
        sha256 = guide.read()["editions"].get("load-feedback", {}).get("manifest")
    if type(sha256) is not str or not re.fullmatch("[a-f0-9]{64}", sha256):
        raise ValueError("Supply a trusted Load Feedback digest")
    db = Snapshot(root, sha256=sha256)
    if db.counts != COUNTS:
        raise ValueError("Incomplete Load Feedback archive")
    return db


def request(part, i):
    if part not in SIZES:
        raise ValueError("Expected train or test")
    return (train if part == "train" else api.REQUESTS)[api.g.integer(i, SIZES[part])]


def question(part, i, p, blocked):
    task = request(part, i)
    if part == "train":
        row = prior.question(part, i, p, blocked)
    else:
        if p.phases != 2:
            raise ValueError("Expected two angular grids")
        est, _ = g.guess(p, blocked)
        idx = api.incumbent(p, est)
        row = dict(
            id=i,
            site=task.site,
            band=task.band,
            span_mA=task.span,
            axial_mA=task.axial,
            register=task.register,
            loads=list(task.loads),
            **p.pack(),
            prompt=g.prompt(task, p, est),
            incumbent=idx,
            word=q.encode(g.catalog(p.draft)[idx]),
            cost=est[idx].tolist(),
        )
    return dict(**row, informed=api.render(task, p, blocked, informed=True))


def unpack(part, i, row, blocked):
    p = q.Feedback.unpack({k: row[k] for k in ("draft", "phases", "costs")})
    if row != question(part, i, p, blocked):
        raise ValueError("Unexpected input, incumbent or prompt")
    return p


def observe(db, part, i, blocked=None):
    """Check the observation without opening any trial costs or player decisions."""
    request(part, i)
    if blocked is None:
        blocked = prior.source.w.exclusions(db)
    (row,) = prior.read(db, "games", part, i, 1)
    return unpack(part, i, row, blocked)


def trial(db, part, i, blocked=None):
    if blocked is None:
        blocked = prior.source.w.exclusions(db)
    p = observe(db, part, i, blocked)
    (check,) = prior.read(db, "checks", part, i, 1)
    return prior.recover(i, p, blocked, prior.read(db, "trials", part, i * W, W), check)


def rounds(db, part, blocked=None):
    request(part, 0)
    if blocked is None:
        blocked = prior.source.w.exclusions(db)
    tests = iter(rows(db, "trials", part))
    for i, row, check in zip(
        range(SIZES[part]), rows(db, "games", part), rows(db, "checks", part), strict=True
    ):
        obs = unpack(part, i, row, blocked)
        yield prior.recover(i, obs, blocked, list(islice(tests, W)), check)
    if next(tests, None) is not None:
        raise ValueError("Extra trial rows")


def panel(db, site, phase):
    """Restore a single 256-angle table with its measured phase, 1 or 3."""
    api.head(site, phase)
    scopes = []
    parts = []
    width = len(api.LOADS)
    offset = api.JOBS.index((site, phase)) * api.c.ANGLES
    for batch in db.batches("panels", "test", offset=offset, take=api.c.ANGLES):
        if batch.schema.names != ["site", "phase", "angle", "teeth", "ticks"] or any(
            x.null_count for x in batch.columns
        ):
            raise ValueError("Incomplete panel data")
        u, v, angles, local, values = batch.columns
        n = len(u)
        if (
            not n
            or u.to_pylist() != [site] * n
            or v.to_pylist() != [phase] * n
            or angles.to_pylist() != list(range(len(scopes), len(scopes) + n))
        ):
            raise ValueError("Incorrect site, angle or phase")
        current = [tuple(t) for t in local.to_pylist()]
        ticks = values.flatten()
        if (
            str(ticks.type) != "int32"
            or ticks.null_count
            or any(len(x) > 4 for x in current)
            or np.diff(values.offsets.to_numpy()).tolist() != [width * 4 ** len(s) for s in current]
        ):
            raise ValueError("Wrong tick counts")
        scopes.extend(current)
        parts.append(ticks.to_numpy().reshape(-1, width))
    if len(scopes) != api.c.ANGLES:
        raise ValueError("Incomplete panel")
    return api.Responses(
        site, phase, tuple(scopes), np.concatenate(parts).astype("<i4", copy=False)
    )


def submissions(picks, values):
    """One row per raw output vector. The base rows show the unadjusted actions."""
    for i in range(m.N):
        for prompt in m.VIEWS:
            for label in m.columns(prompt):
                attack = label in m.TESTERS
                k = label if label != "base" else "raw/" + prompt
                yield dict(
                    id=i,
                    view=prompt,
                    player=label,
                    logits=values[prompt][label][i].tolist(),
                    word=None if attack else picks["words"][k][i],
                    action=None if attack else picks["actions"][k][i],
                    load_index=picks["testers"][k][i] if attack else None,
                )


def decisions(db, probes, blocked, library):
    """Recover every submitted score and rerun both players before opening test trials."""
    scores = {
        p: {k: np.empty((m.N, width), dtype="<f4") for k, width in m.columns(p).items()}
        for p in m.VIEWS
    }
    records = iter(rows(db, "decisions", "test"))
    for i in range(m.N):
        for p in m.VIEWS:
            for k, width in m.columns(p).items():
                row = next(records, None)
                if (
                    row is None
                    or (row["id"], row["view"], row["player"]) != (i, p, k)
                    or len(row["logits"]) != width
                ):
                    raise ValueError("Missing or reordered player decisions")
                scores[p][k][i] = row["logits"]
    if next(records, None) is not None:
        raise ValueError("Extra decisions")
    picks = m.decode(scores, probes, blocked, library)
    rates = m.verify(picks, probes, blocked, library)
    expected = submissions(picks, scores)
    if any(a != b for a, b in zip(expected, rows(db, "decisions", "test"), strict=True)):
        raise ValueError("Changed action or tester choice")
    return picks, rates, scores


def replay(db):
    """Grade all crossings entirely from the published tables."""
    blocked = prior.source.w.exclusions(db)
    ref = prior.library(list(rounds(db, "train", blocked)), blocked)
    probes = [unpack("test", i, row, blocked) for i, row in enumerate(rows(db, "games", "test"))]
    picks, probs, values = decisions(db, probes, blocked, ref)
    actual = [
        score.measure(r.index, r.probe, r.outcomes, picks) for r in rounds(db, "test", blocked)
    ]
    return score.grade(actual, probes, blocked, picks, probs), picks, values, actual
