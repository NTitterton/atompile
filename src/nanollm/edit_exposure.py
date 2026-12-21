"""Remove an estimated sampling bias from the first two fields of one assembly prediction."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from atompile.fetch import digest
from atompile.tasks import seed
from nanollm.gears.tournament import fingerprint
from nanollm.synthesis import space, teachers

MODELS = ("supervised", "self_play")
VARIANTS = ("original", "adjusted", "uniform")


def mixture(a, b):
    """Teacher slot probability of each edit pair, ignoring duplicate redraws."""
    if any(not codes or sorted(set(codes)) != list(codes) or codes[0] != 0 for codes in (a, b)):
        raise ValueError("Expected two ordered code lists beginning with the intact gear")
    n, m = len(a), len(b)
    q = np.full((n, m), 20.0 / (n * m))
    q[0, 0] += 4.0
    q[0, :] += 4.0 / m
    q[:, 0] += 4.0 / n
    return q / 32


def choices(menus, scores, key):
    if len(menus) != 5 or len(scores) != 5:
        raise ValueError("Expected all five fields")
    raw = []
    for codes, score in zip(menus, scores, strict=True):
        a = np.asarray(score, dtype=np.float64)
        if (
            not codes
            or sorted(set(codes)) != list(codes)
            or a.shape != (len(codes),)
            or not np.isfinite(a).all()
            or np.any(a > 0.0)
            or abs(np.exp(a).sum() - 1) > 1e-5
        ):
            raise ValueError("Invalid assembly field")
        raw.append(codes[int(a.argmax())])
    q = mixture(*menus[:2])
    # Compute a joint maximum. Dividing the two marginals separately would
    # discard the dependence induced by the slots that keep both gears.
    corrected = np.add.outer(np.asarray(scores[0], float), np.asarray(scores[1], float)) - np.log(q)
    i, j = np.unravel_index(int(corrected.argmax()), corrected.shape)
    rng = np.random.default_rng(seed("edit-exposure/v1/" + key))
    return dict(
        original=raw,
        adjusted=[menus[0][i], menus[1][j], *raw[2:]],
        uniform=[int(rng.choice(menu)) for menu in menus[:2]] + raw[2:],
    )


def recording(spec, recording):
    from nanollm.replay import Recorded, groups
    from nanollm.synthesis import questions
    from nanollm.synthesis.design import validate

    domain = space.Domain()
    req = validate(spec)
    ref = domain.measure((req, space.CENTER, {}, 2, 0.02))
    prompt = questions.prompt(req, ref)
    policy = Recorded.open(recording, "assembly", spec)
    menus = domain.choices(req.window.pair)
    fields = policy.validate(prompt, groups(menus))
    return choices(menus, [f["logp"] for f in fields], fingerprint(spec))


def distribution(source, base, domain, requests):
    data = teachers.load(source)
    if (
        data["version"] != "assembly-edit-exposure-v1"
        or data["selection"] != digest(base / "locked.json")
        or data["evaluation"] != digest(base / "test/recipe.json")
        or data["code"] != digest(Path("scripts/edit_predictions.py"))
        or data["replay"] != teachers.load(base / "test-parity.json")
        or not data["replay"]
        or any(s["relative_error"] != 0 for s in data["replay"])
        or data["menus"]
        != {r.window.pair: [list(g) for g in domain.choices(r.window.pair)] for r in requests}
        or data["sha256"] != fingerprint(dict(menus=data["menus"], values=data["values"]))
    ):
        raise ValueError("Predictions do not match the frozen assembly experiment")
    rows = []
    for idx, (item, req) in enumerate(zip(data["values"], requests, strict=True)):
        if item["request"] != req.record():
            raise ValueError("Changed request")
        menu = data["menus"][req.window.pair]
        row = {}
        for model in MODELS:
            # Give both model checkpoints the same uniform control codes.
            proposals = choices(menu, item[model], str(idx))
            for label in VARIANTS:
                row[model + "_" + label] = proposals[label]
        rows.append(row)
    return rows
