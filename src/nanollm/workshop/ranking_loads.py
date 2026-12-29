"""Load all ranking decisions and their raw scores before any test solve."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from atompile import ranking_choices as c
from atompile.fetch import digest

from . import ranking_menus as k

a = k.a
LOGITS = Path("reports/ranking-logits.json.gz")
MENUS = "ef1e0df6078103f825e2bdfe67c899c30eabc8f181391ec66589b145aeb17a45"


def assignment(training, obs, doc, data):
    views = set(c.VIEWS)
    if (
        doc["version"] != "ranking-inference-v1"
        or doc["protocol"] != k.PIN
        or training["protocol"] != k.PIN
        or training["menus"] != MENUS
        or doc["menus"] != MENUS
        or doc["observations"] != k.q.fingerprint(obs)
        or doc["payload"] != k.q.fingerprint(data)
        or any(set(obj) != views for obj in (doc["views"], doc["runs"], doc["duplicates"], data))
        or c.controls(obs, training) != doc["controls"]
    ):
        raise ValueError("Different inputs, decisions or controls")
    for name in c.RULES:
        c.prior.indices(doc["controls"][name], len(obs), 6)
    expected_order = k.q.fingerprint([c.rank.ordering(o) for o in obs])
    for view in c.VIEWS:
        run = doc["runs"][view]
        prefix = run["prefix"]["plan"]
        costs = prefix["tokens"]
        dup = c.duplicates(obs, view)
        total = len(obs) * (1 if view == "original" else 6)
        if (
            any(
                run[key] != doc[key]
                for key in ("source", "menus", "fit", "protocol", "observations")
            )
            or doc["duplicates"][view] != dup
            or prefix["observations"] != doc["observations"]
            or costs["unique"] != total - sum(len(v) - 1 for v in dup)
            or costs["rows" if view == "original" else "requests"] != total
            or (
                view != "original"
                and (costs["mapping"] != expected_order or prefix["view"] != view)
            )
            or (view == "original" and prefix["mode"] != "original")
            or prefix["microbatch"] != (1 if view == "original" else 6)
            or prefix["final_batch"] != 1
        ):
            raise ValueError("Different prompt record")
        c.policies(view, obs, data[view], doc["views"][view])


def sealed(pin):
    if not pin or not k.DECISIONS.is_file() or digest(k.DECISIONS) != pin:
        raise ValueError("Publish all choices first")
    training = k.read(k.FIT)
    proposed = k.read(k.DECISIONS)
    if proposed["fit"] != digest(k.FIT) or training["original"] != digest(a.FIT):
        raise ValueError("Unverified fits")
    rows = k.load(MENUS)
    data = k.q.read(LOGITS)
    obs = [c.game.observe(row) for row in rows]
    assignment(training, obs, proposed, data)
    return rows, training, proposed, data


def receipt(pin, rows, data):
    if not rows or len({m["id"] for m in rows}) != len(rows):
        raise ValueError("Expected one record per parent")
    seen = {}
    checks = {}
    for row, item in zip(rows, data, strict=True):
        a.validate(row, item)
        for d in item["points"]:
            if seen.setdefault(d["carbon_sha256"], d) != d:
                raise ValueError("Unequal repeated solutions")
            for key, x in d["checks"].items():
                checks[key] = (min if key == "min_pivot" else max)(checks.get(key, x), x)
    if len(seen) != 7 * len(rows):
        raise ValueError("Repeated drawing")
    return dict(
        version="ranking-measurements-v1",
        protocol=k.PIN,
        menus=MENUS,
        choices=pin,
        payload=k.q.fingerprint(data),
        rows=len(rows),
        drawings=len(seen),
        loads=len(seen) * 16,
        extremes=checks,
        source={
            **a.sources(),
            k.__name__: digest(Path(k.__file__)),
            c.__name__: digest(Path(c.__file__)),
            __name__: digest(Path(__file__)),
        },
    )


def load(pin, rows):
    data = k.q.read(k.RECORDS)
    if k.c.encode(k.read(k.MEASURES)) != k.c.encode(receipt(pin, rows, data)):
        raise ValueError("Different evaluation responses")
    return [a.validate(r, d) for r, d in zip(rows, data, strict=True)]


def regressions(training):
    """Use the old training split only, as specified for the two controls."""
    rows = a.menus("train")
    obs = [c.game.observe(row) for row in rows]
    measurements = a.load("train", rows)
    bits = [
        c.game.outcomes(a.validate(row, item)) for row, item in zip(rows, measurements, strict=True)
    ]
    for name, cls in [("ridge", c.game.Rules), ("ordinal", c.rank.Ordinal)]:
        if not np.allclose(cls(obs, bits).weights, training[name], rtol=0, atol=1e-10):
            raise ValueError("Unexpected regression")
