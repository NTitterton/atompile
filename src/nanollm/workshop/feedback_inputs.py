"""Expose only the draft and 48 single-edit costs at new placements."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from atompile.fetch import digest

from . import feedback_queries as q

m, b = q.grid, q.b
api, c = m.api, m.c
OBS = Path("reports/load-feedback-singles.json.gz")
REPORT = Path("reports/load-feedback-inputs.json")
TOKENS = Path("reports/load-feedback-tokens.json")
TREATMENTS = ("plain", "informed")


def source():
    return {**m.prior.source(), **b.a.modules(q, m, api), __name__: digest(Path(__file__))}


def independent(panels, draft):
    """Index 49 drawings in physical order, without expanding any two-edit cost."""
    words = [draft]
    for j, x in enumerate(draft):
        for cut in "0123":
            if cut != x:
                words.append(draft[:j] + cut + draft[j + 1 :])
    digits = np.array([list(s) for s in words], dtype=np.int64)
    if digits.shape != (49, 16) or not np.all(
        np.count_nonzero(digits[1:] != digits[0], axis=1) == 1
    ):
        raise ValueError("Expected 48 distinct substitutions")
    total = np.zeros((49, len(api.LOADS)), dtype=np.int64)
    for panel in reversed(panels):
        start = 0
        for scope in panel.sites:
            stride = 4 ** np.arange(len(scope) - 1, -1, -1, dtype=np.int64)
            index = digits[:, scope] @ stride
            value = panel.ticks[start + index].astype(np.int64)
            cost = np.where(value < -c.MAX, c.MISS, np.clip(value, -c.CLIP, c.CLIP))
            total += cost**2
            start += 4 ** len(scope)
        if start != len(panel.ticks):
            raise ValueError("Unexpected angle table")
    return total


def at_site(panels, draft):
    feedback = api.observe(panels, draft)
    check = independent(panels, draft)
    if len(feedback) != api.BANDS or any(
        p.pack()["costs"] != check[:, 2 * j : 2 * j + 8].tolist() for j, p in enumerate(feedback)
    ):
        raise ValueError("Inconsistent initial measurements")
    return feedback


def stamp(rows):
    return b.a.stamp([x.pack() for x in rows])


def check(rows, drawings):
    if (
        len(rows) != api.QUESTIONS
        or len(drawings) != 8
        or any(
            p.phases != 2 or p.draft != drawings[r.register]
            for r, p in zip(api.REQUESTS, rows, strict=True)
        )
    ):
        raise ValueError("Unmatched observation order or draft")
    for i in range(api.SITES):
        probes = rows[i * api.BANDS : (i + 1) * api.BANDS]
        if any(
            not np.array_equal(a.costs[:, :, 2:], d.costs[:, :, :-2])
            for a, d in zip(probes[:-1], probes[1:], strict=True)
        ):
            raise ValueError("Inconsistent overlapping bands")
    return rows


def record(root, pin, *, verify):
    """Require both contact traversals before making the initial costs public."""
    tables = m.s.verify_file(m.TABLES, pin)
    if tables != m.collect(root, q.PLAN):
        raise ValueError("Different signed tables")
    drawings = m.s.verify_file(m.PLAN, q.PLAN)["drawings"]
    rows = {}
    for i in range(api.SITES)[:: -1 if verify else 1]:
        panels = [m.read(root, (i, phase)) for phase in api.PHASES]
        if verify:
            panels.reverse()
        rows[i] = at_site(panels, drawings[i % 8])
    probes = check([p for i in range(api.SITES) for p in rows[i]], drawings)
    raw = b.seal([p.pack() for p in probes], OBS, verify)
    info = dict(
        version="load-feedback-singles-1",
        source=source(),
        plan=q.PLAN,
        tables=pin,
        raw=raw,
        probes=stamp(probes),
        questions=len(probes),
        drawings=drawings,
        drawings_per_question=49,
        signed_costs=49 * 8 * len(probes),
    )
    m.s.record(REPORT, info, verify)


def observations(pin):
    info = m.s.verify_file(REPORT, pin)
    if (
        info["version"] != "load-feedback-singles-1"
        or info["source"] != source()
        or info["raw"] != digest(OBS)
        or info["plan"] != q.PLAN
        or info["tables"] != digest(m.TABLES)
        or info["drawings"] != m.s.verify_file(m.PLAN, q.PLAN)["drawings"]
    ):
        raise ValueError("Unexpected observations")
    rows = check([api.q.Feedback.unpack(x) for x in b.restore(OBS)], info["drawings"])
    if stamp(rows) != info["probes"]:
        raise ValueError("Changed probe order")
    return rows


def context(ck, probes, pin, key, *, exhaustive=False):
    if key not in TREATMENTS:
        raise ValueError("Unknown treatment")
    return q.prepare(
        ck, "test", api.REQUESTS, probes, pin, informed=key == "informed", exhaustive=exhaustive
    )


def tokens(ck, pin, *, verify):
    probes = observations(pin)
    value = {key: context(ck, probes, pin, key, exhaustive=not verify)[2] for key in TREATMENTS}
    a, d = value.values()
    if (
        a["actions"] != d["actions"]
        or a["feedback"] != d["feedback"]
        or a["tokens"]["width"] != d["tokens"]["width"]
        or a["tokens"]["longest"] >= d["tokens"]["shortest"]
        or a["tokens"]["inputs"] == d["tokens"]["inputs"]
    ):
        raise ValueError("Unmatched treatments")
    m.s.record(TOKENS, value, verify)
