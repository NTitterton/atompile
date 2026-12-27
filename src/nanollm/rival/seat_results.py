"""Pair static load responses by design lineage, installation, and load sign."""

from __future__ import annotations

import math
import statistics
from collections import Counter

from . import loading as ex


def spread(series):
    if not series:
        return None
    if not all(math.isfinite(v) for v in series):
        raise ValueError("Nonfinite observation")
    return dict(low=min(series), median=statistics.median(series), high=max(series))


def subset(rows):
    """Count both signs together. Retain unsolved positions in the denominator."""
    if not rows or len(rows) % 2:
        raise ValueError("Incomplete sign pair")
    for r in rows:
        if r["accepted"] == bool(r["failed"]) or r["status"] not in (
            "unseated",
            "contact",
            "measured",
        ):
            raise ValueError("Different observation or pass flag")
    live = [r for r in rows if r["status"] == "measured"]
    good = [r for r in live if r["accepted"]]
    yes = [r["accepted"] for r in rows]
    return dict(
        positions=len(rows),
        status=dict(Counter(r["status"] for r in rows)),
        accepted=sum(yes),
        both=sum(a and b for a, b in zip(yes[::2], yes[1::2], strict=True)),
        failed=dict(Counter(k for r in rows for k in r["failed"])),
        measured=dict(
            evaluations=sum(r["evaluations"] for r in live),
            max_slope_error_pn_nm=max((r["slope_error_pn_nm"] for r in live), default=None),
            max_free_ev_a=max((r["settled"]["free_ev_a"] for r in live), default=None),
            peak_site_displacement_a=spread([r["movement"]["maximum_a"] for r in live]),
            max_core_error_pn_nm=max(
                (r["settled"]["core_error_pn_nm"] for r in live), default=None
            ),
        ),
        successful_only=dict(
            rigid_nn=spread([r["rigid"]["resultant_nn"] for r in good]),
            loaded_nn=spread([r["settled"]["resultant_nn"] for r in good]),
            delta_nn=spread(
                [r["settled"]["resultant_nn"] - r["rigid"]["resultant_nn"] for r in good]
            ),
            abs_rotation_teeth=spread([abs(r["delta_teeth"]) for r in good]),
            angle_slope_pn_nm_rad=spread([r["curvature_pn_nm_rad"] for r in good]),
        ),
    )


def difference(left, right):
    a = b = c = d = 0
    deltas = []
    for x, y in zip(left, right, strict=True):
        if x["accepted"] and y["accepted"]:
            a += 1
            deltas.append(x["settled"]["resultant_nn"] - y["settled"]["resultant_nn"])
        elif x["accepted"]:
            b += 1
        elif y["accepted"]:
            c += 1
        else:
            d += 1
    return dict(
        both=a, first_only=b, second_only=c, neither=d, force_delta_on_common_nn=spread(deltas)
    )


def analysis(study, results):
    observed = {}
    for job, r in zip(study["jobs"], results, strict=True):
        key = job["core"], job["candidate"], job["installation"], job["sign"]
        if key in observed:
            raise ValueError("Duplicate observation")
        observed[key] = r
    config = ex.cfg()["installations"]
    arms = study["arms"]
    index = study["indices"]
    if any(len(arms[tag]) != 3 for tag in ("league", "direct")):
        raise ValueError("Missing fitted design")
    widths = [(config["core_a"], config["count"]), (config["alternate_a"], config["repeat"])]

    def series(tag, condition, core, n):
        out = []
        for k in arms.get(tag, [tag]):
            j = index[k][condition]
            out.extend(observed[core, j, i, s] for i in range(n) for s in config["directions"])
        return out

    labels = list(dict.fromkeys([*arms, *index]))
    supports = {}
    for core, n in widths:
        comparison = {}
        for tag in labels:
            chosen = series(tag, "chosen", core, n)
            intact = series(tag, "intact", core, n)
            comparison[tag] = dict(
                chosen=subset(chosen),
                intact=subset(intact),
                chosen_vs_intact=difference(chosen, intact),
            )
        supports[str(core)] = dict(
            designs=comparison,
            league_vs_direct=difference(
                series("league", "chosen", core, n), series("direct", "chosen", core, n)
            ),
        )
    short = config["repeat"]

    def wider(tag):
        return difference(*(series(tag, "chosen", w, short) for w, n in reversed(widths)))

    return dict(
        unique=subset_physical(results),
        supports=supports,
        wide_vs_original_radius={t: wider(t) for t in labels},
    )


def subset_physical(results):
    live = [r for r in results if r["status"] == "measured"]
    return dict(
        jobs=len(results),
        states=sum(
            0 if r["status"] == "unseated" else 1 + (r["status"] == "measured") for r in results
        ),
        status=dict(Counter(r["status"] for r in results)),
        evaluations=sum(r["evaluations"] for r in live),
        accepted=sum(r["accepted"] for r in live),
        failures=dict(Counter(k for r in results for k in r["failed"])),
        worst_slope_error_pn_nm=max([r["slope_error_pn_nm"] for r in live], default=None),
        maximum_bare_error_nn=max([r["settled"]["bare_error_nn"] for r in live], default=None),
        maximum_bare_error_pn_nm=max(
            [r["settled"]["bare_error_pn_nm"] for r in live], default=None
        ),
    )
