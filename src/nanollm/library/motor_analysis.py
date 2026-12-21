"""Deployment contrasts on measured torque-driven outcomes, preserving request pairing."""

from __future__ import annotations

import math
from collections import Counter

import numpy as np

from nanollm.synthesis import space

from . import analysis, motor_score

ACTIONS = ("powered", "prescribed", "supervised", "self_play", "center", "fixed", "restricted")
METRICS = ("credit", "passed", "all_pass", "utility", "delivery", "low_force", "peak", "edited")
PRIMARY = "powered_vs_prescribed"


def measure(block, decisions):
    choices = decisions["actions"]
    req = space.Request.read(block["request"])
    if (
        block["index"] != decisions["index"]
        or block["request"] != decisions["request"]
        or block["programs"] != decisions["programs"]
        or len(block["programs"]) != 16
        or set(choices) != set(ACTIONS)
        or any(type(i) is not int or not 0 <= i < 16 for i in choices.values())
    ):
        raise ValueError("Wrong measured program menu or policy")
    rows = []
    for codes, raw, obs in zip(
        block["programs"], block["trials"], motor_score.ratings(block, req), strict=True
    ):
        if len(raw) != 4:
            raise ValueError("Incomplete operating panel")
        passes = [int(r["admissible"]) for r in obs]
        peaks = [r["peak_reaction_nn"] for r in raw if r["status"] != "unseated"]
        value = dict(
            credit=math.fsum(r["credit"] for r in obs) / 4,
            passed=sum(passes) / 4,
            all_pass=int(all(passes)),
            utility=space.robustness(obs),
            delivery=math.fsum(r["delivery_fraction"] for r in obs if r["admissible"]) / 4,
            low_force=sum(v <= req.support for v in peaks) / 4,
            # The conditional peak is ratio-of-sums in summary. Never credit an unseated design.
            peak=math.fsum(peaks),
            engaged=len(peaks),
            edited=int(any(codes[:2])),
            **dict(zip(analysis.LABELS, passes, strict=True)),
        )
        rows.append(value)
    oracle = max(range(16), key=lambda i: (rows[i]["credit"], rows[i]["utility"]))
    out = {m: rows[i] for m, i in dict(choices, oracle=oracle).items()}
    out["uniform"] = {k: math.fsum(r[k] for r in rows) / 16 for k in rows[0]}
    return out


def summary(data):
    out = {}
    for label, records in data.items():
        n = len(records["credit"])
        p = records["passed"]
        engaged = records["engaged"].sum()
        out[label] = dict(
            windows=n,
            conditions=4 * n,
            passes=float(4 * p.sum()),
            panels=float(records["all_pass"].sum()),
            mean_engaged_peak_nn=float(records["peak"].sum() / engaged) if engaged else None,
            engaged=float(engaged),
            **{k: float(records[k].mean()) for k in METRICS if k != "peak"},
            by_condition={k: float(records[k].sum()) for k in analysis.LABELS},
        )
    return out


def common(boards, decisions, a, b):
    paired = []
    first = [0, 0]
    for row in boards:
        ids = decisions[row["index"]]["actions"]
        if a not in ids or b not in ids:
            raise ValueError("Need two deterministic choices for common successes")
        x, y = (row["trials"][ids[m]] for m in (a, b))
        for left, right in zip(x, y, strict=True):
            if left["admissible"] and right["admissible"]:
                paired.append((left, right))
            elif left["admissible"]:
                first[0] += 1
            elif right["admissible"]:
                first[1] += 1
    out = dict(shared=len(paired), only=first)
    for field in (
        "delivery_fraction",
        "load_work_ev",
        "work_vs_ideal",
        "peak_reaction_nn",
        "mount_heat_ev",
    ):
        out[field] = (
            [math.fsum(t[j][field] for t in paired) / len(paired) for j in range(2)]
            if paired
            else None
        )
    return out


def evaluate(plan, cfg, boards, decisions, *, intervals=True):
    if not boards or len(set(x["index"] for x in boards)) != len(boards):
        raise ValueError("Missing or repeated operating windows")
    reqs = [space.Request.read(x["request"]) for x in boards]
    data = [measure(b, decisions[b["index"]]) for b in boards]
    values = {
        m: {k: np.array([r[m][k] for r in data], dtype=float) for k in data[0][m]} for m in data[0]
    }
    if not all(np.isfinite(v).all() for fields in values.values() for v in fields.values()):
        raise ValueError("Non-finite test comparison")
    out = dict(overall=summary(values))
    if not intervals:
        return out
    sample = analysis.samples(dict(cfg, bootstrap=plan["bootstrap"]), reqs)
    out["paired"] = {}
    for a, b in plan["contrasts"]:
        result = {
            k: analysis.contrast(values[a][k], values[b][k], sample, plan["bootstrap"]["interval"])
            for k in ("credit", "passed", "all_pass", "utility", "delivery")
        }
        if a in ACTIONS and b in ACTIONS:
            result["common"] = common(boards, decisions, a, b)
        out["paired"][a + "_vs_" + b] = result
    failure = {}
    for arm in ACTIONS:
        count = Counter()
        for b in boards:
            j = decisions[b["index"]]["actions"][arm]
            for r in b["trials"][j]:
                count.update(r["failures"])
        failure[arm] = dict(count)
    out["failures"] = failure
    return out


def refinement(plan, cfg, boards, repeated, decisions):
    subset = []
    changes = {m: [0, 0] for m in (*ACTIONS, "all_programs")}
    expected = list(range(plan["refine"]["slot"], len(boards), plan["refine"]["stride"]))
    if [b["index"] for b in repeated] != expected:
        raise ValueError("Unexpected half-step coverage")
    for r in repeated:
        i = r["index"]
        original = boards[i]
        if (
            any(
                original[k] != r[k]
                for k in ("index", "request", "pitches", "conditions", "programs")
            )
            or r["dt"] * 2 != original["dt"]
        ):
            raise ValueError("Half-step sensitivity changed operating conditions")
        subset.append(original)
        for m, pair in changes.items():
            ids = range(len(r["programs"])) if m == "all_programs" else [decisions[i]["actions"][m]]
            for j in ids:
                x, y = original["trials"][j], r["trials"][j]
                for a, b in zip(x, y, strict=True):
                    if a["admissible"] != b["admissible"]:
                        pair[int(b["admissible"])] += 1
    return dict(
        original=evaluate(plan, cfg, subset, decisions, intervals=False)["overall"],
        half=evaluate(plan, cfg, repeated, decisions, intervals=False)["overall"],
        lost_gained=changes,
    )


def summarize(plan, cfg, boards, repeated, decisions):
    if len(decisions) != 128 or [r["index"] for r in boards] != list(range(128)):
        raise ValueError("Missing test boards")
    meshes = {
        name: [b for b in boards if b["request"]["window"]["pair"] == name]
        for name in ("S8-S8", "S8-S16", "S16-S16", "S16-S8")
    }
    if any(len(v) != 32 for v in meshes.values()):
        raise ValueError("Unbalanced test meshes")
    familiar = evaluate(
        plan, cfg, [b for b in boards if b["request"]["window"]["pair"] != "S16-S8"], decisions
    )
    return dict(
        primary=familiar["paired"][PRIMARY]["credit"],
        familiar=familiar,
        by_mesh={
            k: evaluate(plan, cfg, v, decisions, intervals=(k == "S16-S8"))
            for k, v in meshes.items()
        },
        resolution=refinement(plan, cfg, boards, repeated, decisions),
    )


def speed_control(cfg, plan, boards, decisions, motion):
    """Secondary cross-over using the independent prescribed-speed test records."""
    from nanollm.gears.tournament import fingerprint

    source = {}
    for row in motion:
        j = row["candidate"]
        if row["method"] == "additional":
            if j < 16:
                raise ValueError("Incorrect out-of-library index")
            continue
        key = (row["request_id"], j, row["challenge"])
        if key in source or row["method"] != "library" or not 0 <= j < 16:
            raise ValueError("Duplicated controls or wrong method")
        source[key] = row
    reqs = []
    rows = []
    for b, item in zip(boards, decisions, strict=True):
        q = space.Request.read(b["request"])
        familiar = q.window.pair != "S16-S8"
        if familiar:
            reqs.append(q)
        rid = fingerprint(b["request"])
        outcomes = []
        for j, p in enumerate(b["programs"]):
            results = []
            for t, raw in enumerate(b["trials"][j]):
                r = source.pop((rid, j, t))
                case = raw["request"]
                if (
                    r["codes"] != space.program_codes(p)
                    or r["driver_start"] != case["start"]
                    or r["follower_start"] != raw["clock"]
                    or r["load_pn_nm"] != case["loads"][0]
                    or r["pitch_ps"] != case["pitch_ps"]
                    or r["support_nn"] != q.support
                    or r["cold_start"] != raw["cold"]
                    or r["sigma_multiplier"] != case["scale"]
                    or r["span_angstrom"] != raw["span_angstrom"]
                    or r["axial_angstrom"] != raw["axial_angstrom"]
                    or r["requested_pitches"] != raw["pitches"]
                ):
                    raise ValueError("Prescribed and powered conditions differ")
                results.append(r)
            outcomes.append(results)
        if familiar:
            rows.append({a: outcomes[item["actions"][a]] for a in ("powered", "prescribed")})
    if source or len(rows) != 96:
        raise ValueError("Incomplete speed-controlled comparison")
    draws = analysis.samples(dict(cfg, bootstrap=plan["bootstrap"]), reqs)

    def assess(r, key):
        if key == "passes":
            return sum(t["admissible"] for t in r) / 4
        if key == "utility":
            return r[0]["episode_utility"]
        return math.fsum(t["delivery_fraction"] for t in r if t["admissible"]) / 4

    result = {}
    for k in ("passes", "delivery", "utility"):
        a, b = (np.array([assess(r[arm], k) for r in rows]) for arm in ("powered", "prescribed"))
        result[k] = dict(
            powered=float(a.mean()),
            prescribed=float(b.mean()),
            **analysis.contrast(a, b, draws, plan["bootstrap"]["interval"]),
        )
    return result
