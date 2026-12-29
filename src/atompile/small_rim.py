"""Which minimum-diameter S8–H16 designs pass a cycle and a separate motion test?"""

from __future__ import annotations

import math
from collections import Counter
from itertools import product

from . import five_loads as loads
from . import regrow_results as elastic


def validate(cfg, plan):
    drawings = plan["drawings"]
    small = cfg["minimum_masks"]
    ref = cfg["reference_mask"]
    expected = {f"{m}.{name}" for m in [ref, *small] for name in cfg["bodies"]}
    if (
        set(drawings) != expected
        or len(expected) != 40
        or len(small) != 9
        or plan["bound"]["minimum"] != small
        or plan["bound"]["shapes"] != 187
        or round(plan["bound"]["diameter_A"], 8) != cfg["diameter_A"]
        or len({q["follower"] for q in drawings.values()}) != len(expected)
    ):
        raise ValueError("Different tooth inventory")
    mass0 = drawings[f"{ref}.reference"]["mass_mDa"]
    for uid, q in drawings.items():
        reference = drawings[f"{ref}." + q["name"]]
        new = q["mask"] in small
        if (
            uid != f"{q['mask']}.{q['name']}"
            or q["driver"] != reference["driver"]
            or q["deleted_intact_ids"] != reference["deleted_intact_ids"]
            or q["body_saving_mDa"] != reference["body_saving_mDa"]
            or type(q["mass_mDa"]) is not int
            or q["mass_mDa"] <= 0
            or q["mass_limits"]
            != [i for i in cfg["mass_limits_percent"] if 100 * q["mass_mDa"] <= i * mass0]
            or set(q["mounts"]) != set(cfg["mounts"] if new else ["fixed"])
            or q["mounts"]["fixed"]["span_A"] != cfg["span_A"]
            or new
            and q["diameters_A"][1] != plan["bound"]["diameter_A"]
            or not new
            and q["diameters_A"][1] <= plan["bound"]["diameter_A"]
        ):
            raise ValueError("Inconsistent design, size or budget")
        if new:
            delta = (reference["diameters_A"][1] - q["diameters_A"][1]) / 2
            if q["mounts"]["closer"]["span_A"] != cfg["span_A"] - delta:
                raise ValueError("Wrong adjusted spacing")
    return drawings


def cycles(drawings, fixture, prior, measurements):
    out = {}
    if set(prior) & set(measurements) or (set(prior) | set(measurements)) != set(drawings):
        raise ValueError("Missing or duplicated load test")
    for uid, q in drawings.items():
        previous = "closer" not in q["mounts"]
        if previous != (uid in prior):
            raise ValueError("Wrong reference trial")
        trial = dict(failure=None, readings=prior[uid]) if previous else measurements[uid]
        out[uid] = elastic.assess(fixture, trial)
    return out


def compare(left, right):
    """Right minus left on exactly matched motor, tooth, direction and start keys."""
    if not left or set(left) != set(right):
        raise ValueError("Different drive starts")
    yes = {k for k, v in left.items() if v}
    now = {k for k, v in right.items() if v}
    return dict(
        gained=len(now - yes),
        lost=len(yes - now),
        shared=len(yes & now),
        neither=len(left) - len(yes | now),
    )


def observations(drawings, spec, nominal, raw):
    index = spec["loads_pN_nm"].index(nominal)
    expected = {
        (step, uid, mount, tooth)
        for uid, q in drawings.items()
        for step, mount, tooth in product(spec["panels"], q["mounts"], spec["tooth_indices"])
    }
    output = {}
    for row in raw:
        key = tuple(row["key"])
        if len(key) != 4 or key not in expected or type(key[3]) is not int:
            raise ValueError("Different or repeated motion group")
        expected.remove(key)
        step, uid, mount, tooth = key
        sample = output.setdefault((uid, mount, step), {})
        steps = product(spec["drivers"], spec["conditions"])
        for (drive, start), entry in zip(steps, row["records"], strict=True):
            if (entry["drive"], entry["start"]) != (drive, start):
                raise ValueError("Mismatched motion labels")
            data = entry["result"]
            short = dict(key=[step, uid, index, tooth, drive, start], result=data)
            result = loads.measure(short, spec, drawings[uid]["moment_Da_A2"])
            result["output_eV"] = data["load_work_ev"] if result["ok"] else None
            result["status"] = data["status"]
            sample[tooth, drive, start] = result
    if expected:
        raise ValueError("Missing motion group")
    return output


def service(left, right):
    base = loads.paired(left, right)
    starts = sorted(left)
    passes = {k: left[k]["ok"] and right[k]["ok"] for k in starts}
    ok = [k for k in starts if passes[k]]
    floors = [min(left[k]["output_eV"], right[k]["output_eV"]) for k in ok]
    if len(ok) != base["passing_both"] or all(passes.values()) != (
        base["guaranteed_pN_nm"] is not None
    ):
        raise ValueError("Different qualifying starts")
    return dict(
        **base,
        qualified=all(passes.values()),
        first_ok=sum(left[k]["ok"] for k in starts),
        second_ok=sum(right[k]["ok"] for k in starts),
        first_status=dict(sorted(Counter(v["status"] for v in left.values()).items())),
        second_status=dict(sorted(Counter(v["status"] for v in right.values()).items())),
        minimum_shared_work_eV=min(floors, default=None),
        mean_work_with_zeros_eV=math.fsum(floors) / len(starts),
    ), passes


def drives(drawings, spec, points):
    coarse, fine = sorted(spec["panels"], key=spec["panels"].get, reverse=True)
    result, decisions = {}, {}
    for uid, q in drawings.items():
        out = result[uid] = {}
        for mount in q["mounts"]:
            rec = out[mount] = {}
            for name in loads.SERVICES:
                allowed = spec["drivers"] if name == "both" else [name]
                keys = list(product(spec["tooth_indices"], allowed, spec["conditions"]))
                pair = [{k: points[uid, mount, step][k] for k in keys} for step in (coarse, fine)]
                rec[name], decisions[uid, mount, name] = service(*pair)
                if len(keys) != (64 if name == "both" else 32):
                    raise ValueError("Need all starts for this service")
    for uid, info in result.items():
        ref = "963." + drawings[uid]["name"]
        for mount, by_name in info.items():
            for name, summary in by_name.items():
                curr = decisions[uid, mount, name]
                summary["vs_previous"] = compare(decisions[ref, "fixed", name], curr)
                if mount == "closer":
                    summary["vs_fixed"] = compare(decisions[uid, "fixed", name], curr)
    return result


def leaders(cfg, drawings, judgments, tests):
    if set(judgments) != set(drawings) or set(tests) != set(drawings):
        raise ValueError("All drawings must have both tests")

    def rank(uid):
        d = drawings[uid]
        return d["mass_mDa"], d["mask"], cfg["bodies"].index(d["name"])

    result = {}
    for budget in (*cfg["mass_limits_percent"], None):
        group = sorted(
            (
                uid
                for uid, q in drawings.items()
                if q["mask"] in cfg["minimum_masks"]
                and (budget is None or budget in q["mass_limits"])
            ),
            key=rank,
        )
        statuses = Counter(judgments[k]["status"] for k in group)
        if not set(statuses) <= set(elastic.STATES):
            raise ValueError("Unknown compliance decision")
        ok = [uid for uid in group if judgments[uid]["status"] == "passed"]
        summary = {}
        for mount in cfg["mounts"]:
            by_name = summary[mount] = {}
            for name in loads.SERVICES:
                cases = {u: tests[u][mount][name] for u in group}
                passing = [key for key, x in cases.items() if x["qualified"]]
                both = [key for key in passing if key in ok]
                best = max((x["passing_both"] for x in cases.values()), default=None)
                by_name[name] = dict(
                    drive_passes=len(passing),
                    drive_only_leader=next(iter(passing), None),
                    joint=len(both),
                    leader=next(iter(both), None),
                    most_common_passes=best,
                    most_common_drawings=[
                        key for key, x in cases.items() if x["passing_both"] == best
                    ],
                )
        result[str(budget) if budget is not None else "all"] = dict(
            total=len(group),
            compliance={s: statuses[s] for s in elastic.STATES},
            lightest=next(iter(ok), None),
            mounts=summary,
        )
    return result


def grade(cfg, plan, fixture, prior, trials, service_spec, raw):
    drawings = validate(cfg, plan)
    verdicts = cycles(drawings, fixture, prior, trials)
    panel = observations(drawings, service_spec, cfg["load_pN_nm"], raw)
    results = drives(drawings, service_spec, panel)
    return dict(choices=leaders(cfg, drawings, verdicts, results), elastic=verdicts, motion=results)
