"""Compare the same two loaded gears at matched angles and load signs."""

from __future__ import annotations

import math
from collections import Counter

from . import mesh_state

LABELS = ("uniform", "indexed")
PARTS = ("driver", "follower")
DIRECTIONS = ("both", "positive", "negative")


def delta(a, b):
    if type(a) not in (int, float) or type(b) not in (int, float) or not math.isfinite(a + b):
        raise ValueError("Expected finite measurements")
    return abs(a - b)


def close(a, b, atol=1e-8):
    if delta(a, b) > atol:
        raise ValueError("Inconsistent equilibrium")


def number(x):
    if type(x) not in (int, float) or not math.isfinite(x) or x < 0:
        raise ValueError("Expected a finite nonnegative measurement")
    return x


def derivatives(analysis, probe):
    if probe["sites"] != sum(analysis[k]["sites"] for k in PARTS):
        raise ValueError("Changed measured sites")
    errors = []
    for k, v in zip(PARTS, probe["derivatives"], strict=True):
        wide, narrow = v["differences_pN_nm"]
        val = (4 * narrow - wide) / 3
        close(val, v["extrapolated_pN_nm"])
        errors.append(delta(analysis[k]["total_pN_nm"], val))
    close(max(errors), probe["error_pN_nm"])
    return max(errors)


def classify(settings, row, probe):
    """Keep unresolved tests, geometry failures and service limits separate."""
    limits = settings["limits"]
    load = row["load_pN_nm"]
    rigid = row["rigid"]
    if (
        probe["stop"] != row["stop"]
        or row["sign"] not in (1, -1)
        or load != row["sign"] * settings["load_pN_nm"]
        or (row["stop"] == "no rigid seat") != (rigid["reason"] is not None)
    ):
        raise ValueError("Wrong state or applied load")
    initial = rigid["input_pN_nm"] if rigid["reason"] is None else None
    status = row["stop"]
    if status is not None:
        if row["state"] is not None:
            raise ValueError("Extra endpoint after failed optimization")
        return dict(
            status="no seat" if status == "no rigid seat" else "unresolved",
            reasons=[status],
            rigid=initial,
            flex=None,
            extra_cc=None,
        )
    numerical = []
    geometry = []
    failures = []
    detail = row["solver"]
    before = row["start"]
    after = row["final"]
    extra = 0

    def limit(v, key, name):
        if number(v) > limits[key]:
            numerical.append(name)

    if not detail["solved"] or detail["refine"]["finish"] != "tolerance":
        numerical.append("solver")
    if abs(detail["turn_rad"]) >= settings["angle_limit_rad"] - 1e-8:
        numerical.append("angle bound")
    close(
        detail["drop_eV"],
        detail["initial_eV"]
        - row["energy_eV"]
        + detail["turn_rad"] * load / mesh_state.EV_TO_PN_NM,
        2e-6,
    )
    close(detail["turn_rad"], after["follower"]["angle_rad"])
    close(row["lag"], rigid["lag"] + detail["turn_rad"] / (math.pi / 8))
    close(before["contact"]["input_pN_nm"], initial, 1e-6)
    close(before["contact"]["output_pN_nm"], load - rigid["imbalance_pN_nm"], 1e-6)
    close(before["contact"]["gap"], rigid["gap"])
    close(before["contact"]["support_nN"], rigid["support_nN"])
    limit(row["fresh_energy_eV"], "fresh_eV", "repeat energy")
    limit(row["fresh_force_eV_A"], "fresh_eV_A", "repeat forces")
    limit(probe["energy_error_eV"], "fresh_eV", "audit energy")
    limit(probe["force_error_eV_A"], "fresh_eV_A", "audit forces")
    limit(derivatives(after, probe), "difference_pN_nm", "energy derivative")
    for time, data in (("start", before), ("end", after)):
        limit(data["net_eV_A"], "net_eV_A", time + " force balance")
        limit(data["moment_eV"], "moment_eV", time + " moment balance")
        link = data["contact"]
        if number(link["reactive"]):
            geometry.append(time + " reactive")
        if number(link["gap"]) < limits["gap"]:
            geometry.append(time + " gap")
        difference = 0.0
        for k, col in zip(PARTS, ("input_pN_nm", "output_pN_nm"), strict=True):
            piece = data[k]
            difference = max(difference, delta(link[col], piece["total_pN_nm"]))
            close(piece["remaining_pN_nm"], delta(piece["total_pN_nm"], piece["hub_pN_nm"]))
            connection = piece["connectivity"]
            extra += number(connection["extra_cc"])
            for reason in ("inner", "lost"):
                if number(connection[reason]):
                    geometry.append(f"{time} {k} {reason}")
        close(data["contact_error_pN_nm"], difference)
        limit(difference, "contact_pN_nm", time + " contact torque")
        xyz = math.dist(link["force_eV_A"], data["follower"]["force_eV_A"]) * mesh_state.NN
        close(data["contact_error_nN"], xyz)
        limit(xyz, "contact_nN", time + " contact force")
        close(math.hypot(*(number(data[k]["mobile_eV_A"]) for k in PARTS)), data["mobile_eV_A"])

    limit(after["mobile_eV_A"], "mobile_eV_A", "mobile forces")
    limit(delta(after["follower"]["total_pN_nm"], load), "holding_pN_nm", "load balance")
    for k in PARTS:
        limit(after[k]["remaining_pN_nm"], "hub_error_pN_nm", k + " hub moment")

    if abs(row["lag"]) > limits["lag"]:
        failures.append("phase")
    if max(number(after[k]["support_nN"]) for k in (*PARTS, "contact")) > limits["support_nN"]:
        failures.append("support")
    status = (
        "unresolved"
        if numerical
        else "excluded"
        if geometry
        else "failed"
        if failures
        else "usable"
    )
    return dict(
        status=status,
        reasons=numerical + geometry + failures,
        rigid=initial,
        flex=after["driver"]["total_pN_nm"],
        extra_cc=bool(extra),
    )


def unpack(settings, items):
    names = settings["entrants"]
    if (
        len(set(names)) != 2
        or len(names) != 2
        or settings["starts"] != 256
        or settings["signs"] != [1, -1]
    ):
        raise ValueError("Changed comparison")
    expected = ((i, sign) for i in range(256) for sign in (1, -1))
    iterator = iter(items)
    paired = {}
    for i, sign in expected:
        choices = []
        for j, name in enumerate(names):
            item = next(iterator, None)
            key = f"{i:03d}-{'p' if sign == 1 else 'm'}-{j}"
            if item is None or item["key"] != key:
                raise ValueError("Changed request order")
            r = item["record"]
            if (r["drawing"], r["turn"], r["sign"]) != (name, i / 16, sign) or type(
                r["sign"]
            ) is not int:
                raise ValueError("Changed drawing or angle")
            choices.append(classify(settings, r, item["check"]))
        paired[i, sign] = choices
    if next(iterator, None) is not None:
        raise ValueError("Extra observation")
    return paired


def stats(values):
    if not values:
        return None
    n = len(values)
    raw = [a for a, b in values]
    errors = [a - b for a, b in values]
    square = math.fsum(x * x for x in errors)
    return dict(
        mean_pN_nm=math.fsum(raw) / n,
        mean_error_pN_nm=math.fsum(errors) / n,
        rms_error_pN_nm=math.sqrt(square / n),
        max_absolute_error_pN_nm=max(map(abs, errors)),
        lower_pN_nm=min(raw),
        upper_pN_nm=max(raw),
    )


def compare(matched, level):
    """Each retained row contributes to both designs with the same target torque."""
    if not matched:
        return None
    values = [[(v[j][level], ideal) for v, ideal in matched] for j in range(2)]
    a, b = map(stats, values)
    change = b["rms_error_pN_nm"] - a["rms_error_pN_nm"]
    differences = [
        abs(y - baseline) - abs(x - baseline) for (x, baseline), (y, _) in zip(*values, strict=True)
    ]
    return dict(
        uniform=a,
        indexed=b,
        change_pN_nm=change,
        change_percent=100 * change / a["rms_error_pN_nm"] if a["rms_error_pN_nm"] else None,
        closer=sum(v < 0 for v in differences),
        farther=sum(v > 0 for v in differences),
        tied=differences.count(0.0),
    )


def block(pairs, load, *, strict=False):
    selected = []
    for (_, sign), choices in pairs.items():
        if all(r["status"] == "usable" and (not strict or not r["extra_cc"]) for r in choices):
            selected.append((choices, sign * load / 2))
    rigid = compare(selected, "rigid")
    flexible = compare(selected, "flex")
    return dict(
        total=len(pairs),
        matched=len(selected),
        complete=bool(pairs) and len(selected) == len(pairs),
        rigid=rigid,
        relaxed=flexible,
        change_in_contrast_pN_nm=flexible["change_pN_nm"] - rigid["change_pN_nm"]
        if selected
        else None,
    )


def panel(pairs, load):
    results = {}
    for i, name in enumerate(LABELS):
        all_cases = [v[i] for v in pairs.values()]
        flags = dict(Counter(reason for r in all_cases for reason in r["reasons"]))
        statuses = dict(Counter(r["status"] for r in all_cases))
        usable = [r for r in all_cases if r["status"] == "usable"]
        prior = [
            (v[i]["rigid"], sign * load / 2)
            for (_, sign), v in pairs.items()
            if v[i]["rigid"] is not None
        ]
        results[name] = dict(
            status=statuses,
            flags=flags,
            extra_carbon=sum(r["extra_cc"] for r in usable),
            rigid_seats=len(prior),
            rigid=stats(prior),
            accepted=len(usable),
        )
    score = block(pairs, load)
    return dict(
        full=score["relaxed"] if score["complete"] else None,
        designs=results,
        matched=score,
        no_extra_carbon=block(pairs, load, strict=True),
    )


def grade(settings, items):
    data = unpack(settings, items)
    load = settings["load_pN_nm"]
    overall = panel(data, load)
    signs = {
        tag: panel({k: r for k, r in data.items() if k[1] == v}, load)
        for tag, v in (("positive", 1), ("negative", -1))
    }

    def part(mode):
        return [block({k: r for k, r in data.items() if mode(k[0]) == t}, load) for t in range(16)]

    return dict(
        overall=overall,
        directions=signs,
        driver_phase=part(lambda x: x % 16),
        pitch=part(lambda x: x // 16),
        unavailable=[
            dict(index=i, sign=sign, drawing=settings["entrants"][j], **r)
            for (i, sign), vals in data.items()
            for j, r in enumerate(vals)
            if r["status"] != "usable"
        ],
    )
