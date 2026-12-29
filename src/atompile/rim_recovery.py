"""Restoring a free rim after a signed, localized torque has been removed."""

from __future__ import annotations

from collections import Counter

import numpy as np

from . import free_states
from . import sector_flex as flex

PATHS = ("direct", "restarted")
THRESHOLDS = (0.001, 0.01, 0.1)
ENERGY = 1e-5
COUNTS = {"direct": 42, "restarted": 12}


def access(record, mode):
    """Reference zero and every signed force at the original atomic indices."""
    if mode not in PATHS:
        raise ValueError("Unknown relaxation")
    if record["failure"] is not None:
        return None
    if mode == "direct":
        data = record["measurement"]
        rows = {
            f"{j}.{row['nominal_pN_nm']}": row
            for j, arc in data["arcs"].items()
            for row in arc["rows"]
        }
        zero = data["zero"]
    else:
        rows = {k: row for k, row in record["rows"].items() if row["nominal_pN_nm"]}
        zero = record["rows"]["zero"]
    sectors = sorted({int(k.split(".")[0]) for k in rows})
    if (
        len(sectors) != 2
        or not 0 <= sectors[0] < 4
        or sectors[1] - sectors[0] != 4
        or len(rows) != 8
        or zero["nominal_pN_nm"] != 0
    ):
        raise ValueError("Missing or unknown arc")
    for j in sectors:
        for v in flex.LOADS[1:]:
            if rows.get(f"{j}.{v}", {}).get("nominal_pN_nm") != v:
                raise ValueError("Changed load")
    return zero, rows


def displacements(z, x, y):
    if (
        z.ndim != 1
        or x.shape != y.shape
        or x.shape != (len(z), 3)
        or not np.isfinite(x).all()
        or not np.isfinite(y).all()
        or set(z.tolist()) != {1, 6}
    ):
        raise ValueError("Expected aligned carbon and hydrogen site arrays")
    d = np.linalg.norm(y - x, axis=1)
    result = {}
    for symbol, num in (("C", 6), ("H", 1)):
        idx = np.flatnonzero(z == num)
        j = int(idx[np.argmax(d[idx])])
        result[symbol] = dict(
            peak=j,
            maximum_A=float(d[j]),
            rms_A=float(np.sqrt(np.mean(d[idx] ** 2))),
            shifted=[int(np.count_nonzero(d[idx] > k)) for k in THRESHOLDS],
        )
    return result


def contrast(z, x, j, start, loaded, end, zero, reading, returning):
    """Measure distances from the zero paired with this exact load."""
    if (
        zero["nominal_pN_nm"]
        or reading["nominal_pN_nm"] not in flex.LOADS[1:]
        or returning["nominal_pN_nm"]
        or any(q.shape != (len(z), 6) for q in (start, loaded, end))
    ):
        raise ValueError("Wrong sequence")
    begin = start[:, :3]
    mid = loaded[:, :3]
    final = end[:, :3]
    first = free_states.compare(z, x, j, zero, start, begin)
    held = free_states.compare(z, x, j, reading, loaded, begin)
    # The solver's stored shift is relative to the incoming loaded frame.
    off = free_states.compare(z, x, j, returning, end, mid)
    _, f = free_states.field(z, x, j)
    residual = float(np.sum(f * (final - begin)))
    if abs(residual - held["shift"] - off["shift"]) > 1e-11 or first["shift"] != 0:
        raise ValueError("Mismatched shift")
    return dict(
        loaded_shift=held["shift"],
        released_shift=residual,
        change_eV=returning["energy_eV"] - zero["energy_eV"],
        release_drop_eV=reading["energy_eV"] - returning["energy_eV"],
        loaded=displacements(z, begin, mid),
        unloaded=displacements(z, begin, final),
        check=off,
    )


def decision(item, limits):
    failure = item["failure"]
    if failure is not None:
        if (
            not isinstance(failure, str)
            or not failure
            or item["record"] is not None
            or item["audit"] is not None
        ):
            raise ValueError("Inconsistent stopped state")
        return dict(status="stopped", passes=[False] * 3)
    endpoint = item["record"]
    check = item["audit"]
    if endpoint["nominal_pN_nm"] != 0 or any(
        not flex.real(check[k]) or not 0 <= check[k] <= 2e-6 for k in ("delta_eV", "delta_eV_A")
    ):
        raise ValueError("Wrong force check")
    invalid, defects = flex.faults(endpoint, limits)
    status = "unresolved" if invalid else "damaged" if defects else "resolved"
    offset = check["change_eV"]
    maxima = [check["unloaded"][s]["maximum_A"] for s in ("C", "H")]
    if not flex.real(offset) or any(not flex.real(x) or x < 0 for x in maxima):
        raise ValueError("Nonfinite return distance")
    distance = max(maxima)
    return dict(
        status=status,
        invalid=invalid,
        defects=defects,
        max_A=distance,
        change_eV=offset,
        passes=[
            status == "resolved" and distance <= k and abs(offset) <= ENERGY for k in THRESHOLDS
        ],
    )


def totals(items):
    if not items:
        return dict(attempted=0, passed=[0, 0, 0], resolved=0, lower=0, far=0)
    resolved = [v for v in items if v["status"] == "resolved"]
    return dict(
        attempted=len(items),
        passed=[sum(v["passes"][k] for v in items) for k in range(3)],
        resolved=len(resolved),
        lower=sum(v["change_eV"] < -ENERGY for v in resolved),
        far=sum(v["max_A"] > 0.1 for v in resolved),
    )


def aggregate(items):
    """Keep all attempted signed loads and form all-or-none pairs, arcs and drawings."""
    draws = {}
    tags = Counter()
    pairs = Counter()
    arcs = Counter()
    for uid, steps in items.items():
        if steps is None:
            draws[uid] = None
            continue
        if len(steps) != 8:
            raise ValueError("Missing signed load")
        seats = sorted({int(k.split(".")[0]) for k in steps})
        if len(seats) != 2 or not (0 <= seats[0] < 4 and seats[1] == seats[0] + 4):
            raise ValueError("Incomplete drawing")
        tags.update(v["status"] for v in steps.values())
        passed = []
        for k in range(3):
            by_arc = []
            for j in seats:
                sign_pairs = []
                for magnitude in flex.LEVELS:
                    votes = [steps[f"{j}.{s * magnitude}"]["passes"][k] for s in (1, -1)]
                    sign_pairs.append(all(votes))
                pairs[k] += sum(sign_pairs)
                by_arc.append(all(sign_pairs))
            arcs[k] += sum(by_arc)
            passed.append(all(by_arc))
        draws[uid] = passed
    return dict(
        status=dict(sorted(tags.items())),
        complete=sum(v is not None for v in draws.values()),
        pairs=[pairs[i] for i in range(3)],
        arcs=[arcs[i] for i in range(3)],
        all_eight=[sum(v[i] for v in draws.values() if v is not None) for i in range(3)],
        drawings=draws,
    )
