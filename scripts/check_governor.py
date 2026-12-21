"""Reconstruct governor rewards from a downloaded dataset, without a simulator build."""

from __future__ import annotations

import argparse
import math
from collections import Counter
from itertools import product
from pathlib import Path

import numpy as np

from atompile.fetch import atomic_json, digest
from atompile.integrity import verify
from nanollm.mechanics import EV_PER_ANGSTROM_TO_NN, EV_TO_PN_NM
from nanollm.transmission.governor_data import Library
from nanollm.transmission.governor_geometry import Assembly


def close(a, b):
    return math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-10)


def check(x):
    p, s, y = x.info, x.state, x.interval
    u, command, after = x.transitions()
    n = len(command)
    if (
        n != 4800
        or p["ratio"] != 0.25
        or p["pitch_ps"] != 150
        or p["interval_ps"] != 1
        or p["gain"] != 1.4
        or p["status"] != "completed"
        or p["support_nn"] != 8
        or not np.array_equal(u[1:], after[:-1])
        or not np.allclose(u[0], int(p["speed"] == "moving"), rtol=0, atol=1e-12)
        or not np.allclose(command, np.clip(1.4 + 25 * (1 - u[:, 0]), 0, 1.5), rtol=0, atol=5e-13)
        or not close(p["target_driver_rad_ps"], math.copysign(2 * math.pi / 1200, p["load_pn_nm"]))
        or not close(p["bias_torque_pn_nm"], p["load_pn_nm"] * 0.25 * 1.4)
    ):
        raise ValueError("Wrong launch or feedback trace")
    a, b, t = s["driver_rad"], s["follower_rad"], s["time_ps"]
    wa, wb = s["driver_rad_ps"], s["follower_rad_ps"]
    v, travel = s["velocity_angstrom_ps"], s["travel_angstrom"]
    work = p["load_work_ev"]
    net = y["net_input_ev"]
    supplied = y["positive_input_ev"]
    # Torque is constant until the next observation. Net work is recoverable
    # from the shaft angles even when a reversal inside the interval costs more.
    motor = p["load_pn_nm"] * p["ratio"] * command / EV_TO_PN_NM
    if (
        not np.allclose(motor * np.diff(a), net, atol=1e-11, rtol=1e-11)
        or (supplied < np.maximum(net, 0) - 1e-11).any()
        or any(z[0] != 0 or (np.diff(z) < 0).any() for z in (s["load_work_ev"], s["mount_heat_ev"]))
        or v[0] != 0
        or travel[0] != 0
    ):
        raise ValueError("Wrong interval work or initial state")
    cost = float(supplied.sum())
    da = 0.5 * p["driver_inertia_ev_ps2"] * (wa[-1] ** 2 - wa[0] ** 2)
    db = 0.5 * p["follower_inertia_ev_ps2"] * (wb[-1] ** 2 - wb[0] ** 2)
    other = (
        s["contact_energy_ev"][-1]
        - s["contact_energy_ev"][0]
        + 0.5 * p["mass_ev_ps2_a2"] * v[-1] ** 2
        + 0.5 * p["spring_ev_a2"] * travel[-1] ** 2
    )
    spin = 0.5 * (
        p["driver_inertia_ev_ps2"] * wa[0] ** 2 + p["follower_inertia_ev_ps2"] * wb[0] ** 2
    )
    charge = cost + spin + max(0.0, -other)
    delta = da + db + other
    heat = s["mount_heat_ev"][-1]
    energy = abs(net.sum() - work - heat - delta) / max(cost, work + heat, abs(delta), 1e-8)
    efficiency = work / (cost + max(0, -delta))
    ideal = -p["target_driver_rad_ps"] * p["ratio"]
    actual = (a[-1] - a[0]) * p["ratio"]
    ratio = (b[0] - b[-1]) / actual if abs(actual) > 1e-9 else 0.0
    speed = (b[-1] - b[0]) / (ideal * t[-1])
    late = (b[-1] - b[n // 2]) / (ideal * (t[-1] - t[n // 2]))
    initial = np.linalg.norm([s[f"f{k}_ev_a"][0] for k in "xyz"]) * EV_PER_ANGSTROM_TO_NN
    reaction = max(initial, y["peak_driver_nn"].max(), y["peak_follower_nn"].max())
    clearance = min(s["min_r_over_sigma"][0], y["min_clearance"].min())
    lower, upper = y["min_phase_teeth"], y["max_phase_teeth"]
    peak = max(abs(s["phase_teeth"][0]), abs(lower.min()), abs(upper.max()))
    passed = dict(
        ratio=abs(ratio - 1) <= 0.05,
        throughput=0.8 <= speed <= 1.2,
        settled=0.9 <= late <= 1.1,
        support=reaction <= p["support_nn"],
        clearance=clearance >= 0.68,
        phase=peak <= 0.3,
        energy=energy <= 0.005 and 0 <= efficiency <= 1 + 2 * energy + 1e-8,
    )
    failed = [k for k, ok in passed.items() if not ok]
    if p["admissible"] != (not failed) or p["failures"].split() != failed:
        raise ValueError("Wrong failure reasons")
    expected = dict(
        delta_energy_ev=delta,
        load_work_ev=s["load_work_ev"][-1],
        mount_heat_ev=heat,
        positive_work_ev=cost,
        energy_error_fraction=energy,
        spin_ev=spin,
        full_cost_ev=charge,
        throughput=speed,
        late_throughput=late,
        peak_reaction_nn=reaction,
        min_r_over_sigma=clearance,
        initial_phase_teeth=s["phase_teeth"][0],
        peak_phase_teeth=peak,
        delivery=0.0 if failed else efficiency,
        including_spin=0.0 if failed else work / charge,
    )
    for name, value in expected.items():
        if not close(p[name], value):
            raise ValueError("Mismatch in " + name)
    # Recover only the crossings resolved by the saved integration ticks.
    count = y["over_count"]
    tick = y["first_over_tick"]
    hit = count > 0
    seen = abs(s["phase_teeth"][1:]) > 0.3
    entered = y["excursions"]
    i = int(hit.argmax())
    duration = p["dt_ps"] * int(count.sum())
    if (
        not np.array_equal(hit, (lower < -0.3) | (upper > 0.3))
        or not np.array_equal(tick == -1, ~hit)
        or ((tick[hit] < 1) | (tick[hit] > p["steps"] // n)).any()
        or (seen & ~hit).any()
        or not close(p["over_ps"], duration)
        or int(entered.sum()) != p["excursions"]
        or int(entered.sum() - np.count_nonzero((entered > 0) & seen)) != p["unseen"]
        or (p["first_ps"] is None) != (not hit.any())
        or (hit.any() and not close(p["first_ps"], t[i] + tick[i] * p["dt_ps"]))
    ):
        raise ValueError("Inconsistent time over the phase limit")
    return not failed


def audit(folder, sha):
    receipt = verify(folder, sha256=sha)
    archive = Library(folder, sha256=sha)
    geometry = Assembly(folder, sha256=sha)
    wanted = set(
        product(range(9), (-1620, 1620), ("free", "loaded"), ("at-rest", "moving"), (0.005, 0.01))
    )
    passed = Counter()
    steps = actions = 0
    for row in archive.episodes():
        key = tuple(row[k] for k in ("index", "load_pn_nm", "seating", "speed", "dt_ps"))
        if key not in wanted:
            raise ValueError("Wrong or repeated condition")
        wanted.remove(key)
        geometry.pair(row)
        series = archive[row["id"]]
        passed[str(row["dt_ps"])] += int(check(series))
        actions += len(series)
        steps += row["steps"]
    if wanted:
        raise ValueError("Incomplete controller study")
    return dict(
        **receipt,
        script=digest(Path(__file__)),
        episodes=len(archive),
        steps=steps,
        transitions=actions,
        readings=actions + len(archive),
        passed=dict(passed),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--sha256", required=True)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    final = audit(a.folder, a.sha256)
    if a.out is not None:
        if a.out.exists():
            import json

            if json.loads(a.out.read_bytes()) != final:
                raise ValueError("Inconsistent archive receipt")
        else:
            atomic_json(a.out, final)
    print(final)
