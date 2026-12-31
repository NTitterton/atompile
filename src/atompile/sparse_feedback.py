"""Audit commands when shaft readings arrive only at selected times."""

from __future__ import annotations

import math

from . import startup_feedback as fb

PIN = "9dcf0a057a541f96d14f2cbfac6e6fee5293ab535f31bb213752aa5fef32e00e"
TIMES = (1, 2, 3, 6, 12, 21, 28, 42)
LIVE = {f"every{n}": n for n in TIMES}
CONTROLS = ("delayed12", "driver12", "clock12")
PROFILES = (*LIVE, *CONTROLS)
STUDY = ("every12", "live")
NAMES = fb.NAMES
ATTEMPTS = len(PROFILES) * len(NAMES) * fb.motion.POSITIONS * len(fb.motion.PANELS) * len(fb.COLD)


def validate(cfg):
    if (
        cfg["version"] != "sparse-feedback-1"
        or cfg["primary"] != fb.PRIMARY
        or tuple(cfg["primary_contrast"]) != STUDY
        or tuple(cfg["drawings"]) != NAMES
        or tuple(cfg["starts"]) != fb.COLD
        or cfg["steps_fs"] != [5, 1.25]
        or cfg["duration_ps"] != fb.DURATION
        or cfg["feedback_ps"] != fb.CUTOFF
        or cfg["motor_pN_nm"] != fb.MOTOR
        or cfg["brake_pN_nm"] != fb.LOAD
        or cfg["report_interval_ps"] != fb.INTERVAL
        or tuple(cfg["intervals_ps"]) != TIMES
        or tuple(cfg["controls"]) != CONTROLS
        or cfg["control_period_ps"] != 12
        or cfg["attempts"] != ATTEMPTS
        or cfg["repeats"] != 1
    ):
        raise ValueError("Different slow controller trial")


def width(name):
    """Number of 0.5 ps audit intervals in one command."""
    if name not in PROFILES:
        raise ValueError("Unknown controller")
    return int(LIVE.get(name, 12) / fb.INTERVAL)


def clock(signal):
    """Block averages with no information about either shaft."""
    tape = fb.fixed("frozen", signal)
    n = width("clock12")
    return tuple(math.fsum(tape[i : i + n]) / n for i in range(0, fb.SAMPLES, n))


def response(name, current, previous):
    """Return the held gain for this reading, before any travel under that gain."""
    if name in LIVE:
        return fb.command(*current)
    if name == "driver12":
        return fb.command(current[0], 0.0)
    if name == "delayed12":
        return fb.command(*previous)
    raise ValueError("No live command")


def scheduled(name, signal, travel):
    """Check only the speeds available at a command boundary. Disallow changes in between."""
    period = width(name)
    manual = clock(signal) if name == "clock12" else None
    gains = []
    prior = (0.0, 0.0)
    for i, values in enumerate(travel[: fb.SAMPLES]):
        u, v, g, dx, back = values
        if not all(map(fb.motion.g.brake.real, values)) or not 0 <= g <= fb.CAP:
            raise ValueError("Invalid reading or gain")
        if not i % period:
            target = manual[i // period] if manual is not None else response(name, (u, v), prior)
            if abs(g - target) > 5e-13 or (manual is not None and g != target):
                raise ValueError("Used a future reading or a different command")
            prior = (u, v)
        elif g != gains[-1]:
            raise ValueError("Changed torque between updates")
        gains.append(g)
    # Unobserved commands after early termination never count toward impulse.
    return tuple(gains) + (fb.CAP,) * (fb.SAMPLES - len(gains))


def check(name, original, row, signal):
    """Check causality, then recompute work and the original mechanical grade."""
    tape = scheduled(name, signal, row["travel"])
    return fb.check("frozen", original, row, tape)


def measured(original, rows):
    cold = fb.motion.describe(rows)
    joint = fb.motion.describe({s: {**original[s], **v} for s, v in rows.items()})
    passed = fb.motion.successful(*(rows[s] for s in fb.motion.PANELS))
    return dict(
        passing=joint["passing_both"],
        floor_pN_nm=joint["guaranteed_pN_nm"],
        cold=cold,
        two_way=[j for j, x in enumerate(cold["by_pair"]) if x == 2],
        by_direction={d: sum(k[-1] == d for k in passed) for d in fb.COLD},
    )


def grade(original, methods):
    """Match starts by opening and direction across controllers and resolutions."""
    fb.grid.launches.matched(original)
    expected = set(fb.start.indices())
    if set(methods) != {"step", "live", *PROFILES} or any(
        set(v) != set(fb.motion.PANELS) or any(set(w) != expected for w in v.values())
        for v in methods.values()
    ):
        raise ValueError("Changed controls, starts or steps")
    if any(original[s][k] != row for s, rows in methods["step"].items() for k, row in rows.items()):
        raise ValueError("Changed reference")
    table = {m: measured(original, rows) for m, rows in methods.items()}
    if not table["live"]["cold"]["all_pass"]:
        raise ValueError("Changed fast controller")
    wins = [p for p in TIMES if table[f"every{p}"]["cold"]["all_pass"]]
    compare = fb.grid.parents.compare
    return dict(
        methods=table,
        complete_intervals_ps=wins,
        retains_all=table[STUDY[0]]["cold"]["all_pass"],
        versus_step={m: compare(methods["step"], methods[m]) for m in PROFILES},
        versus_live={m: compare(methods["live"], methods[m]) for m in PROFILES},
        versus_controls={m: compare(methods[m], methods[STUDY[0]]) for m in CONTROLS},
    )


def diagnostics(rows):
    """Worst cases include failures."""
    if len(rows) != 32 or any(set(r) != {*PROFILES, "step", "live"} for r in rows):
        raise ValueError("Incomplete launch panel")
    return {
        m: dict(
            peak_nN=max(r[m]["result"]["peak_reaction_nn"] for r in rows),
            min_gap=min(r[m]["result"]["min_r_over_sigma"] for r in rows),
            impulse_mean_pN_nm_ps=math.fsum(r[m]["impulse_pN_nm_ps"] for r in rows) / len(rows),
            max_energy_error=max(r[m]["result"]["energy_error_fraction"] for r in rows),
            failures={
                k: sum(k in r[m]["result"]["failures"] for r in rows)
                for k in sorted({k for r in rows for k in r[m]["result"]["failures"]})
            },
        )
        for m in ("step", "live", *PROFILES)
    }
