"""Apply identical S8–S16 speed stresses to stored programs and arbitrary exported pairs."""

from __future__ import annotations

from types import SimpleNamespace

from . import beam, mount_report, speed_test, tandem
from .parts import Mesh


def failure(row, support):
    if row["status"] != "completed":
        reason = row["status"]
    else:
        violations = []
        if not row["accurate"]:
            violations.append("work balance")
        if row["peak_reaction_nn"] > support:
            violations.append("force")
        if row["min_r_over_sigma"] < 0.68:
            violations.append("gap")
        if abs(1 - row["ratio_fraction"]) > 0.05:
            violations.append("ratio")
        if row["peak_phase_teeth"] > 0.3:
            violations.append("phase")
        reason = ", ".join(violations)
    if bool(reason) == row["admissible"]:
        raise ValueError("Eligibility changed")
    return reason


def condition(settings, plan, stage, index):
    """Keep original IDs in the two smaller panels rather than reindexing from zero."""
    if stage not in ("confirm", "refine", "long") or type(index) is not int or index < 1:
        raise ValueError("Expected a stress trial number and an integration protocol")
    cases = speed_test.suite(plan, settings["variation"])[stage]
    for row in cases:
        if row["index"] == index:
            return row["trial"]
    raise ValueError(f"Test {index} is absent from the {stage} panel")


def measure(pair, mount, settings, plan, stage, index):
    """An independent fresh integration. Use the suite duty, irrespective of package defaults."""
    case = condition(settings, plan, stage, index)
    if (
        (pair.driver.teeth, pair.follower.teeth) != (8, 16)
        or mount.tracks != 1
        or type(mount.clock) is not int
    ):
        raise ValueError("This suite requires an S8–S16 pair with integer register")
    mode = plan["protocol"][stage]
    if mode not in (
        {"pitches": 16, "dt": 0.005},
        {"pitches": 16, "dt": 0.0025},
        {"pitches": 160, "dt": 0.005},
    ) or (
        case["pitch_ps"] not in (21, 24, 27, 30, 33, 36, 39, 48)
        or case["load_pn_nm"] not in (700, 1250, -925)
        or abs(case["span_delta"]) > 0.23
        or abs(case["axial_delta"]) > 0.92
        or not 0.99 <= case["scale"] <= 1.01
    ):
        raise ValueError("Outside the measured panel")
    duty = settings["duty"]
    if duty["support"] != 8 or duty["goal"] != "delivery":
        raise ValueError("Inconsistent stress scoring")
    start = case["start"]
    driver = beam.reorient(pair.driver, start * pair.driver.period) if start else pair.driver
    pair = Mesh(driver, pair.follower)
    shifted = tandem.Mount(mount.span, mount.axial, (mount.clock - start) % 16)
    row = tandem.evaluate(
        pair, shifted, SimpleNamespace(**duty), case, pitches=mode["pitches"], dt=mode["dt"]
    )
    mount_report.verify_trial(
        row, [None, None, mount.span, mount.axial, mount.clock], case, mode, duty
    )
    return row
