"""Match the large rotor trials on installation and geometry for offline playback."""

from __future__ import annotations

import json
import math
from html import escape
from pathlib import Path

import numpy as np

from nanollm.gears import player

from .fetch import digest
from .large_motor import KEYS
from .resources import MOORE_NOTICE
from .rotors import LargeRig

ARMS = {
    "compact_both": (60, 57),
    "wide_stock": (0, 0),
    "compact_driver": (60, 0),
    "compact_stock": (0, 0),
}
DURATION_PS = 14400


def trace(row, powered):
    """Preserve the irregular timestamps. Motion stops at the last measured time."""
    if not row["samples"] or row["status"] == "unseated":
        raise ValueError("A seated pair with measured motion is required")
    a, b = ("driver_rad", "follower_rad") if powered else ("drive_rad", "output_rad")
    values = np.asarray(
        [
            [p["time_ps"], p[a], p[b], p.get("travel_angstrom", 0), p["load_work_ev"]]
            for p in row["samples"]
        ]
    )
    t, drive, output, shift, work = values.T
    steps = np.asarray([p["step"] for p in row["samples"]])
    stats = row if powered else row["whole"]
    direction = math.copysign(1, -row["load_pn_nm"])
    turns = direction * (output[-1] - output[0]) / math.tau
    phase = (output - math.pi) * 32 / math.tau - (row["clock"] + 0.5) + drive * 16 / math.tau
    if (
        not np.isfinite(values).all()
        or not np.allclose(t, steps * row["dt_ps"], atol=1e-9, rtol=0)
        or not np.allclose(phase, [p["phase_teeth"] for p in row["samples"]], atol=1e-10, rtol=0)
        or t[0]
        or drive[0]
        or work[0]
        or shift[0]
        or np.any(np.diff(t.astype("<f4")) <= 0)
        or np.any(np.diff(work) < 0)
        or steps[-1] != stats["steps"]
        or not math.isclose(t[-1], stats["elapsed_ps"], abs_tol=1e-9)
        or not math.isclose(work[-1], stats["load_work_ev"], abs_tol=1e-9)
        or t[-1] > DURATION_PS
        or (row["status"] == "completed" and t[-1] != DURATION_PS)
        or (powered and not math.isclose(direction * turns, row["follower_turns"], abs_tol=1e-10))
        or (not powered and shift.any())
    ):
        raise ValueError("Inconsistent position, clock or delivered work")
    return dict(
        data=player.compact(values),
        passed=row["admissible" if powered else "passed"],
        failures=row.get("failures", []),
        delivery=stats["delivery_fraction"],
        peak=stats["peak_reaction_nn"],
        turns=turns,
        work=work[-1],
        late=row.get("late_throughput"),
        sha256=row["sha256"],
    )


def match(powered, control, fixed):
    """Match by content, including the saved reference hash, never by table order."""
    if (
        any(powered[k] != control[k] for k in KEYS)
        or fixed["sha256"] != control["sha256"]
        or powered["prescribed_sha256"] != control["sha256"]
        or powered["prescribed_passed"] != control["passed"]
        or powered["prescribed_delivery"] != control["whole"]["delivery_fraction"]
        or powered["applied_torque_pn_nm"] != control["load_pn_nm"] * 0.5
        or abs(control["load_pn_nm"]) not in {720, 1080}
        or powered["stiffness_n_m"] != 100
        or powered["mode"] != "warm"
        or powered["dt_ps"] != 0.02
        or powered["pitch_ps"] != 150
        or powered["target_turns"] != 3
        or not 0 <= powered["start"] < 32
        or ARMS.get(powered["design"]) != (powered["driver_edit"], powered["follower_edit"])
    ):
        raise ValueError("Mismatched drive, installation or tooth edits")
    return dict(
        span=control["span_angstrom"],
        axial=control["axial_angstrom"],
        clock=control["clock"],
        motor=trace(powered, True),
        fixed=fixed,
    )


def trials(rig, name, selection):
    table = rig.table(name, "diagnostic")
    seen = set()
    for batch in table.iter_batches(batch_size=8):
        for row in batch.to_pylist():
            if row["mode"] != "warm" or row["setup"] not in selection:
                continue
            key = (row["setup"], row["design"])
            if key in seen or row["design"] not in ARMS:
                raise ValueError("Repeated or unknown installation")
            seen.add(key)
            yield key, row
    if len(seen) != len(selection) * len(ARMS):
        raise ValueError("Missing installation or design")


def comparison(rig, selection):
    cases = {}
    controls = {}
    for key, row in trials(rig, "long_drive", selection):
        # Compress before retaining the table. The full Python sample dictionaries
        # for every control would occupy hundreds of MB.
        controls[key] = (trace(row, False), {k: v for k, v in row.items() if k != "samples"})
    for key, row in trials(rig, "large_motor", selection):
        i, arm = key
        fixed, control = controls.pop(key)
        setting = dict(
            setup=i, start=row["start"], load=row["load_pn_nm"], sigma=row["sigma_multiplier"]
        )
        case = cases.setdefault(i, dict(setting, designs={}))
        if any(case[k] != v for k, v in setting.items()):
            raise ValueError("Unpaired installation")
        case["designs"][arm] = match(row, control, fixed)
    shapes = {}
    for a, b in ARMS.values():
        for rotor, edit in (("S16", a), ("S32", b)):
            name = f"{rotor}/{edit}"
            if name in shapes:
                continue
            v = rig.part(rotor, edit)
            source = np.r_[v.retained, np.full(len(v.caps), -1)]
            shapes[name] = player.sites(v.part, source)
    return dict(
        manifest=rig.sha256,
        cases=[cases[i] for i in selection],
        arms={k: [f"S16/{a}", f"S32/{b}"] for k, (a, b) in ARMS.items()},
        shapes=shapes,
    )


def export(snapshot, output, *, setup=None, sha256=None):
    if (
        output.resolve().is_relative_to(snapshot.resolve())
        or output.exists()
        or output.is_symlink()
    ):
        raise ValueError("Choose a new file outside the dataset snapshot")
    if setup is not None and (type(setup) is not int or not 0 <= setup < 64):
        raise ValueError("Choose a warm setup from 0 through 63")
    selection = range(64) if setup is None else [setup]
    data = comparison(LargeRig(snapshot, sha256=sha256), selection)
    write_player(data, output)
    return dict(
        manifest=data["manifest"],
        sha256=digest(output),
        installations=len(selection),
        trajectories=8 * len(selection),
    )


def write_player(data, output):
    """Share the two-drive player between AtomPile and an exported design."""
    template = Path(__file__).with_suffix(".html").read_text()
    renderer = Path(player.__file__).with_name("atoms.js").read_text()
    body = json.dumps(data, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    if any(template.count(x) != 1 for x in ("__RENDERER__", "__ARCHIVE__", "__NOTICE__")):
        raise ValueError("Missing template")
    content = (
        template.replace("__RENDERER__", renderer)
        .replace("__NOTICE__", escape(MOORE_NOTICE.read_text()))
        .replace("__ARCHIVE__", body)
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        stream.write(content)
