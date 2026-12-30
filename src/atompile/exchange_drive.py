"""Pair the successful step-34 static repair with three same-mass controls."""

from __future__ import annotations

from . import trim_scores as previous

grid = previous.grid
motion = grid.motion
PIN = "ab27ee508695fe068b801c6c3952baf184c1c7c85160252968e6f7c47b1344f1"
PARENT = "both-34"
PRIMARY = "both-34-042"
LEARNED = "both-34-123"
SEARCH = "both-34-163"
MASS = 122_294_479
STATIC = {PARENT: 5, PRIMARY: 8, LEARNED: 6, SEARCH: 6}
NAMES = tuple(STATIC)
CONTROLS = grid.CONTROLS
DRIVE = "speed"


def validate(cfg, settings, drawings, static):
    if (
        cfg["version"] != "exchange-drive-1"
        or cfg["parent"] != PARENT
        or cfg["primary"] != PRIMARY
        or cfg["positions"] != motion.POSITIONS
        or cfg["passes"] != 2
        or cfg["integrations"] != 256 * len(NAMES)
        or cfg["mass_mDa"] != MASS
        or cfg["drawings"] != STATIC
        or tuple(cfg["reference"]) != CONTROLS
        or cfg["torque_pN_nm"] != grid.MIDDLE
        or cfg["settings"]
        != {
            key: settings[key]
            for key in (
                "span_A",
                "axial_A",
                "register",
                "pitch_ps",
                "pitches",
                "support_nN",
                "supply_cap_eV",
                "conditions",
                "drivers",
                "panels",
            )
        }
        or settings["loads_pN_nm"][grid.SLOT] != grid.MIDDLE
        or sorted(drawings) != list(NAMES)
        or set(static) != set(NAMES)
    ):
        raise ValueError("Different matched drive study")
    parent = drawings[PARENT]
    locked = ("driver", "driver_atoms", "follower_atoms", "mass_mDa", "diameters_A", "envelope_A")
    if len({d["follower"] for d in drawings.values()}) != len(NAMES) or len(
        {d["carbon_sha256"] for d in drawings.values()}
    ) != len(NAMES):
        raise ValueError("Reused drawing")
    for name, expected in STATIC.items():
        d, grade = drawings[name], static[name]
        if (
            any(d[k] != parent[k] for k in locked)
            or d["mass_mDa"] != MASS
            or grade["mass_mDa"] != MASS
            or grade["nominal_pN_nm"] != grid.MIDDLE
            or grade["successes"] != expected
            or grade["passed"] is not (expected == 8)
            or (name != PARENT and (d["parent"] != PARENT or name != f"{PARENT}-{d['move']:03d}"))
        ):
            raise ValueError("Changed edit, envelope, mass or measured response")


def compare(fresh, prior):
    if set(fresh) != set(NAMES) or set(prior) != set(CONTROLS):
        raise ValueError("Missing drive candidates or comparisons")
    baseline = grid.launches.matched(fresh[PARENT])
    compare_to = {PARENT: fresh[PARENT], **prior}
    for panel in prior.values():
        grid.launches.matched(panel)
    tags = {}
    for name, t in fresh.items():
        v = previous.services(t)
        tags[name] = dict(
            **previous.comparisons.row(MASS, STATIC[name], v),
            starts=grid.launches.paired_counts(baseline, grid.launches.matched(t)),
            comparisons={
                k: previous.comparisons.compare(ref, t)
                for k, ref in compare_to.items()
                if name != k
            },
        )
    q = tags[PRIMARY]["services"]
    return dict(
        primary=PRIMARY,
        service=DRIVE,
        passes=q[DRIVE]["qualifies"],
        qualifies={m: r["qualifies"] for m, r in q.items()},
        paired=tags,
    )
