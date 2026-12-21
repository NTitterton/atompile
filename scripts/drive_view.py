"""Create a self-contained inspection of all 75 actions on each of 72 measured briefs."""

from __future__ import annotations

import argparse
import base64
import json
import math
from pathlib import Path

import numpy as np

from atompile.curriculum import examples
from atompile.fetch import digest
from nanollm import drive_game
from nanollm.gears import kinetic, moving, transfer
from nanollm.posttrain.moving_arena import CENTER, MovingBrief
from nanollm.revision.episode import feedback
from nanollm.revision.questions import original_path

TEMPLATE = Path("src/nanollm/drive_lab.html")
RESULT = Path("examples/drive/lab.html")
ORDER = sorted(range(36), key=lambda i: tuple(kinetic.OFFSETS[[3, 2, 1, 0], i]))


def number(v, decimals=3):
    return None if v is None or not math.isfinite(v) else round(float(v), decimals)


def carbon(rotor):
    """Encode C positions in the local rotor frame to a hundredth of an angstrom."""
    mask = rotor.atoms.numbers == 6
    coords = rotor.atoms.xyz[mask]
    integral = np.rint(coords * 100)
    if not len(coords) or not np.all(np.abs(integral) < 32767):
        raise ValueError("Invalid coordinate data")
    return dict(
        teeth=rotor.teeth,
        r=round(rotor.radius, 3),
        sites=len(coords),
        xyz=base64.b64encode(integral.astype("<i2").tobytes()).decode("ascii"),
    )


def profile(d, ok, accurate, limit):
    """Keep all 36 classifications. Multiple threshold failures get their own label."""
    state = d["state"]
    result = np.full(state.shape, "?", dtype="U1")
    result[ok] = "P"
    result[(state == 0) & ~accurate] = "W"
    for j, letter in enumerate("SCUBN", 1):
        result[state == j] = letter
    flags = np.stack(
        [
            d["peak_reaction_nn"] > limit,
            (np.abs(d["ratio_fraction"] - 1) > 0.05) | (d["peak_phase_teeth"] > 0.3),
            d["min_r_over_sigma"] < 0.68,
        ]
    )
    off = accurate & ~ok
    for flag, letter in zip(flags, "FTG", strict=True):
        result[off & flag] = letter
    result[off & (flags.sum(axis=0) > 1)] = "M"
    if np.any(result == "?"):
        raise ValueError("Unclassified motion screen")
    return result[:, ORDER]


def describe(row, ex, saved, rotors):
    b = MovingBrief(**json.loads(ex.details))
    grid = transfer.grid_for(b.mesh)
    for rotor in (grid.mesh.driver, grid.mesh.follower):
        if rotor.key not in rotors:
            rotors[rotor.key] = carbon(rotor)
    data = b.outcomes()
    utility, ok, accurate = kinetic.assess(data, b.support, b.goal)
    seen = profile(data, ok, accurate, b.support)
    measures = feedback(data, b, ex.actions)
    scores = []
    for i, (item, ref) in enumerate(zip(measures, row.table, strict=True)):
        codes = "".join(seen[i])
        if (
            ref.code != item["code"]
            or not math.isclose(item["robust"], ref.robust, abs_tol=1e-10)
            or item["passed"] != codes.count("P")
            or (codes[ORDER.index(CENTER)] == "P") != ref.nominal_pass
        ):
            raise ValueError("Inconsistent observed measurements")
        worst = ORDER.index(int(np.argmin(utility[i])))
        scores.append(
            [
                ref.robust,
                number(ref.nominal, 4),
                number(ref.spacing),
                number(ref.axial),
                number(ref.peak_nn, 2),
                number(ref.min_ratio),
                codes,
                worst,
                number(data["initial_phase_teeth"][i, CENTER], 6),
                number(data["delivery_fraction"][i, CENTER], 4) if accurate[i, CENTER] else None,
            ]
        )
    return dict(
        id=row.id,
        cue=ex.prompt.splitlines()[2].replace("Trial 220 at nominal settings ", ""),
        mesh=b.mesh,
        load=b.load,
        speed=b.pitch,
        support=b.support,
        goal=b.goal,
        overload=moving.LOADS[moving.LOADS.index(b.load) + 1],
        span=[number(b.physical(f"{i}00")["span_angstrom"]) for i in range(5)],
        axial=[number(b.physical(f"0{i}0")["axial_angstrom"]) for i in range(5)],
        error=number(grid.span[1] - grid.span[0]),
        actions=scores,
        moves=saved,
    )


def payload():
    source = original_path("test")
    saved = json.loads(drive_game.POLICIES.read_bytes())
    if digest(source) != transfer.read(source.with_suffix(".json"))["sha256"]:
        raise ValueError("Different source examples")
    original = {ex.id: ex for ex in examples([source])}
    test = drive_game.load(sha256=saved["preview"])["test"]
    if {row.id for row in test} != set(saved["proposals"]):
        raise ValueError("Different panels")
    rotors = {}
    items = [describe(r, original[r.id], saved["proposals"][r.id], rotors) for r in test]
    return dict(
        items=items,
        rotors=rotors,
        menu=drive_game.ACTIONS,
        center=ORDER.index(CENTER),
        panel=saved["source"],
        preview=saved["preview"],
        source="https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3",
    )


def build(dest):
    data = json.dumps(
        payload(), ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).replace("<", r"\u003c")
    notice = Path("third_party/Diamond_Machine_Parts.LICENSE").read_text()
    template = TEMPLATE.read_text()
    if template.count("__LAB_DATA__") != 1 or template.count("__CAD_NOTICE__") != 1:
        raise ValueError("Missing data or credits")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(template.replace("__LAB_DATA__", data).replace("__CAD_NOTICE__", notice))
    print(dest, dest.stat().st_size, "bytes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", nargs="?", type=Path, default=RESULT)
    build(parser.parse_args().dest)
