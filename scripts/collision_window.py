"""Follow a second interval ending exactly at the first recorded rigid collision."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np

from atompile.fetch import digest
from nanollm.gears import interface, mount_game, panel, segment, tournament


def first_collision(screen):
    for row in screen:
        edited = row["results"]["tips"]["simulation"]
        control = row["results"]["intact"]["simulation"]
        if (
            edited["admissible"]
            and control["status"] == "collision"
            and 6 <= control["elapsed_ps"] <= edited["elapsed_ps"]
        ):
            return row["pitch_ps"], control["elapsed_ps"] - 6.0
    raise ValueError("No comparable six-ps interval ending at a collision")


def prepare(root):
    source = root / "selected.json"
    info = mount_game.read(source)
    if info["study"] != "fast" or info["pairs"] != ["tips", "intact"]:
        raise ValueError("Different paired study")
    ps, start = first_collision(info["screen"])
    for key in info["pairs"]:
        folder = root / str(ps) / key
        data = panel.open_pair(folder)[0]
        record = next(r["results"][key] for r in info["screen"] if r["pitch_ps"] == ps)
        if (
            record["sha256"] != digest(folder / "pair.json")
            or record["simulation"] != data["simulation"]
        ):
            raise ValueError("Changed source pair")
        trace = np.load(folder / "motion.npy", mmap_mode="r", allow_pickle=False)
        if key == "intact" and not math.isclose(
            trace[-1, 0], start + 6.0, rel_tol=0, abs_tol=1e-10
        ):
            raise ValueError("Window does not end at the collision")
        frame = segment.from_pair(folder, start)
        interface.seed(frame)
    result = {k: v for k, v in info.items() if k != "peak_ps"}
    result.update(
        study="collision",
        start_ps=start,
        selected_ps=ps,
        primary=digest(source),
        producer=digest(Path(__file__)),
    )
    tournament.save(root / "collision.json", result)
    print("Interval", ps, start, start + 6)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("artifacts/examples/window"))
    prepare(p.parse_args().root)
