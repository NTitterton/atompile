"""Select a common six-ps window on the first shared full turn, using only the intact peak."""

from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from atompile.fetch import digest
from nanollm.gears import exchange, interface, mount_game, panel, segment, speed, tandem, tournament


def crop(time, force):
    t = np.asarray(time)
    f = np.asarray(force)
    if (
        t.ndim != 1
        or t.shape != f.shape
        or not np.isfinite([t, f]).all()
        or len(t) < 2
        or t[0] != 0
        or t[-1] < 6
        or (np.diff(t) <= 0).any()
    ):
        raise ValueError("Invalid reference trajectory")
    peak = int(np.argmax(f))
    start = max(0, min(int(np.floor(t[-1] - 6)), int(round(t[peak])) - 3))
    return start, float(t[peak])


def build(base, study, request):
    arena = speed.FullArena(mount_game.read(study))
    plan = mount_game.read(request)
    anchor = arena.convert(arena.cfg["anchor"])
    placement = tandem.Mount(*anchor[2:])
    if plan["version"] != "speed-window-v1" or plan["masks"] != {
        "tips": anchor[:2],
        "intact": [0, 0],
    }:
        raise ValueError("Wrong crossover pair")
    experiments = []
    for ps in plan["pitch_order_ps"]:
        folder = base / str(ps)
        folder.mkdir(exist_ok=True, parents=True)
        brief = SimpleNamespace(**dict(arena.cfg["duty"], load=plan["load_pn_nm"], pitch=ps))
        results = {}
        for design, (a, b) in plan["masks"].items():
            root = folder / design
            tag = dict(
                study="speed-window",
                program=[a, b, *anchor[2:]],
                request=digest(request),
                study_sha256=digest(study),
                producer=digest(Path(__file__)),
                pitch_ps=ps,
            )
            if not root.exists():
                exchange.package(
                    root, arena.a[a], arena.b[b], placement, brief, dt=plan["dt_ps"], provenance=tag
                )
            pair = panel.open_pair(root)[0]
            if pair["source"] != tag:
                raise ValueError("Existing window provenance differs")
            results[design] = dict(sha256=digest(root / "pair.json"), simulation=pair["simulation"])
            m = pair["simulation"]
            print(
                ps,
                design,
                m["status"],
                m["admissible"],
                m.get("peak_reaction_nn"),
                m.get("delivery_fraction"),
                flush=True,
            )
        experiments.append(dict(pitch_ps=ps, results=results))
        if any(not r["simulation"]["accurate"] for r in results.values()):
            continue
        trace = np.load(folder / "intact" / "motion.npy", mmap_mode="r", allow_pickle=False)
        t, peak = crop(trace[:, 0], trace[:, pair["trajectory_columns"].index("reaction_nn")])
        for name in results:
            frame = segment.from_pair(folder / name, t)
            interface.seed(frame)
        cfg = dict(
            study="fast",
            start_ps=t,
            pairs=list(plan["masks"]),
            plans=plan["plans"],
            peak_ps=peak,
            selected_ps=ps,
            protocol=plan,
            screen=experiments,
        )
        tournament.save(base / "selected.json", cfg)
        print("Selected", folder, t, peak, flush=True)
        return
    raise ValueError("No balanced common turn")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("artifacts/examples/window"))
    p.add_argument("--study", type=Path, default=Path("configs/speed.json"))
    p.add_argument("--request", type=Path, default=Path("configs/speed-window.json"))
    a = p.parse_args()
    build(a.root, a.study, a.request)
