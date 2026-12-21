"""Check trained placements at peak reaction with two different bushing constraints."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

from nanollm.posttrain.moving_arena import MovingBrief
from nanollm.search.env import Episode

PLAN = Path("configs/beam.json")


def validate(brief, trial):
    """Recover each feedback value and chosen move from the drive experiment."""
    example = brief.example()
    if (
        MovingBrief(**trial["request"]) != brief
        or trial["id"] != example.id
        or not 1 <= len(trial["attempts"]) <= 5
    ):
        raise ValueError("Not a beam placement study")
    episode = Episode.from_example(example, len(trial["attempts"]))
    for attempt in trial["attempts"]:
        episode.step(attempt["code"])
    expected = episode.state.record()
    if any(trial[key] != value for key, value in expected.items()):
        raise ValueError("Saved history disagrees with measured outcomes")
    return expected["best"]


def choices(folders):
    brief = MovingBrief(**json.loads(PLAN.read_bytes())["brief"])
    selected = {}
    for folder in folders:
        if folder.name in selected:
            raise ValueError("Expected distinct policy names")
        selected[folder.name] = validate(brief, json.loads((folder / "design.json").read_bytes()))
    return selected


def evaluate(designs, stage, root, workers):
    selected = choices(designs)
    print("Policies", selected, flush=True)
    if stage == "check":
        return
    import beam_relax
    import beam_test
    import refine_beam
    import settle
    import support_check

    from nanollm.gears import beam, stationary

    frames = list(dict.fromkeys(selected.values()))
    base = root / "relax-beam"
    traces = root / "beam"
    cg = root / "refine-beam"
    ends = root / "ends"
    if stage in ("all", "panel"):
        plan = json.loads(PLAN.read_bytes())
        brief = MovingBrief(**plan["brief"])
        system = beam.recover()
        for code in frames:
            beam_test.check(
                system, plan, brief, code, traces, beam_test.source_digest(PLAN), workers
            )
        beam_relax.main(
            SimpleNamespace(frames=frames, traces=traces, dest=base, maxiter=3500, tolerance=0.01)
        )
    for support in ("whole", "ends"):
        if stage not in ("all", support):
            continue
        if support == "whole":
            refine_beam.run(SimpleNamespace(frames=frames, steps=1800, source=base, output=cg))
        else:
            support_check.experiment(SimpleNamespace(frames=frames, root=base, dest=ends))
        settle.run(
            SimpleNamespace(
                poses=frames,
                support=support,
                base=base,
                cg=cg,
                ends=ends,
                limit=1800,
                library=stationary.SHARED,
                dest=root / "settle",
            )
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("designs", type=Path, nargs="+")
    p.add_argument("--stage", choices=("check", "all", "panel", "whole", "ends"), default="all")
    p.add_argument("--root", type=Path, default=Path(".local"))
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    evaluate(args.designs, args.stage, args.root, args.workers)
