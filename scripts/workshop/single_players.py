"""Measure both independent implementations or compare the two fresh passes on CPU."""

import argparse
from pathlib import Path

from nanollm.workshop import single_players as q


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=(*q.STAGES, "record", "verify", "check"))
    p.add_argument("--fit", required=True)
    p.add_argument("--models", type=Path)
    p.add_argument("--cache", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--again", type=Path)
    p.add_argument("--choices")
    p.add_argument("--checkpoints", type=Path, default=q.backbone.CHECKPOINTS)
    p.add_argument("--reserve-gb", type=float, default=10)
    a = p.parse_args()
    gpu = a.stage in q.STAGES
    public = a.stage == "check"
    if (
        gpu != bool(a.cache)
        or gpu != bool(a.models)
        or bool(a.again) != (not public and not gpu)
        or public != bool(a.choices)
        or public == bool(a.output)
    ):
        p.error("Use separate cache and prediction folders only in their respective stages")
    if gpu:
        q.predict(a.output, a.stage, a.models, a.cache, a.checkpoints, a.fit, reserve=a.reserve_gb)
        return
    if public:
        note, *_ = q.locked(a.choices)
        if note["fit"] != a.fit:
            p.error("Different fitted players")
        result = a.choices, note["readouts"]
    else:
        result = q.publish(
            a.output, a.again, a.fit, reserve=a.reserve_gb, verify=a.stage == "verify"
        )
    print(a.stage, *result, flush=True)


if __name__ == "__main__":
    main()
