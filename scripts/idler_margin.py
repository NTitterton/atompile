"""Measure how sensitive the single four-cycle pass is to integration and installation."""

import argparse
import platform
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from atompile.fetch import digest
from nanollm.transmission import dynamics as dyn
from nanollm.transmission import export, play

PARENT = Path("reports/idler.json")


def panel():
    """Explore one already identified result. No new selection, seeds or model fitting."""
    case = play.panel(play.plan()["test"], "endurance")[3]
    yield "replay", case, 0.005
    yield "half_step", case, 0.0025
    yield "two_fs", case, 0.002
    for key in ("dx1", "dz1", "dx2", "dz2"):
        for sign, value in (("minus", -0.01), ("plus", 0.01)):
            yield (
                f"{key}_{sign}",
                replace(case, **{key: round(getattr(case, key) + value, 6)}),
                0.005,
            )


def peaks(train, trace):
    if trace is None:
        return []
    _, reaction = dyn.diagnostics(train, trace)
    travel = np.abs((trace[:, 1] - trace[0, 1]) / train.periods[0])
    if (np.diff(travel) < -1e-9).any() or travel[-1] > 64 + 1e-7:
        raise ValueError("Unexpected driver travel")
    # Assign exact cycle boundaries to the next interval except at the end.
    labels = np.minimum(3, np.floor((travel + 1e-9) / 16)).astype(int)
    return [reaction[labels == i].max(axis=0).tolist() for i in range(int(labels[-1]) + 1)]


def run(root, report, verify):
    if verify and not report.is_file():
        raise FileNotFoundError(report)
    program, origin = export.select(PARENT, "model_play")
    domain = dyn.Domain()
    recipe = dict(
        parent=origin,
        program=list(program),
        case=3,
        stage="endurance",
        script=digest(Path(__file__)),
        native=[digest(dyn.LIBRARY), digest(play.parts.LIBRARY)],
        system=platform.system(),
        cpu=platform.machine(),
    )
    play.checked(root / "protocol.json", recipe, not verify)
    runs = {}
    for key, duty, dt in panel():
        where = root / key
        if not verify and not where.exists():
            export.build(domain, where, program, duty, dt=dt, pitches=64, origin=origin)
        train, _, trace, doc = export.verify(domain, where)
        if (
            train.program != program
            or train.duty != duty
            or doc["origin"] != origin
            or doc["protocol"] != dict(dt=dt, pitches=64)
        ):
            raise ValueError("Different case or program")
        m = doc["simulation"]
        peak = peaks(train, trace)
        if peak and np.max(peak) != m["peak_reaction_nn"]:
            raise ValueError("Missing force maximum")
        runs[key] = dict(
            sha256=digest(where / "transmission.json"),
            duty=asdict(duty),
            dt_ps=dt,
            peaks_by_turn_nn=peak,
            result=m,
        )
        print(key, m["status"], m["admissible"], m.get("peak_reaction_nn"), flush=True)
        del trace
    play.checked(report, dict(recipe=recipe, runs=runs), not verify)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/idler-margin"))
    p.add_argument("--report", type=Path, default=Path("reports/idler-margin.json"))
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    run(args.root, args.report, args.verify)
