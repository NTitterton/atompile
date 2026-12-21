"""Reproduce the eight small-step right-angle diagnostics and export a local replay."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from nanollm.bevel import command, dynamics, geometry, view


def reproduce(folder, measure):
    items = []
    with gzip.open("reports/bevel-diagnostic.json.gz") as source:
        records = json.load(source)["rows"]
    for index, label in ((1280, "1.375 Å out"), (-1, "Drawing")):
        design = (
            dynamics.Design() if index == -1 else dynamics.Design(geometry.Mount(1.375, 1.375, 0))
        )
        for duration, load in ((36, 810), (18, 360)):
            path = folder / f"{index}-{duration}"
            if measure and not path.exists():
                trial = dynamics.Run(duration, load, False, 0.005)
                command.measure(path, design, trial, both=True, progress=True)
            batch = json.loads((path / "result.json").read_bytes())
            new = view.session(path, label, batch)
            if [q["goal"] for q in new] != [load, -load]:
                raise ValueError("Expected two directions")
            for observed in batch["launches"]:
                trial = observed["trial"]
                if trial["pitch_ps"] != duration or trial["dt"] != 0.005:
                    raise ValueError("Different simulation")
                (r,) = [r for r in records if r["index"] == index and trial == r["trial"]]
                for key in ("steps", "status", "design", "violations"):
                    if r[key] != observed[key]:
                        raise ValueError(f"Different {key}")
                for key in (
                    "delivery",
                    "load_ev",
                    "peak_input_pn_nm",
                    "r_over_sigma",
                    "phase_teeth",
                    "change_ev",
                    "net_ev",
                ):
                    np.testing.assert_allclose(observed[key], r[key], atol=2e-7, rtol=1e-6)
                for name, v in r["peak_nn"].items():
                    np.testing.assert_allclose(observed["peak_nn"][name], v, atol=2e-7, rtol=1e-6)
            items.extend(new)
    return items


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="New replay file with .html extension")
    parser.add_argument("--runs", type=Path, default=Path("runs/bevel-views"))
    parser.add_argument("--measure", action="store_true", help="Run missing pairs before exporting")
    args = parser.parse_args()
    if args.out.exists() or args.out.suffix != ".html":
        parser.error("Choose an unused .html destination")
    items = reproduce(args.runs, args.measure)
    view.render(items, args.out)
    print(
        args.out,
        len(items),
        "runs",
        sum(r["count"] for r in items),
        "frames",
        args.out.stat().st_size,
        "bytes",
    )


if __name__ == "__main__":
    main()
