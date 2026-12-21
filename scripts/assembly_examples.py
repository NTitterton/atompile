"""Audit one recorded assembly brief, two adaptive searches and a matched hand edit."""

import argparse
import json
import shutil
from pathlib import Path

from atompile.fetch import atomic_json, digest
from nanollm.edit_exposure import recording
from nanollm.gears.panel import challenge, open_pair

BRIEF = Path("examples/briefs/assembly.json")
RECORDING = Path("examples/recordings/assembly.json")
PLAN = Path("configs/beam.json")


def read(path):
    return json.loads(path.read_bytes())


def compare(root):
    brief = read(BRIEF)
    key = digest(RECORDING)
    moves = recording(brief, RECORDING)
    adapter = read(RECORDING)["observations"]["adapter_sha256"]
    plan = read(PLAN)
    selected, outputs = {}, {}
    for name, rule in (
        ("learned", "greedy"),
        ("learned-eight", "best_two_pitch_utility"),
        ("learned-prior", "greedy"),
        ("model-full", "model_adapt"),
        ("uniform-full", "uniform_adapt"),
        ("manual", "manual"),
        ("manual-uncut", "manual"),
    ):
        path = root / name
        result, _, _, _ = open_pair(path)
        design = read(path / "design.json")
        if (
            design.pop("pair_sha256") != digest(path / "pair.json")
            or design != result["source"]
            or design["request"] != brief
            or design["selection"] != rule
            or design["adapter_sha256"]
            != (adapter if name.startswith(("learned", "model-")) else None)
        ):
            raise ValueError(f"Incorrect request or design for {name}")
        trials = len(design.get("attempts", ()))
        if name.startswith("learned"):
            adjusted = name == "learned-prior"
            trials = 8 if name == "learned-eight" else 1
            if (
                design["recorded_sha256"] != key
                or (design.get("edit_prior") == "teacher-slot-mixture-v1") != adjusted
                or len(design["attempts"]) != trials
                or design["program"] != list(moves["adjusted" if adjusted else "original"])
                or design["rank"] != 1
            ):
                raise ValueError(f"Unexpected recorded predictions for {name}")
        if name.endswith("-full"):
            trials = design["trials"]
            if (
                trials != 131
                or design["rounds"] != 4
                or design["seed"] != 347
                or not design["full_cycle_selection"]
                or digest(path / "search/results.json") != design["search_sha256"]
                or name == "model-full"
                and digest(path / "search/policy.json") != key
            ):
                raise ValueError(f"Different search or recording for {name}")
        if name == "learned-eight":
            # Same exported machine and trajectory. Do not invent another observation.
            if outputs["learned"] != result["files"]:
                raise ValueError("Eight proposals produced a different machine")
            report = read(root / "learned/panel/results.json")
        else:
            if not (path / "panel/results.json").is_file():
                raise FileNotFoundError(f"Run nanollm challenge {path} first")
            report = challenge(path, plan, 1)
        if (
            report["trials"]["nominal"] != result["simulation"]
            or report["primary"]["attempts"] != 15
        ):
            raise ValueError(f"Unmatched nominal simulation for {name}")
        outputs[name] = result["files"]
        selected[name] = dict(
            design_sha256=digest(path / "design.json"),
            pair_sha256=digest(path / "pair.json"),
            nominal=result["simulation"],
            half_step=report["trials"]["half_step"],
            primary=report["primary"],
            passed=[k for k, v in report["trials"].items() if k != "half_step" and v["admissible"]],
            codes=design["codes"],
            atoms=result["driver"]["atoms"] + result["follower"]["atoms"],
            screening_trials=trials,
            files=result["files"],
        )
    return dict(
        version="assembly-example-v1",
        request=brief,
        recording_sha256=key,
        adapter_sha256=adapter,
        plan_sha256=digest(PLAN),
        designs=selected,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("artifacts/examples"))
    p.add_argument("--report", type=Path, default=Path("reports/assembly-example.json"))
    p.add_argument("--export", type=Path)
    args = p.parse_args()
    report = compare(args.root)
    if args.export:
        args.export.mkdir(parents=True, exist_ok=True)
        for ext in ("mol", "xyz"):
            shutil.copyfile(
                args.root / f"learned-prior/pair.{ext}", args.export / f"adjusted.{ext}"
            )
    atomic_json(args.report, report)
    for key, value in report["designs"].items():
        print(
            key,
            value["primary"]["passed"],
            round(value["primary"]["unconditional_delivery"], 4),
            value["half_step"]["admissible"],
        )
