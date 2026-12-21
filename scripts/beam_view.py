"""Build a self-contained offline player from verified beam trajectories."""

import argparse
import json
from pathlib import Path

import numpy as np

from atompile.fetch import digest
from nanollm.gears.beam import recover
from nanollm.gears.dynamics import COLUMNS
from nanollm.gears.player import compact, samples, sites


def cases(source, measurement, root, axes_data):
    result = {}
    key = measurement["program"]
    if key != "original" and (len(key) != 3 or not key.isdigit()):
        raise ValueError("Invalid program")
    for label, fields in measurement["cases"].items():
        if not label.replace("_", "").isalnum():
            raise ValueError("Invalid condition")
        path = root / key / label
        row = json.loads(path.with_suffix(".json").read_bytes())
        record = row["result"]
        if (
            row["input_sha256"] != source.report["source_sha256"]
            or row["recipe"] != measurement["recipe"]
            or row["axes"] != measurement["axes"]
            or row["case"] != axes_data[label]
            or row["trajectory_columns"] != list(COLUMNS)
            or not all(record[k] == v for k, v in fields.items())
        ):
            raise ValueError("Changed experiment")
        payload = dict(status=record["status"], reason=record.get("reason"))
        if row["trace_sha256"] is not None:
            tracefile = path.with_suffix(".npy")
            if digest(tracefile) != row["trace_sha256"]:
                raise ValueError("Unverified motion")
            trace = np.load(tracefile, allow_pickle=False)
            telemetry = samples(trace, source.mesh, record)
            payload.update(
                trace=compact(telemetry),
                sha256=row["trace_sha256"],
                duration=record["elapsed_ps"],
                span=record["span_angstrom"],
                axial=record["axial_angstrom"],
                load=record["load_pn_nm"],
                pitch=record["pitch_ps"],
                delivery=record["delivery_fraction"],
                ok=record["admissible"],
                work=record["load_work_ev"],
                peak=record["peak_reaction_nn"],
                gap=record["min_r_over_sigma"],
                step=record["dt_ps"],
                phase=record["peak_phase_teeth"],
                tracking=record["ratio_fraction"],
            )
        result[label] = payload
    return dict(program=key, summary=measurement["summary"], cases=result)


def build(a):
    source = recover()
    plan = json.loads(a.plan.read_bytes())
    report = json.loads(a.panel.read_bytes())
    if digest(a.plan) != report["plan_sha256"]:
        raise ValueError("Incompatible case panel")
    payload = dict(
        first=sites(source.mesh.driver),
        last=sites(source.mesh.follower),
        study=digest(a.panel),
        source=source.report["source_sha256"],
        support=plan["brief"]["support"],
        conditions=plan["cases"],
        count=source.report["active_atoms"],
        runs={
            name: cases(source, m, a.root, plan["cases"])
            for name, m in report["measurements"].items()
        },
    )
    template = Path("src/nanollm/gears/beam_player.html").read_text()
    from html import escape

    notice = Path("third_party/Diamond_Machine_Parts.LICENSE").read_text()
    encoded = json.dumps(payload, ensure_ascii=True, separators=(",", ":"), allow_nan=False)
    encoded = encoded.replace("<", "\\u003c")
    shader = Path("src/nanollm/gears/atoms.js").read_text()
    text = (
        template.replace("@@ATOMS@@", shader)
        .replace("@@NOTICE@@", escape(notice))
        .replace("@@DATA@@", encoded)
    )
    a.output.parent.mkdir(exist_ok=True, parents=True)
    a.output.write_text(text)
    print(a.output, len(text), "characters", len(payload["runs"]), "placements")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--panel", type=Path, default=Path("reports/beam-panel.json"))
    p.add_argument("--plan", type=Path, default=Path("configs/beam.json"))
    p.add_argument("--root", type=Path, default=Path(".local/beam"))
    p.add_argument("--output", type=Path, default=Path("examples/beam/gears.html"))
    build(p.parse_args())
