"""Compare tooth edits across the 64 held-out 4:1 installations without a simulator."""

from __future__ import annotations

import json
import math
from html import escape
from pathlib import Path

from nanollm.synthesis.space import program_codes
from nanollm.transmission import reducer

from . import coupled, reducer_report
from .atlas import referenced
from .fetch import digest
from .integrated import same
from .resources import MOORE_NOTICE
from .snapshot import Snapshot

# The archived copy uses normalized JSON whitespace, unlike the original config.
PLAN = "45c5af8eb4dae5536f7d454a12d6f326152ed2c58a5fd8b1ee9d938bf6bae19c"


def movement(row):
    """Fraction of one turn reached in the requested direction, even on early stops."""
    turns, work = row["follower_turns"], row["load_work_ev"]
    if row["status"] == "unseated":
        if turns is not None or work is not None:
            raise ValueError("Unseated pair with measured work or motion")
        return 0.0, 0.0
    load = row["load_pn_nm"]
    if not load or any(v is None or not math.isfinite(v) for v in (load, turns, work)) or work < 0:
        raise ValueError("Invalid output travel or work")
    return -math.copysign(1.0, load) * turns, work


def panel(plan, seal, report, motion, parts):
    if reducer.fingerprint(plan) != PLAN or len(motion) != 5120:
        raise ValueError("Expected the full v1 reduction study")
    programs = reducer.programs(plan)
    codes = [program_codes(p) for p in programs]
    axes = reducer.installations(plan)
    selected = {}
    for name in plan["roles"]:
        actions = seal["roles"][name]["choices"]
        if len(actions) != 64 or len(set(actions)) != 1 or actions[0] not in range(16):
            raise ValueError("Expected one constant first choice per policy")
        selected[name] = actions[0]
    # The displayed IDs must be physical row numbers for the pair export command.
    cases = []
    windows = [i for i in range(64) if i % 8 in plan["refine_slots"]]
    for n, row in enumerate(motion):
        fine = n >= 4096
        i, rem = divmod(n % 4096, 64)
        if fine:
            i = windows[i]
        j, k = divmod(rem, 4)
        if (
            (row["ordinal"], row["candidate"], row["challenge"], row["refined"]) != (i, j, k, fine)
            or row["codes"] != codes[j]
            or row["admissible"] == bool(row["failures"])
        ):
            raise ValueError("Invalid 4:1 trial order, codes or verdict")
        if fine:
            cases[64 * i + 4 * j + k][-1] = [n, row["admissible"]]
        else:
            travel, work = movement(row)
            cases.append(
                [
                    row["credit"],
                    row["failures"],
                    row["peak_reaction_nn"],
                    row["late_throughput"],
                    work,
                    row["min_r_over_sigma"],
                    travel,
                    None,
                ]
            )
    rebuilt = reducer_report.compare(plan, seal, motion)
    rebuilt["seal"] = reducer.fingerprint(seal)
    if not same(rebuilt, report):
        raise ValueError("Trial results differ from the paired comparison")
    return dict(
        cases=cases,
        windows=[[w.load, w.pitch, w.span, w.axial] for w in axes],
        programs=codes,
        atoms=[parts["S8", a] + parts["S32", b] for a, b, *_ in programs],
        selected=selected,
        comparison=report["primary"],
        agreement=report["step_agreement"],
    )


def load(snapshot):
    def evidence(name):
        key = f"provenance/reducer/{name}.json"
        return json.loads(referenced(snapshot.root, snapshot.files, key).read_bytes())

    parts = {}
    for batch in snapshot.batches(
        "reducer_parts", "reference", columns=["part", "edit", "atomic_numbers"], batch_size=1
    ):
        part, edit = batch[0][0].as_py(), batch[1][0].as_py()
        parts[part, edit] = len(batch[2][0])
    if len(parts) != 8:
        raise ValueError("Missing reducer parts")
    rows = []
    for batch in snapshot.batches("reducer_motion", "test"):
        for row in batch.to_pylist():
            coupled.verify(dict(row, clamped=False), teeth=(8, 32))
            rows.append(row)
    return panel(evidence("protocol"), evidence("sealed"), evidence("report"), rows, parts)


def render(data):
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    if template.count("__RESULTS__") != 1 or template.count("__NOTICE__") != 1:
        raise ValueError("Invalid reducer template")
    body = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")
    return template.replace("__NOTICE__", escape(MOORE_NOTICE.read_text())).replace(
        "__RESULTS__", body
    )


def export(snapshot, output, *, sha256=None):
    if (
        output.resolve().is_relative_to(snapshot.resolve())
        or output.exists()
        or output.is_symlink()
    ):
        raise ValueError("Choose a new file outside the dataset snapshot")
    source = Snapshot(snapshot, sha256=sha256)
    data = load(source)
    content = render(data)
    output.parent.mkdir(exist_ok=True, parents=True)
    with output.open("x", encoding="utf-8") as f:
        f.write(content)
    return dict(
        snapshot=source.sha256,
        trials=len(data["cases"]),
        repeats=1024,
        comparison=data["comparison"],
        file=digest(output),
    )
