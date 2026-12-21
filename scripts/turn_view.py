"""Show 75 possible mountings together with the four measured motions of each."""

from __future__ import annotations

import argparse
import base64
import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import turn_entries as entries
import turn_results as results

from atompile.fetch import digest
from atompile.snapshot import Snapshot
from nanollm.gears import turn_arrays as ta
from nanollm.gears import turn_exam as exam
from nanollm.gears import turn_metrics as metrics
from nanollm.gears.coordinate_inputs import parse

TEMPLATE = Path(__file__).with_suffix(".html")
DEFAULT = Path("examples/drive/turns.html")
DATA = "<!-- TURN_PAYLOAD -->"
REPORTS = Path("reports")
SCALARS = (
    "delivery_fraction",
    "peak_reaction_nn",
    "min_r_over_sigma",
    "ratio_fraction",
    "peak_phase_teeth",
    "elapsed_ps",
    "energy_error_fraction",
)
MAIN = {
    "main/full.sft": "Full turns · supervised",
    "main/full.league": "Full turns · self-play",
    "main/full.direct": "Full turns · direct reward",
    "main/full.league.8029": "Full turns · deployed individual",
    "main/short.transfer": "Short supervision · full self-play",
    "main/short.sft": "Short runs · supervised",
    "main/short.league": "Short runs · self-play",
    "main/base": "Base GPT-OSS",
    "main/v1": "Original placement adapter",
    "coordinates-full/geometry.league": "Geometry · self-play",
    "coordinates-full/spatial.league": "Geometry and language · self-play",
    "field-full/contact.league": "Static contacts · self-play",
    "field-full/field.league": "Contacts and language · self-play",
    "fast/fast.league": "Estimated motions · self-play",
    "fast/fast.direct": "Estimated motions · direct reward",
    "fast/fast_gpt.sft": "Motion and language · supervised",
    "fast/fast_gpt.league": "Motion and language · self-play",
    "fast/fast_gpt.direct": "Motion and language · direct reward",
    "fast/interpolated": "Choose by estimated work",
    "scan/log.search": "Choose by log energy estimates",
    "probes/joint.league.ensemble.adaptive_selected": "Five probes · adaptive",
    "probes/joint.league.ensemble.fixed_selected": "Five probes · fixed",
    "probes/geometry.league.ensemble.adaptive_selected": "Geometry probes · adaptive",
    "probes/geometry.league.ensemble.fixed_selected": "Geometry probes · fixed",
    "main/short_delivery": "Highest short-run delivery",
    "main/center": "Central mounting",
}
PRACTICE = {
    "geometry.sft": "Short geometry · supervised",
    "geometry.league": "Short geometry · self-play",
    "geometry.direct": "Short geometry · direct reward",
    "spatial.league": "Short geometry and language · self-play",
}


def binary(x, kind):
    raw = np.ascontiguousarray(x, dtype=kind).tobytes()
    return base64.b64encode(raw).decode("ascii")


def policies(practice, ids):
    if practice:
        path = REPORTS / "coordinates-short-choices.csv.gz"
        pin = json.loads((REPORTS / "coordinates-short.json").read_bytes())["choices"]
        if digest(path) != pin:
            raise ValueError("Different validation positions")
        with gzip.open(path, "rt") as f:
            r = [q for q in csv.DictReader(f) if q["role"] == "validation"]
        if [q["id"] for q in r] != ids:
            raise ValueError("Different validation questions")
        return pin, [(name, label, [q[name] for q in r]) for name, label in PRACTICE.items()]
    e = entries.Entries()
    if e.collect() != json.loads(entries.REPORT.read_bytes()) or e.ids["all"] != ids:
        raise ValueError("Unregistered test decisions")
    return digest(entries.REPORT), [
        (key, label, e.answers["all/" + key]) for key, label in MAIN.items()
    ]


def source(split, folder):
    outcome = REPORTS / ("full-" + split + ".json")
    if split == "test" and not entries.REPORT.is_file():
        raise ValueError("Commit the entries before opening the test")
    ref = json.loads(outcome.read_bytes())
    book = json.loads((REPORTS / "full-states.json").read_bytes())["roles"][split]
    infos = {
        "prompts": book["prompts"],
        "cycles": ref["roles"][split]["cycles"],
        "motions": ref["motions"],
    }
    if folder:
        pin = json.loads((REPORTS / "full-turns.json").read_bytes())["sha256"]
        db = Snapshot(folder, sha256=pin)
        import pyarrow as pa

        panels = tuple(
            pa.Table.from_batches(list(db.batches(k, split, batch_size=4096))) for k in infos
        )
    else:
        cache = results.store.CACHE
        panels = tuple(
            exam.parquet(cache / k / (split + ".parquet"), info["sha256"])
            for k, info in infos.items()
        )
    questions, labels, motions = panels
    q = questions.to_pylist()
    if split == "test" and q != exam.questions():
        raise ValueError("Mismatched questions")
    ids = [row["id"] for row in q]
    data = ta.unpack("cycles", labels, ids)
    if (
        len(set(ids)) != ta.SIZES[split]
        or len(motions) != infos["motions"]["rows"]
        or np.min(data["motion"]) != 0
        or np.max(data["motion"]) != len(motions) - 1
        or len(np.unique(data["motion"])) != len(motions)
        or len(motions) > 65535
    ):
        raise ValueError("Wrong questions or physical references")
    return q, data, motions, digest(outcome)


def describe(q, links, motions):
    result = []
    for row in q:
        p = parse(row["prompt"])
        result.append(
            dict(
                id=row["id"],
                mesh=p.mesh,
                load=p.load,
                pitch=p.pitch,
                limit=p.support,
                cohort=row["cohort"],
                goal=p.goal,
                span=p.span,
                step=p.width,
                axial=p.axial,
                rise=p.step,
            )
        )

    def column(key):
        return np.asarray([r[key] for r in result])[:, None, None]

    x, y, z = np.array([[int(n) for n in code] for code in ta.CODES]).T
    clocks = np.take([0, 1, 3], z)[None, :, None]
    expected = dict(
        span_angstrom=column("span") + column("step") * x[None, :, None] + [0, -0.19, 0.19, 0],
        axial_angstrom=column("axial") + column("rise") * y[None, :, None] + [0, 0.71, -0.71, 0],
        load_pn_nm=column("load") * [1, 1.35, 1.35, -1],
        pitch_ps=column("pitch") * [1, 0, 0, 0] + [0, 36, 36, 36],
        clock=clocks,
        dt_ps=0.005,
        cold_start=[False, False, False, True],
        sigma_multiplier=[1.0, 1.005, 0.995, 1.0],
    )
    for key, values in expected.items():
        if not np.allclose(motions[key].to_numpy()[links], values, rtol=0, atol=1e-7):
            raise ValueError(f"Wrong field for displayed installation: {key}")
    if not (motions["mesh"].to_numpy()[links] == column("mesh")).all():
        raise ValueError("Wrong gear mesh")
    return result


def details(q, d, motions):
    refs = d["motion"]
    fail = results.assess_failures(q, d, motions)
    if len(fail) > 8:
        raise ValueError("More than eight failure reasons")
    errors = np.zeros(refs.shape, np.uint8)
    for i, reason in enumerate(fail.values()):
        errors |= reason.astype(np.uint8) << i
    signals = np.column_stack([motions[name].to_numpy() for name in SCALARS])
    actual = np.where(errors == 0, signals[refs, 0], 0.0)
    if not np.array_equal(d["delivery"], actual) or not np.array_equal(d["passed"], errors == 0):
        raise ValueError("Changed score or failure state")
    return dict(
        columns=SCALARS,
        motion=binary(refs, "<u2"),
        reasons=list(fail),
        flags=binary(errors, "u1"),
        delivery=binary(signals[:, 0], "<f8"),
        metrics=binary(signals[:, 1:], "<f4"),
    )


def panels(game, players, practice):
    idx = np.arange(len(game))
    subsets = (
        {"validation": idx}
        if practice
        else {"reserved": idx[[r["cohort"] == "reserved" for r in game.questions]], "all": idx}
    )
    groups = {}
    for key, ix in subsets.items():
        chunk = ta.Game(tuple(game.questions[i] for i in ix), game.delivery[ix], game.passed[ix])
        report = metrics.Panel.create(chunk, exam.INTERVAL)
        # Reuse each draw for all methods and round only when displaying a comparison.
        estimates = []
        for policy in players:
            y = report.outcome(policy[ix])[1].mean(1)
            estimates.append(
                np.concatenate([y[j].mean(1) for j in np.array_split(report.draws, 32)])
            )
        limits = [
            [np.percentile(new - old, [5, 95]).tolist() for new in estimates] for old in estimates
        ]
        groups[key] = dict(size=len(ix), pair=limits)
    return groups


def build(practice=False, folder=None):
    split = "validation" if practice else "test"
    q, data, motions, proof = source(split, folder)
    record, methods = policies(practice, [r["id"] for r in q])
    questions = describe(q, data["motion"], motions)
    arrays = details(q, data, motions)
    players = [np.array([ta.CODES.index(v) for v in codes]) for _, _, codes in methods]
    game = ta.Game(tuple(q), data["delivery"], data["passed"])
    content = dict(
        split=split,
        grade=proof,
        entries=record,
        questions=questions,
        methods=[
            dict(key=key, label=label, codes=binary(values, "u1"))
            for (key, label, _), values in zip(methods, players, strict=True)
        ],
        groups=panels(game, players, practice),
        **arrays,
    )
    value = json.dumps(content, ensure_ascii=False, separators=(",", ":"), allow_nan=False).replace(
        "<", "\\u003c"
    )
    page = TEMPLATE.read_text()
    if page.count(DATA) != 1:
        raise ValueError("Expected one data block")
    return page.replace(DATA, value).encode()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--practice", action="store_true")
    cli.add_argument("--dataset", type=Path)
    cli.add_argument("--out", type=Path)
    cli.add_argument("--verify", action="store_true")
    a = cli.parse_args()
    out = a.out or DEFAULT
    if a.practice and out.resolve() == DEFAULT.resolve():
        cli.error("Write validation examples to a separate --out path")
    content = build(a.practice, a.dataset)
    if not a.verify:
        out.parent.mkdir(exist_ok=True, parents=True)
        with out.open("xb") as f:
            f.write(content)
    if out.read_bytes() != content:
        raise ValueError("Changed Full Turns view")
    print(out, hashlib.sha256(content).hexdigest(), len(content))
