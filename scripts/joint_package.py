"""Build an independent training set and a direct launch table for the edited gear game."""

from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import edited_fields_package as ef
import joint_fit as fit
import joint_launch as lab
import joint_records as rec
import joint_results as results
import pyarrow as pa

from atompile.fetch import atomic_json, digest
from atompile.integrity import verify
from atompile.release import Package
from nanollm.gears import joint
from nanollm.gears import joint_archive as arc
from nanollm.gears import joint_game as board
from nanollm.gears import joint_motion as jm
from nanollm.gears import joint_picker as jp
from nanollm.gears import joint_trials as trial

CARD = Path("cards/joint-design.md")
OUT = Path("artifacts/experiments/joint-design")
REPORT = Path("reports/joint-dataset.json")
FILES = {
    **{
        f.name: f
        for f in (
            *ef.FILES,
            ef.REPORT,
            lab.forecast.MOUNTS,
            lab.FIT,
            lab.LOCK,
            *map(lab.report, trial.STAGES),
        )
    },
    "analysis.json": results.RESULT,
    "decisions.csv": results.CSV,
}
CODE = [Path(f.__file__) for f in (arc, board, ef, ef.fields)] + [Path(__file__)]
ERRORS = pa.schema(
    dict(id=pa.string(), index=pa.int16(), **dict.fromkeys(trial.ERRORS, pa.int32()))
)
CHOICES = pa.schema(
    dict(
        id=pa.string(),
        index=pa.int16(),
        policy=pa.string(),
        program=pa.int8(),
        code=pa.string(),
        hindsight=pa.bool_(),
    )
)


def descriptions():
    return dict(
        pair=joint.PAIR,
        programs=[list(t) for t in jm.catalog()],
        libraries={k: list(v) for k, v in joint.LIBRARIES.items()},
        actions=list(jm.ta.CODES),
        cases=list(jm.ta.CASES),
        request=list(jp.CONTEXT),
        candidates=list(jp.FEATURES),
        hidden=jp.HIDDEN,
        revision=jm.turn_head.REVISION,
        prompts=jm.turn_exam.QUESTIONS,
        states=jm.turn_head.PIN,
        measurements=digest(ef.REPORT),
    )


def installations(panel):
    study, _ = trial.protocol()
    return pa.Table.from_pylist(
        [
            dict(id=r["id"], index=i + 1, **trial.errors(r["id"], study))
            for i in panel.indices
            for r in [panel.records[i]]
        ],
        schema=ERRORS,
    )


def policies(panel, records):
    decisions = {r["id"]: r for r in rec.load(lab.LOCK)["rows"]}
    out, _ = results.order(panel, records, joint.settings(), decisions)
    rows = []
    for role, measure in out.items():
        for i, (m, c) in zip(panel.indices, measure.choices, strict=True):
            rows.append(
                dict(
                    id=panel.records[i]["id"],
                    index=i + 1,
                    policy=role,
                    program=m,
                    code=c,
                    hindsight=role.endswith(".hindsight"),
                )
            )
    return pa.Table.from_pylist(rows, schema=CHOICES)


def stage_tables(data, panel, records):
    tables = {"launches": arc.table(panel, records)}
    if panel.stage != "refine":
        g = arc.game(panel, records, data.features)
        tables.update(
            requests=g.requests.table(), payoffs=g.table(), installations=installations(panel)
        )
    if panel.stage == "test":
        tables["choices"] = policies(panel, records)
    return tables


def build(dest):
    if dest.exists() or dest.is_symlink():
        raise FileExistsError("Choose a new joint design folder")
    dest.parent.mkdir(parents=True, exist_ok=True)
    data = fit.Designs.read()
    fit.seal(data, True)
    results.run(True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        pkg = Package(Path(tmp) / "record", link_large=False)
        for k, src in FILES.items():
            pkg.add(src, "provenance/" + k)
        layout = Path(tmp) / "layout.json"
        atomic_json(layout, descriptions())
        pkg.add(layout, "provenance/layout.json")
        for name, table in ef.fields.geometry().items():
            ef.add(pkg, name, "train", table)
        for split in trial.STAGES:
            tables = stage_tables(data, *lab.read(split))
            for name, table in tables.items():
                ef.add(pkg, name, split, table)
            print(split, len(tables["launches"]), flush=True)
        pkg.finish(
            CARD, "AtomPile Joint Design", "requests", {k: ef.turn_live.CAD[k] for k in joint.KEYS}
        )
        sha = digest(pkg.path / "manifest.json")
        report = dict(
            **verify(pkg.path, sha256=sha),
            counts=dict(pkg.totals),
            layout=digest(layout),
            code={p.name: digest(p) for p in CODE},
            card=digest(CARD),
            sources={k: digest(p) for k, p in FILES.items()},
        )
        if dest.exists() or dest.is_symlink():
            raise FileExistsError("Joint design folder already occupied")
        pkg.path.rename(dest)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dest", type=Path, default=OUT)
    p.add_argument("--out", type=Path, default=REPORT)
    a = p.parse_args()
    if a.out.exists() or a.out.is_symlink():
        raise FileExistsError("Choose a new dataset receipt")
    result = build(a.dest)
    rec.ensure(a.out, result, True)
    print(result["files"], result["bytes"], result["sha256"])
