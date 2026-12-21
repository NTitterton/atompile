"""Export independent Bevel Control tables from the five verified motor schedules."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import bevel_control as study
import bevel_control_results as results
import bevel_package as common

from atompile.fetch import atomic_json, digest
from atompile.integrity import verify
from atompile.release import Package
from nanollm.bevel import control_data as game
from nanollm.bevel import data, geometry, shafts

CARD = Path("cards/bevel-control.md")
PAGES = {k: v for k, v in common.FILES.items() if k != "bevel-transfer.json"}
PAGES.update({p.name: p for p in (study.PLAN, study.PICK)})
REPORT = Path("reports/bevel-control-dataset.json")


def templates(ctx):
    _, _, base = ctx
    sites, bonds = data.pieces()
    menu = study.catalog(*ctx)
    return {
        ("sites", "train"): sites,
        ("bonds", "train"): bonds,
        ("programs", "train"): game.actions(base, menu[:-1]),
        ("programs", "control"): game.actions(base, menu[-1:], start=81),
        **{
            ("installations", k): game.conditions(v)
            for k, v in study.cases(*ctx).items()
            if k in study.STAGES[:3]
        },
    }


def reference(pkg, ctx):
    for (name, stage), sheet in templates(ctx).items():
        common.add(pkg, name, stage, sheet)
    shafts.load()
    pkg.table("supports", "train", shafts.TABLE, sha256=shafts.PIN, rows=8192)
    for name, path in PAGES.items():
        pkg.add(path, "provenance/" + name)


def export(pkg, ctx):
    reference(pkg, ctx)
    receipt = {}
    measured = {}
    for k in study.STAGES:
        book = study.read(ctx, k)
        receipt[k] = dict(
            archive=digest(study.archive(k)), **{s: v for s, v in book.items() if s != "rows"}
        )
        if k in study.STAGES[:2]:
            study.analyze(ctx, k, book, False)
            p = study.choice_path(k)
            pkg.add(p, "provenance/" + p.name)
        else:
            measured[k] = book["rows"]
        common.add(pkg, "launches", k, game.encode(book["rows"], k))
    labels = study.previous("test")["roles"]
    metrics, tab = results.evaluate(ctx, labels, measured)
    saved = study.records.read(results.OUT)
    if (
        not study.play.same(metrics, {k: saved[k] for k in metrics})
        or tab != results.OUT.with_suffix(".csv").read_bytes()
    ):
        raise ValueError("Original scoring does not match the export")
    pkg.add(results.OUT, "provenance/outcomes.json")
    path = pkg.path.parent / "sources.json"
    atomic_json(path, receipt)
    pkg.add(path, "provenance/sources.json")
    pkg.finish(CARD, "AtomPile Bevel Control", "launches", dict(SOURCE=geometry.RAW))
    sha = digest(pkg.path / "manifest.json")
    return dict(
        **verify(pkg.path, sha256=sha),
        counts=dict(pkg.totals),
        sources=digest(path),
        reader=digest(Path(game.__file__)),
        command=digest(Path(__file__)),
        protocol=study.PIN,
    )


def build(dest):
    if dest.exists() or dest.is_symlink():
        raise FileExistsError("Choose a new dataset path")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        pkg = Package(Path(tmp) / "dataset", link_large=False)
        report = export(pkg, study.settings())
        if dest.exists() or dest.is_symlink():
            raise FileExistsError("Destination changed")
        pkg.path.rename(dest)
        return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dest", type=Path, default=Path("artifacts/experiments/bevel-control"))
    p.add_argument("--out", type=Path, default=REPORT)
    a = p.parse_args()
    if a.out.exists() or a.out.is_symlink():
        raise FileExistsError("Choose a new receipt path")
    record = build(a.dest)
    atomic_json(a.out, record)
    print(record)
