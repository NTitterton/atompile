"""Build and replay the command supervision release against its two parent snapshots."""

from __future__ import annotations

from pathlib import Path

import pyarrow as pa

from atompile import integrity
from atompile.fetch import atomic_json, digest
from atompile.release import Package
from atompile.snapshot import Snapshot
from nanollm.gears.mount_report import compare_lock
from nanollm.gears.tournament import fingerprint
from nanollm.rival import league, package, repair

from . import (
    assess,
    credit,
    credit_examples,
    credit_sessions,
    credit_test,
    dataset,
    evaluations,
    evidence,
    filtered,
    preferences,
    study,
    withhold,
)

NAME = "edit-credit"
HOME = Path("artifacts/experiments")
CARD = Path("cards/edit-credit.md")
RECEIPT = Path("reports/edit-credit-dataset.json")
PROOF = Path("reports/edit-credit-audit.json")
PARENTS = ("rivals", "repairs")


def inventory():
    for name, key, optional in evidence.addresses():
        if name == "evaluation":
            yield "credit", key, optional
    for indices in withhold.groups():
        prefix = f"proposals/batch-{indices[0]:03}/"
        for key in ("session.json.gz", "codes-0.json.gz", "codes-1.json.gz"):
            yield "blind", prefix + key, False
    for stage in ("selection", *repair.plan()["test"]["panels"]):
        for i in range(assess.cfg()["sessions"]):
            for key in ("host.json.gz", "results.json.gz"):
                yield "blind", f"{stage}/session-{i:03}/{key}", False


def inputs():
    return {
        "repair-credit.json": credit.CONFIG,
        "repair-readings.json": withhold.CONFIG,
        "selection.json": credit_test.SEAL,
        "blind-selection.json": withhold.SEAL,
        "results.json": credit_test.REPORT,
        "blind-results.json": withhold.REPORT,
        **{
            k: v
            for k, v in dataset.inputs().items()
            if k
            in (
                "rivals.json",
                "joint-design.json",
                "robust.json",
                "repair-training.json",
                "repairs.json",
                "catalog.json",
                "objects.csv",
                "Diamond_Machine_Parts.LICENSE",
            )
        },
    }


def commitments(src):
    return tuple(digest(src / k) for k in ("selection.json", "blind-selection.json"))


def compare(src, root, blank, previous, training, controls):
    """Both test contrasts use the original underlying per-start measurements."""
    fresh, off = commitments(src)
    new = src / "selection.json"
    blind = src / "blind-selection.json"
    old = previous / "selection.json"
    rule = previous / "controls-selection.json"
    current = credit_test.locked(new, fresh)
    missing = withhold.locked(blind, off)
    models = current["models"]
    if missing["run"]["models"] != models["reference"]:
        raise ValueError("Blind policies are not from the original run")
    main = credit_test.measure(
        (root, training / "evaluation", controls),
        (fresh, digest(old), digest(rule)),
        (new, old, rule),
        models,
    )
    no_readings = withhold.measure(
        blank, models["reference"], blind, off, training / "evaluation", old, digest(old)
    )
    compare_lock(dataset.read(src / "results.json"), main)
    compare_lock(dataset.read(src / "blind-results.json"), no_readings)
    return current, missing


def read_table(db, k, split="test"):
    return pa.Table.from_batches(list(db.batches(k, split)))


def tables(roots, books, pins, lessons, comparisons):
    yield "supervision", "train", lessons
    yield "preferences", "train", comparisons
    root, empty = roots["credit"], roots["blind"]
    series = {k: [] for k in ("sessions", "edits", "attempts")}
    for _, batch in credit_sessions.sessions(root, empty, books[0]["models"]):
        for k, v in batch.items():
            series[k].append(v)
    for k, pieces in series.items():
        yield k, "test", pa.concat_tables(pieces)
    for k, v in credit_sessions.deployments(root, empty, pins, books).items():
        yield k, "test", v
    yield "receipts", "test", evidence.collect(roots, inventory())


def counts():
    total = (len(credit.NAMES) + len(withhold.NAMES)) * assess.cfg()["sessions"]
    deployed = total * len(repair.plan()["test"]["panels"])
    play = study.settings()["league"]
    return dict(
        supervision=dict(train=credit.settings()["train"]["rows"]),
        preferences=dict(train=play["lanes"] * play["rounds"]),
        sessions=dict(test=total),
        edits=dict(test=repair.N_STEPS * total),
        attempts=dict(test=4 * (repair.N_STEPS + 1) * total),
        deployed=dict(test=deployed),
        trials=dict(test=4 * deployed),
        receipts=dict(test=len(list(inventory()))),
    )


def parents(path, pins):
    if set(pins) != set(PARENTS) or any(
        not isinstance(v, str) or len(v) != 64 for v in pins.values()
    ):
        raise ValueError("Supply both parent digests")
    for name in PARENTS:
        db = Snapshot(path / name, sha256=pins[name])
        integrity.verify(db.root, sha256=db.sha256)
        yield db


def prepare(dest, experiments, pins, selection, blind):
    if dest.exists() or dest.is_symlink():
        raise FileExistsError("Choose a new release location")
    v, x = parents(experiments, pins)
    lessons, masks = credit_examples.supervise(v)
    comparisons, pairs = credit_examples.replay(x)
    if masks != filtered.masks() or pairs != league.restore(preferences.PAIRS):
        raise ValueError("Public tables did not reproduce the masks and pairs")
    pkg = Package(dest, link_large=False)
    sources = inputs()
    for name, path in sources.items():
        pkg.add(path, "provenance/" + name)
    src = dest / "provenance"
    if commitments(src) != (selection, blind):
        raise ValueError("Changed deployment commitments")
    roots = dict(credit=credit_test.ROOT, blind=withhold.ROOT)
    books = compare(src, *roots.values(), x.root / "provenance", study.ROOT, repair.ROOT)
    models, _ = credit_test.prepare(study.ROOT, credit.ROOT, load=False)
    if models != books[0]["models"]:
        raise ValueError("Unexpected model identities")
    layout = dict(
        format="atompile-edit-credit-v1",
        parents=pins,
        models=models,
        selection=selection,
        blind=blind,
        training=credit.PIN,
        control=withhold.PIN,
        masks=fingerprint(masks),
        pairs=fingerprint(pairs),
        eligible=pairs["count"],
    )
    path = dest.parent / "layout.json"
    atomic_json(path, layout)
    pkg.add(path, "provenance/layout.json")
    for k, split, tab in tables(roots, books, (selection, blind), lessons, comparisons):
        package.store(pkg, k, split, "0", tab)
        print(k, len(tab), flush=True)
    if dict(pkg.totals) != counts():
        raise ValueError("Unexpected example counts")
    pkg.finish(CARD, "AtomPile Edit Credit", "preferences", dict(PAIRS=str(pairs["count"])))
    return dict(
        dataset=integrity.verify(dest, sha256=digest(dest / "manifest.json")),
        layout=layout,
        counts=counts(),
        sources={k: digest(p) for k, p in sources.items()},
        card=digest(CARD),
        package=digest(Path(__file__)),
        scripts=study.identity(
            [credit_examples, credit_sessions, credit_test, evaluations, evidence, withhold]
        ),
    )


def audit(folder, sha256, experiments, work):
    receipt = integrity.verify(folder, sha256=sha256)
    db = Snapshot(folder, sha256=sha256)
    src = db.root / "provenance"
    meta = dataset.read(src / "layout.json")
    if (
        db.counts != counts()
        or meta["format"] != "atompile-edit-credit-v1"
        or meta["training"] != credit.PIN
        or meta["control"] != withhold.PIN
        or (meta["selection"], meta["blind"]) != commitments(src)
        or any(digest(src / k) != digest(p) for k, p in inputs().items())
    ):
        raise ValueError("Different conditions or counts for the supervision comparison")
    v, x = parents(experiments, meta["parents"])
    a, masks = credit_examples.supervise(v)
    b, pairs = credit_examples.replay(x)
    if (
        fingerprint(masks) != meta["masks"]
        or fingerprint(pairs) != meta["pairs"]
        or pairs["count"] != meta["eligible"]
    ):
        raise ValueError("Training credit cannot be reconstructed")
    root = work / "new"
    roots = dict(credit=root / "credit", blind=root / "blind")
    evidence.restore(read_table(db, "receipts"), roots, inventory())
    training = work / "original"
    controls = work / "controls"
    # Replay only the relevant measurements. The earlier release checks the complete training fits.
    evidence.recover(
        pa.concat_tables([read_table(x, "receipts", split) for split in ("train", "test")]),
        training,
        controls,
    )
    books = compare(src, *roots.values(), x.root / "provenance", training, controls)
    if books[0]["models"] != meta["models"]:
        raise ValueError("Different models in the test and training receipts")
    verified = {}
    for k, split, tab in tables(roots, books, commitments(src), a, b):
        if not tab.equals(read_table(db, k, split)):
            raise ValueError(f"Different {k} after replay")
        verified[k] = len(tab)
    return dict(
        dataset=receipt["sha256"],
        selection=meta["selection"],
        blind=meta["blind"],
        counts=verified,
        layout=digest(src / "layout.json"),
        parents=meta["parents"],
        eligible=pairs["count"],
        shared=masks["shared"],
        package=digest(Path(__file__)),
    )
