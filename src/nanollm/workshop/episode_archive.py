"""Public two-round repair games and the independent second set of deployments."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc

from atompile import integrity
from atompile.fetch import atomic_json, digest
from atompile.release import Package
from atompile.snapshot import Snapshot
from nanollm.gears import joint, turn_live
from nanollm.gears.mount_report import compare_lock
from nanollm.rival import archive, drawings, game, package, repair, session

from . import (
    assess,
    contrast,
    dataset,
    episodes,
    evaluations,
    evidence,
    experience,
    reset_publication,
    reset_test,
    study,
    traces,
)

NAME = "repair-episodes"
FOLDER = dataset.FOLDER.parent / NAME
RECEIPT = Path("reports/repair-episodes-dataset.json")
PROOF = Path("reports/repair-episodes-audit.json")
COUNTS = Path("reports/repair-reset-contrast.json")
CARD = Path("cards/repair-episodes.md")


def inventory(split):
    if split == "train":
        for item in ("origin.json", "branch.json", "league.json"):
            yield "fit", item, False
        for i in range(episodes.settings()["training"]["rounds"]):
            for f in ("opening.json.gz", "proposal.json.gz", "answers.json.gz", "commit.json"):
                yield "fit", f"round-{i:03}/{f}", False
    elif split == "test":
        for group in reset_test.batches():
            prefix = f"choices/batch-{group[0]:03}/"
            for f in ("session.json.gz", "initial.json.gz"):
                yield "evaluation", prefix + f, False
            for i in range(session.LIMIT):
                for f in ("answers", "edits"):
                    yield "evaluation", prefix + f"{f}-{i}.json.gz", False
        for i in reset_test.sessions():
            for label in repair.plan()["test"]["panels"]:
                for f in ("origin.json.gz", "trials.json.gz"):
                    yield "evaluation", f"{label}/session-{i:03}/{f}", False
    else:
        raise ValueError("Expected train or test")


def inputs():
    return {
        **{
            k: p
            for k, p in dataset.inputs().items()
            if k
            not in (
                "selection.json",
                "results.json",
                "controls-selection.json",
                "controls-results.json",
            )
        },
        "repair-reset.json": episodes.CONFIG,
        "selection.json": reset_test.SEAL,
        "results.json": reset_test.REPORT,
        "contrast.json": COUNTS,
    }


def annotate(table, step):
    """Separate namespaces across releases. Make the dependency on the first two rounds explicit."""
    t = episodes.settings()["training"]
    prefix = f"league.{step:03}."
    previous = table["id"].to_pylist()
    if not all(k.startswith(prefix) for k in previous):
        raise ValueError("Unexpected round in decision key")
    episode, offset = divmod(step, t["return_after"])
    index = table.schema.get_field_index("id")
    data = table.set_column(
        index, "id", pa.array([v.replace("league.", "reset.", 1) for v in previous])
    )
    for k, n in (("episode", episode), ("within_episode", offset)):
        data = data.append_column(k, pa.array([n] * len(data), type=pa.int8()))
    shared = previous if step < t["shared"] else [None] * len(data)
    return data.append_column("shared_id", pa.array(shared, type=pa.string()))


def training(folder):
    result = defaultdict(list)
    parents, children = [], []
    for step, frames in episodes.trajectory(folder, dataset.read(folder / "league.json")):
        parents.extend(frames["decisions"].select(contrast.PARENTS).to_pylist())
        children.extend(frames["replies"].select(contrast.CHILDREN).to_pylist())
        for k, v in frames.items():
            result[k].append(annotate(v, step))
    stats = contrast.analyze(parents, children)
    return {k: pa.concat_tables(v) for k, v in result.items()}, stats


def choices(root, origin):
    pieces = defaultdict(list)
    for indices in reset_test.batches():
        records = (
            dict(row, agent=reset_test.SLOTS[row["agent"]])
            for row in traces.gpt(root, indices, origin, eligible=reset_test.sessions())
        )
        for k, tab in evaluations.sheet(records, validator=reset_publication.audit_session).items():
            pieces[k].append(tab)
    return {k: pa.concat_tables(v) for k, v in pieces.items()}


def deployments(root, book, sha):
    rows, launches = [], []
    for i, row in zip(reset_test.sessions(), book["builds"], strict=True):
        _, a, b = repair.assignment(i)
        slots = reset_test.slots(row)
        for label, stress in (("same", a), ("transfer", b)):
            result = assess.panel(root, sha, i, label, slots)
            for slot, trials in result["results"].items():
                name = "opening" if slot == "opening" else reset_test.SLOTS[slot]
                key = f"{label}.{i:03}.{name}"
                build = game.Build(*row[name])
                stats = game.report(trials)
                rows.append(
                    dict(
                        id=key,
                        index=i,
                        policy=name,
                        panel=label,
                        build=asdict(build),
                        installation=asdict(stress),
                        passed=stats["passed"],
                        grade=stats["grade"],
                    )
                )
                launches.extend(archive.launches(key, 0, build, stress, trials, session.TEST))
    return dict(
        deployed=experience.table(evaluations.PANEL, rows),
        trials=experience.table(archive.LAUNCH, launches),
    )


def counts():
    cfg = study.settings()["league"]
    n = cfg["rounds"] * cfg["lanes"]
    trials = len(reset_test.sessions())
    k = trials * len(reset_test.SLOTS)
    z = (trials + k) * len(repair.plan()["test"]["panels"])
    return dict(
        rotors=dict(train=88),
        sites=dict(train=705616),
        bonds=dict(train=1066064),
        decisions=dict(train=n),
        replies=dict(train=cfg["children"] * n),
        offers=dict(train=cfg["offers"] * n),
        launches=dict(train=episodes.settings()["training"]["budget"]),
        sessions=dict(test=k),
        edits=dict(test=k * session.LIMIT),
        attempts=dict(test=4 * k * (1 + session.LIMIT)),
        deployed=dict(test=z),
        trials=dict(test=4 * z),
        receipts={split: len(list(inventory(split))) for split in ("train", "test")},
    )


def tables(src, run, other, prior):
    path = src / "selection.json"
    sha = digest(path)
    book = reset_test.locked(path, sha)
    origin = book["models"]
    folder = run / "league"
    if digest(folder / "league.json") != origin["updates"]:
        raise ValueError("Unexpected reset training")
    reset_publication.verify_training(dataset.read(folder / "league.json"), origin)
    for name, table in drawings.geometry().items():
        yield name, "train", table
    games, signal = training(folder)
    compare_lock(dataset.read(src / "contrast.json"), signal)
    for name, table in games.items():
        yield name, "train", table
    yield "receipts", "train", evidence.collect({"fit": folder}, inventory("train"))

    root = run / "evaluation"
    parent = prior.root / "provenance"
    if origin["reference"] != dataset.read(parent / "selection.json")["models"]:
        raise ValueError("Different uninterrupted league")
    control = parent / "controls-selection.json"
    result = reset_test.measure(root, origin, path, sha, other, control, digest(control))
    compare_lock(dataset.read(src / "results.json"), result)
    for group in (choices(root, origin), deployments(root, book, sha)):
        for name, table in group.items():
            yield name, "test", table
    yield "receipts", "test", evidence.collect({"evaluation": root}, inventory("test"))


def prior(folder, sha):
    if not sha or len(sha) != 64:
        raise ValueError("Supply the Repairs dataset digest")
    integrity.verify(folder, sha256=sha)
    db = Snapshot(folder, sha256=sha)
    dataset.check_counts(db.counts)
    return db


def layout(source, selection, models):
    info = dataset.labels()
    info.update(
        format="atompile-repair-episodes-v1",
        reset=episodes.PIN,
        repairs=source,
        selection=selection,
        models=models,
        fixed=list(reset_test.SLOTS.values()),
        controls=["opening"],
        first=reset_test.sessions().start,
        stop=reset_test.sessions().stop,
    )
    return info


def prepare(dest, parent, sha, selection):
    if dest.exists() or dest.is_symlink():
        raise FileExistsError("Use a fresh folder")
    previous = prior(parent, sha)
    origin, _ = reset_test.prepare(study.ROOT, episodes.ROOT / "league", load=False)
    if reset_test.locked(reset_test.SEAL, selection)["models"] != origin:
        raise ValueError("Changed models")
    pkg = Package(dest, link_large=False)
    for k, p in inputs().items():
        pkg.add(p, "provenance/" + k)
    record = layout(sha, selection, origin)
    sidecar = dest.parent / "layout.json"
    atomic_json(sidecar, record)
    pkg.add(sidecar, "provenance/layout.json")
    for k, split, table in tables(dest / "provenance", episodes.ROOT, repair.ROOT, previous):
        package.store(pkg, k, split, split, table)
        print(k, split, len(table), flush=True)
    if dict(pkg.totals) != counts():
        raise ValueError("Unexpected reset table counts")
    pkg.finish(
        CARD, "AtomPile Repair Episodes", "decisions", {k: turn_live.CAD[k] for k in joint.KEYS}
    )
    return dict(
        dataset=integrity.verify(dest, sha256=digest(dest / "manifest.json")),
        layout=record,
        counts=counts(),
        sources={k: digest(p) for k, p in inputs().items()},
        card=digest(CARD),
        package=digest(Path(__file__)),
        scripts=study.identity(
            [episodes, contrast, reset_test, assess, experience, traces, evaluations, evidence]
        ),
    )


def read(db, name, split):
    return pa.Table.from_batches(list(db.batches(name, split)))


def audit(folder, sha, parent, work):
    integrity.verify(folder, sha256=sha)
    db = Snapshot(folder, sha256=sha)
    src = folder / "provenance"
    metadata = dataset.read(src / "layout.json")
    selection = digest(src / "selection.json")
    models = reset_test.locked(src / "selection.json", selection)["models"]
    if (
        db.counts != counts()
        or any(digest(src / k) != digest(p) for k, p in inputs().items())
        or metadata != layout(metadata["repairs"], selection, models)
    ):
        raise ValueError("Unexpected deployable policies, layout or counts")
    run = work / "restored"
    for split, key, sub in (("train", "fit", "league"), ("test", "evaluation", "evaluation")):
        evidence.restore(read(db, "receipts", split), {key: run / sub}, inventory(split))
    previous = prior(parent, metadata["repairs"])
    other = work / "controls"
    rows = read(previous, "receipts", "test")
    evidence.restore(
        rows.filter(pc.equal(rows["study"], "controls")),
        {"controls": other},
        (v for v in evidence.addresses() if v[0] == "controls"),
    )
    verified = defaultdict(dict)
    for k, split, expected in tables(src, run, other, previous):
        if not package.equivalent(k, expected, read(db, k, split)):
            raise ValueError(f"Reconstructed table differs for {k} {split}")
        verified[k][split] = len(expected)
    if dict(verified) != db.counts:
        raise ValueError("Missing tables after audit")
    return dict(
        dataset=sha,
        repairs=metadata["repairs"],
        selection=selection,
        counts={k: sum(v.values()) for k, v in verified.items()},
        layout=digest(src / "layout.json"),
        package=digest(Path(__file__)),
    )
