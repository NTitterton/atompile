"""Package the carbon shapes, spring responses, train games and blinded choices."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow as pa

from atompile import integrity
from atompile import sector_results as results
from atompile import sector_tables as table
from atompile import sectors as game
from atompile.fetch import digest
from atompile.release import Package
from nanollm.gears import turn_live
from nanollm.rival import package

from . import body_archive as archive
from . import sector_answers as a

NAME = "sectors"
CARD = Path("cards/sectors.md")
FOLDER = Path("artifacts/experiments") / NAME
RECEIPT = Path("reports/sectors-dataset.json")
PROOF = Path("reports/sectors-audit.json")
TEXT, INT, LONG, FLOAT = pa.string(), pa.int16(), pa.int32(), pa.float64()
EDIT = pa.struct(
    dict(
        remove=pa.list_(LONG),
        fill=pa.list_(LONG),
        ranked=pa.bool_(),
        carbon_sha256=TEXT,
        features=pa.list_(LONG, 10),
    )
)
VECTOR = pa.list_(FLOAT, 16)
BITS = pa.list_(pa.int8(), 8)
GAMES = pa.schema(
    dict(
        id=TEXT,
        split=TEXT,
        branch=TEXT,
        seed=LONG,
        body_carbons=pa.list_(LONG),
        carbon_sha256=TEXT,
        pair_mDa=LONG,
        counts=pa.list_(LONG, 3),
        spring_A2=FLOAT,
        available=LONG,
        rejections_json=TEXT,
        options=pa.list_(EDIT, 6),
        prompt=TEXT,
        relabelled=TEXT,
        stiffness_A2=pa.list_(VECTOR, 7),
        passed=pa.list_(BITS, 6),
        score=pa.list_(FLOAT, 6),
    )
)
CHECKS = pa.struct(
    {
        k: FLOAT
        for k in (
            "min_pivot",
            "initial_work",
            "equilibrium",
            "force",
            "moment",
            "reciprocity",
            "work",
        )
    }
)
MEASUREMENTS = pa.schema(
    dict(
        id=TEXT,
        choice=TEXT,
        carbon_sha256=TEXT,
        hub=LONG,
        rim=pa.list_(LONG, 16),
        direct=LONG,
        second=LONG,
        stiffness_A2=VECTOR,
        checks=CHECKS,
    )
)
DECISIONS = pa.schema(
    dict(
        id=TEXT,
        mode=TEXT,
        player=TEXT,
        action=INT,
        symbol=TEXT,
        physical=INT,
        carbon_sha256=TEXT,
        logits=pa.list_(pa.float32()),
    )
)


def sources():
    return {
        p.name: p
        for p in (
            a.inputs.RULES,
            Path("configs/material-swaps.json"),
            Path("configs/shims.json"),
            a.inputs.PLAN,
            a.TRAIN,
            a.FIT,
            a.CHOICES,
            a.TEST,
            Path("sources/catalog.json"),
            Path("sources/objects.csv"),
            Path("third_party/Diamond_Machine_Parts.LICENSE"),
        )
    } | {"results.json": a.REPORT}


def details():
    scripts = (
        game,
        table,
        results,
        archive,
        table.gb,
        table.gb.geo,
        a,
        a.inputs,
        a.p,
        a.c,
        a.sectors,
        a.sectors.spring,
        package,
        turn_live,
    )
    return dict(
        protocol=a.CONFIG,
        menus=a.MENUS,
        counts=table.COUNTS,
        package=digest(Path(__file__)),
        scripts={m.__name__: digest(Path(m.__file__)) for m in scripts},
        sources={k: digest(p) for k, p in sources().items()},
        raw={
            p.name: digest(p)
            for p in (a.inputs.MOVES, a.measurements("train"), a.measurements("test"))
        },
    )


def game_row(split, row, sample):
    values = a.validate(row, sample)
    bits = game.outcomes(values)
    obs = game.observe(row)
    item = dict(
        **{k: v for k, v in row.items() if k != "rejections"},
        split=split,
        rejections_json=a.c.encode(row["rejections"]).decode(),
        prompt=game.prompt(obs),
        relabelled=game.prompt(obs, "relabelled") if split == "test" else None,
        stiffness_A2=values.tolist(),
        passed=bits.tolist(),
        score=game.score(bits).tolist(),
    )
    table.validate(item, split)
    return item


def decisions(menus, predictions):
    out = []
    for i, row in enumerate(menus):
        for mode in game.MODES:
            for player in (
                (*results.PLAYERS, *results.RULES) if mode == "ordered" else results.PLAYERS
            ):
                attack = player.endswith("-tester")
                control = player in results.RULES
                alphabet = game.SECTORS if attack else game.LETTERS
                source = predictions["controls"] if control else predictions[mode]["choices"]
                action = source[player][i]
                physical = action if attack else game.permutation(mode)[action]
                out.append(
                    dict(
                        id=row["id"],
                        mode=mode,
                        player=player,
                        action=action,
                        symbol=alphabet[action],
                        physical=physical,
                        carbon_sha256=None if attack else row["options"][physical]["carbon_sha256"],
                        logits=None if control else predictions[mode]["logits"][player][i],
                    )
                )
    return pa.Table.from_pylist(out, schema=DECISIONS)


def datasets():
    yield "rotors", "geometry", archive.rotors().slice(0, 3)
    for split in a.inputs.PARTS:
        menus = a.menus(split)
        samples = a.load(split, menus)
        summary = [game_row(split, row, s) for row, s in zip(menus, samples, strict=True)]
        measured = [
            dict(id=r["id"], choice=letter, **pt)
            for r in samples
            for letter, pt in zip(("parent", *game.LETTERS), r["points"], strict=True)
        ]
        yield "games", split, pa.Table.from_pylist(summary, schema=GAMES)
        yield "measurements", split, pa.Table.from_pylist(measured, schema=MEASUREMENTS)
        if split == "test":
            yield "decisions", split, decisions(menus, json.loads(a.CHOICES.read_bytes()))


def prepare(dest):
    pkg = Package(dest, link_large=True)
    for name, path in sources().items():
        pkg.add(path, "provenance/" + name)
    for name, split, t in datasets():
        package.store(pkg, name, split, split, t)
        print(name, split, len(t), flush=True)
    if pkg.totals != table.COUNTS:
        raise ValueError("Wrong sector counts")
    pkg.finish(CARD, "AtomPile Sectors", "games", {k: turn_live.CAD[k] for k in ("S8", "H16")})
    return dict(
        **integrity.verify(dest, sha256=digest(dest / "manifest.json")),
        **details(),
        card=digest(CARD),
    )


def restore(db, split, stock):
    """Resolve every drawing and reproduce measurements, input ranks and choices in order."""
    records = []
    parents = []
    measures = iter(table.rows(db, "measurements", split))
    seen = set()
    count = 0
    for i, row in enumerate(table.games(db, split)):
        clean = {
            k: v
            for k, v in row.items()
            if k
            not in (
                "prompt",
                "relabelled",
                "passed",
                "score",
                "stiffness_A2",
                "rejections_json",
                "split",
            )
        }
        clean["rejections"] = json.loads(row["rejections_json"])
        parents.append(clean)
        points = []
        for j, letter in enumerate(("parent", *game.LETTERS)):
            src = row if j == 0 else row["options"][j - 1]
            pin = src["carbon_sha256"]
            q = next(measures, None)
            if (
                q is None
                or (q.pop("id"), q.pop("choice"), q["carbon_sha256"]) != (row["id"], letter, pin)
                or row["stiffness_A2"][j] != q["stiffness_A2"]
            ):
                raise ValueError("Mismatched decision and load")
            if pin not in seen:
                stock.rebuild(row, None if j == 0 else letter)
                seen.add(pin)
            points.append(q)
            count += 1
        records.append(dict(id=row["id"], points=points))
        if (i + 1) % 128 == 0:
            print("reconstructed", split, i + 1, flush=True)
    if next(measures, None) is not None:
        raise ValueError("Extra load")
    rec = json.loads(a.BRIEFS[split].read_bytes())
    if a.receipt(split, rec["seal"], parents, records) != rec:
        raise ValueError("Could not restore the measurements")
    return parents, seen, count


def check(folder, sha, public=False):
    if not public:
        integrity.verify(folder, sha256=sha)
        if any(digest(folder / "provenance" / k) != digest(path) for k, path in sources().items()):
            raise ValueError("Different study reports")
    db = table.evidence(folder, sha256=sha)
    for name, split, t in datasets():
        actual = pa.Table.from_batches(list(db.batches(name, split)))
        if not actual.equals(t):
            raise ValueError("Different " + name)
        print("matched", name, split, len(actual), flush=True)
    stock = table.Stock.read(db)
    unique = set()
    total = 0
    group = {}
    for split in a.inputs.PARTS:
        group[split], drawings, count = restore(db, split, stock)
        if unique & drawings:
            raise ValueError("Training geometry reused")
        unique |= drawings
        total += count
    if a.inputs.fingerprint(group) != json.loads(a.inputs.PLAN.read_bytes())["payload"]:
        raise ValueError("Different menus")
    info = a.inputs.check(group)
    training = list(table.games(db, "train"))
    answers = table.decision_rows(db)
    control = game.Rules(
        [game.observe(r) for r in training], np.asarray([r["passed"] for r in training])
    )
    if control.controls([game.observe(r) for r in group["test"]]) != answers["controls"]:
        raise ValueError("Cannot reproduce the controls")
    observed = table.grade(db)
    recorded = json.loads(a.REPORT.read_bytes())
    if any(recorded[k] != v for k, v in observed.items()):
        raise ValueError("Different deployment score")
    return dict(
        **details(),
        dataset=sha,
        unique=len(unique),
        drawings=total,
        groups=info,
        result=a.inputs.fingerprint(observed),
    )
