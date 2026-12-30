"""Package the five-edit training subset and full direct test rotations."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pyarrow as pa

from atompile import fixed_tables as api
from atompile import gear_rims, integrity
from atompile.fetch import digest
from atompile.release import Package
from nanollm.gears import turn_live
from nanollm.rival import package

from . import fixed_rim_scores as score
from . import pattern_archive as prior

m, study, c = score.measure, score.study, score.c
NAME = "fixed-rim"
FOLDER = Path("artifacts/experiments") / NAME
CARD = Path("cards/fixed-rim.md")
RECEIPT = Path("reports/fixed-rim-dataset.json")
PROOF = Path("reports/fixed-rim-audit.json")
PLAN = "442c3c99f540640d6d5f4c052923bafd53b7a5f24808ad100078d400ff89e28b"
TRAINING = "5cc78467b810c78b6cb96398369094903d83d5218c40878ad9991e6704eba3ca"
FIRST = "bfc857bb7183fa140e63ff129e854a7479977f526e3dbcd5112849527d367dd0"
SUBSETS = Path("reports/fixed-rim-training.json")
INTERACTIONS = Path("reports/fixed-rim-interactions.json")
TRANSFER = Path("reports/fixed-rim-transfer.json")
INT, LONG, TEXT = pa.int32(), pa.int64(), pa.string()
SITES = pa.schema(
    dict(
        site=INT,
        span_mA=INT,
        axial_mA=INT,
        register=INT,
        loads=pa.list_(INT),
        angles=INT,
        words=pa.list_(TEXT),
        first_cost=INT,
        first_angle=INT,
        grid_sha256=TEXT,
    )
)
COSTS = pa.schema(
    dict(site=INT, word=TEXT, cost=pa.list_(LONG), missed=pa.list_(INT), clipped=pa.list_(INT))
)
CHOICES = pa.schema(
    dict(team=TEXT, limit=INT, word=TEXT, period=INT, site=INT, torque=INT, cost=LONG)
)
DESIGNS = pa.schema(
    dict(
        word=TEXT,
        subset=INT,
        mass_mDa=INT,
        shift_A=pa.float64(),
        diameter_A=pa.float64(),
        driver=TEXT,
        follower=TEXT,
        program=pa.list_(INT, 16),
        period=INT,
    )
)


def sources():
    return {
        q.name: q
        for q in (
            study.PICKS,
            m.PLAN,
            score.REPORT,
            score.GRID,
            SUBSETS,
            INTERACTIONS,
            TRANSFER,
            study.LEDGER,
            study.sweep.f.REPORTS["train"],
            prior.RECEIPT,
            Path("sources/catalog.json"),
            Path("sources/objects.csv"),
            Path("third_party/Diamond_Machine_Parts.LICENSE"),
        )
    } | {"fixed-rim-rules.json": study.RULES}


def details():
    return dict(
        parent=study.ARCHIVE,
        package=digest(Path(__file__)),
        sources={k: digest(path) for k, path in sources().items()},
        scripts=study.a.modules(
            api,
            api.rule,
            api.tooth_interactions,
            gear_rims,
            c,
            api.g,
            api.archive,
            prior,
            prior.rims,
            score,
            m,
            study,
            package,
        ),
        raw={p.name: digest(p) for p in (study.PROOF, score.ROWS)},
    )


def context():
    note = study.locked(m.WINNER)
    plan = study.sweep.verify_file(m.PLAN, PLAN)
    training = study.sweep.verify_file(SUBSETS, TRAINING)
    if (
        note["archive"] != study.ARCHIVE
        or tuple(plan["positions"]) != api.POSITIONS
        or tuple(plan["subsets"]) != api.WORDS
        or plan["assignments"] != {k: m.program(v) for k, v in note["designs"].items()}
        or plan["source"] != m.identity()
        or plan["designs"] != m.WINNER
        or plan["loads"] != list(api.LOADS["test"])
        or training["plan"] != PLAN
        or {w for loc in plan["jobs"] for w in loc["words"]} != set(plan["geometries"])
        or any(
            (x["span_mA"], x["axial_mA"], x["register"]) != api.installation("test", i)
            for i, x in enumerate(plan["jobs"])
        )
        or any(m.turn(0, j) * 64 != api.turn64("test", j) for j in range(512))
    ):
        raise ValueError("Different angular or design plan")
    return note, plan, training


def metadata(note, plan):
    yield from prior.geometry()
    drawings = []
    for word, v in sorted(plan["geometries"].items()):
        drawings.append(
            dict(
                word=word,
                subset=api.WORDS.index(word) if word in api.WORDS else None,
                mass_mDa=v["mass_mDa"],
                shift_A=v["total_change_A"],
                diameter_A=v["diameters_A"][1],
                driver=v["driver"],
                follower=v["follower"],
                program=v["program"],
                period=v["period"],
            )
        )
    yield "designs", "geometry", pa.Table.from_pylist(drawings, schema=DESIGNS)
    choices = []
    for team in study.TEAMS:
        for limit in api.rule.PERIODS:
            item = note["designs"][team][str(limit)]
            choices.append(
                dict(
                    team=team,
                    limit=limit,
                    **{k: item[k] for k in ("word", "period", "site", "torque", "cost")},
                )
            )
    yield "selections", "train", pa.Table.from_pylist(choices, schema=CHOICES)


def angle_table(part, job, values):
    n, width = api.part_size(part), len(api.LOADS[part])
    count = n * len(job["words"])
    if values.shape != (len(job["words"]), n, width) or values.dtype != np.dtype("<i4"):
        raise ValueError("Unexpected orientation grid")
    offsets = np.arange(count + 1, dtype=np.int32) * width
    table = pa.table(
        dict(
            site=pa.array(np.full(count, job["site"], dtype=np.int32)),
            word=pa.array([name for name in job["words"] for _ in range(n)], type=TEXT),
            turn64=pa.array(
                np.tile([api.turn64(part, i) for i in range(n)], len(job["words"])), type=INT
            ),
            ticks=pa.ListArray.from_arrays(offsets, pa.array(values.ravel(), type=INT)),
        )
    )
    if not np.array_equal(api.unpack(table, part, job), values):
        raise ValueError("Array round trip failed")
    return table


def record(part, site, words, start, grid):
    if grid.dtype != np.dtype("<i4"):
        raise ValueError("Expected signed readings")
    entry = api.site_info(part, site, words, start, hashlib.sha256(grid.tobytes()).hexdigest())
    data = angle_table(part, entry, grid)
    rows = []
    for w, x in zip(words, grid, strict=True):
        measured = api.losses(x, part)
        if measured["cost"] != c.square(x).sum(0).tolist():
            raise ValueError("Different squared error")
        rows.append(dict(site=site, word=w, **api.validated(measured, part)))
    return entry, data, rows


def from_parent(db, site, ledger):
    sample = api.archive.panel(db, "train", site)
    api.archive.verify(site, sample, ledger["rows"][site])
    words = sorted(api.WORDS)
    return words, np.stack([sample.at(w) for w in words])


def store(pkg, part, batch):
    sites = []
    rows = []
    for j, (words, grid) in enumerate(batch):
        entry, data, values = record(part, j, words, len(rows), grid)
        package.store(pkg, "panels", part, f"{part}-{j:02d}", data)
        sites.append(entry)
        rows.extend(values)
    if len(sites) != 64 or len(rows) != api.SIZES[part]:
        raise ValueError("Missing installation records")
    package.store(pkg, "costs", part, part, pa.Table.from_pylist(rows, schema=COSTS))
    package.store(pkg, "sites", part, part, pa.Table.from_pylist(sites, schema=SITES))


def prepare(dest, root, parent):
    note, plan, _ = context()
    report = score.check(m.WINNER, PLAN)
    meta = score.recover(root, plan)
    expected = study.sweep.verify_file(score.GRID, report["grid"])
    if meta != [{k: v for k, v in r.items() if k != "check"} for r in expected]:
        raise ValueError("Different measured grid or repeat")
    pkg = Package(dest, link_large=True)
    for name, path in sources().items():
        pkg.add(path, "provenance/" + name)
    for name, key, table in metadata(note, plan):
        package.store(pkg, name, key, key, table)
    db = api.archive.evidence(parent, sha256=study.ARCHIVE)
    ledger = study.sweep.verify_file(study.sweep.f.REPORTS["train"], study.TRAINING)
    store(pkg, "train", (from_parent(db, i, ledger) for i in range(64)))
    store(
        pkg,
        "test",
        (
            (entry["words"], np.fromfile(m.paths(root, i)[0], dtype="<i4").reshape(-1, 512, 36))
            for i, entry in enumerate(plan["jobs"])
        ),
    )
    if pkg.totals != api.COUNTS:
        raise ValueError("Different table counts")
    pkg.finish(CARD, "AtomPile Fixed Rim", "designs", {k: turn_live.CAD[k] for k in ("S8", "H16")})
    return dict(
        **integrity.verify(dest, sha256=digest(dest / "manifest.json")),
        counts=api.COUNTS,
        card=digest(CARD),
        **details(),
    )


def geometries(db, plan):
    stock = gear_rims.Rims.read(db)
    blocked = api.archive.exclusions(db)
    if blocked != prior.t.excluded():
        raise ValueError("Different balance filter")
    for w, row in plan["geometries"].items():
        built = stock.pattern(w)
        reference, description = m.f.p.assembly(w)
        if (
            api.g.read(w) in blocked
            or row != description
            or built.pair_mDa != row["mass_mDa"]
            or abs(built.total_shift_A - row["total_change_A"]) > 2e-11
        ):
            raise ValueError("Different geometry or mass")
        prior.rims.verify_sources(stock.original, built)
        for part in ("driver", "follower"):
            a, b = getattr(built.mesh, part), getattr(reference, part)
            if (
                not np.array_equal(a.atoms.numbers, b.atoms.numbers)
                or not np.allclose(a.atoms.xyz, b.atoms.xyz, rtol=0, atol=2e-11)
                or not np.array_equal(a.bonds, b.bonds)
            ):
                raise ValueError("Changed atomic sites or bonds")
    return len(plan["geometries"])


def audit_part(db, part, plan, grid):
    data = api.outcomes(db, part)
    index = api.sites(db, part)
    count = missed = clipped = 0
    for i, job in enumerate(index):
        if part == "test" and (
            job["words"] != plan["jobs"][i]["words"] or job["grid_sha256"] != grid[i]["grid"]
        ):
            raise ValueError("Wrong test site or signed hash")
        for w, values in api.panel(db, part, i, index=index).items():
            r = api.losses(values, part)
            if r != data[i][w] or r["cost"] != c.square(values).sum(0).tolist():
                raise ValueError("Different outcome from signed grid")
            count += values.size
            missed += sum(r["missed"])
            clipped += sum(r["clipped"])
    return dict(readings=count, missed=missed, clipped=clipped), data


def diagnostic(db, part, receipt):
    view = api.surface(db, part)
    test = part == "test"
    if (
        receipt["plan"] != PLAN
        or receipt["order"] != list(api.POSITIONS)
        or receipt["algorithm"] != digest(Path(api.tooth_interactions.__file__))
        or receipt["words"] != list(api.WORDS)
        or receipt["loads"] != list(api.LOADS[part])
        or receipt["summary"] != (digest(score.REPORT) if test else TRAINING)
        or receipt["cost_source"] != (digest(score.ROWS) if test else study.ARCHIVE)
        or receipt["ticks_per_unit"] != view.scale
        or receipt["result"] != view.interactions()
    ):
        raise ValueError("Different interactions")
    return view


def confirm_train(view, rows, subsets):
    for k, name in enumerate(api.WORDS):
        actual = view.costs[k]
        proof = subsets["subsets"][name]
        if (
            proof["worst_ticks"] != int(actual.max())
            or proof["mean_ticks_sum"] != sum(map(int, actual.flat))
            or proof["missed"] != sum(sum(row[name]["missed"]) for row in rows)
            or proof["clipped"] != sum(sum(row[name]["clipped"]) for row in rows)
            or view.worst(k)
            != dict(
                word=name,
                site=proof["witness"]["site"],
                torque=proof["witness"]["torque"],
                cost=proof["worst"],
            )
        ):
            raise ValueError("Different training result")


def check(folder, sha, public=False):
    if not public:
        integrity.verify(folder, sha256=sha)
        if any(digest(folder / "provenance" / k) != digest(v) for k, v in sources().items()):
            raise ValueError("Different source file")
    db = api.evidence(folder, sha256=sha)
    note, plan, train = context()
    for name, key, table in metadata(note, plan):
        if not pa.Table.from_batches(list(db.batches(name, key))).equals(table):
            raise ValueError("Different layout or selection")
    drawings = geometries(db, plan)
    report = score.check(m.WINNER, PLAN)
    grid = study.sweep.verify_file(score.GRID, report["grid"])
    first, training = audit_part(db, "train", plan, None)
    last, test = audit_part(db, "test", plan, grid)
    if score.aggregate(plan, PLAN, grid, test) != report or test != score.saved():
        raise ValueError("Different test measurements")
    view = diagnostic(db, "train", study.sweep.verify_file(INTERACTIONS, FIRST))
    confirm_train(view, training, train)
    diagnostic(db, "test", study.sweep.verify_file(TRANSFER, digest(TRANSFER)))
    return dict(
        dataset=sha,
        counts=db.counts,
        **details(),
        drawings=drawings,
        train=first,
        test=last,
        readings=first["readings"] + last["readings"],
        primary=report["primary"],
        secondary=report["secondary"],
    )
