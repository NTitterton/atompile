"""Build the complete tester and designer study from immutable simulation records."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pyarrow as pa

from atompile import gear_inspections as m
from atompile import inspection_replay as repeat
from atompile import integrity
from atompile.fetch import digest
from atompile.release import Package
from nanollm.gears import turn_live
from nanollm.rival import package

from . import inspection_checks as direct
from . import inspection_trials as io
from . import preserve_archive as prior
from . import tooth_patterns
from .body_archive import INT, TEXT

indexed, base, g, s = prior.indexed, prior.base, prior.g, prior.s
p, c = m.p, m.c
NAME = m.NAME
FOLDER = Path("artifacts/experiments") / NAME
CARD = Path("cards/gear-inspections.md")
RECEIPT = Path("reports/gear-inspections-dataset.json")
PROOF = Path("reports/gear-inspections-audit.json")

RULES = ("five-loads", "one-inspection")
DOCS = tuple(v for v in m.PLANS.values() if not v.startswith("rules-"))
RAW = tuple(m.PLANS[k] for k in ("initial", "alternatives", "choices", "result", "fine", "direct"))
MODS = tuple(
    dict.fromkeys(
        (
            m,
            repeat,
            m.tooth_recipe,
            m.starts,
            m.grade,
            m.refine,
            m.joined,
            c,
            c.panels,
            c.a,
            p,
            p.h,
            p.r,
            m.dev,
            direct,
            io,
            tooth_patterns,
            tooth_patterns.m,
            prior,
            *prior.MODS,
        )
    )
)
REQUEST = pa.schema(dict(id=INT, draft=TEXT, initial=TEXT, passed=INT))
CUTS = pa.schema(dict(sha256=TEXT, content=TEXT))
CHOICE = pa.schema(dict(id=INT, role=TEXT, player=TEXT, actions=pa.list_(INT)))
TRAIN = pa.schema(
    dict(
        id=INT,
        source=TEXT,
        draft=TEXT,
        fold=INT,
        initial=TEXT,
        after=pa.list_(TEXT, m.D),
        strict=pa.list_(INT),
        teacher=pa.list_(INT),
    )
)


def sources():
    return {
        **{"rules-" + k + ".json": Path("configs") / (k + ".json") for k in RULES},
        **{k + ".json": Path("reports") / (k + ".json") for k in DOCS},
        "catalog.json": Path("sources/catalog.json"),
        "objects.csv": Path("sources/objects.csv"),
        "Diamond_Machine_Parts.LICENSE": Path("third_party/Diamond_Machine_Parts.LICENSE"),
    }


def details():
    return dict(
        package=digest(Path(__file__)),
        sources={k: digest(v) for k, v in sources().items()},
        scripts={v.__name__: digest(Path(v.__file__)) for v in MODS},
        raw={k + ".json.gz": digest(Path("reports") / (k + ".json.gz")) for k in RAW},
    )


def plans():
    items = []
    for name, file in m.PLANS.items():
        path = sources()[file + ".json"]
        if path.is_symlink() or not path.is_file():
            raise ValueError("Missing plans")
        items.append(dict(name=name, sha256=digest(path), content=path.read_bytes().decode()))
    docs = {r["name"]: json.loads(r["content"]) for r in items}
    pins = {r["name"]: r["sha256"] for r in items}
    repeat.require(docs, pins)
    return docs, pins, g.table(items, g.PLANS)


def stock():
    parts = []
    for name, kind in (("S8", "S8"), ("intact", "H16")):
        part = tooth_patterns.m.rows.material(kind)[0]
        parts.append(indexed.part(name, part))
    source = sources()["tooth-recipe.json"].read_bytes()
    lab = m.tooth_recipe.library(*parts, m.tooth_recipe.parse(source))
    recipe = dict(sha256=m.tooth_recipe.PIN, content=source.decode())
    return lab, g.table(parts, indexed.ROTOR), g.table([recipe], CUTS)


def questions(words, initial):
    for role in c.ROSTERS:
        prompts = (m.question(role, i, w, initial[i][0]) for i, w in enumerate(words))
        yield "questions", role, g.table(prompts, prior.QUESTIONS)
    messages = (m.request(i, w, initial[i][0]) for i, w in enumerate(words))
    yield "requests", "test", g.table(messages, REQUEST)
    keys = (m.starts.key_data(i) for i in range(m.T))
    yield "starts", "settings", g.table(keys, prior.prior.KEY)


def decisions(d, words, seen):
    raw = c.read_archive(d["choices"]["archive"])
    c.validate_runs(d["choices"]["runs"], raw, d["fit"])
    players = c.read(d["choices"]["decisions"], seen)
    for case in p.CASES:
        yield "decisions", case, g.table(m.choices(players[case]), CHOICE)
        yield "predictions", case, g.table(m.outputs(words, raw[case]), prior.PREDICTION)


def trials(words, initial, alternatives):
    for i, w in enumerate(words):
        yield from m.trial_rows(i, w, (*initial[i], *alternatives[i]))


def records(d, h, lab):
    for kind, key, path in (("fields", "fine", direct.STEPS), ("direct", "direct", direct.FORCES)):
        direct.archive(
            SimpleNamespace(
                kind=kind,
                phase="check",
                picks=h["choices"],
                refinement=h["fine"] if kind == "direct" else None,
            )
        )
        body = direct.s.raw(direct.raw(path), direct.LIMIT)
        if m.g.stamp(body) != d[key]["payload"] or digest(direct.raw(path)) != d[key]["archive"]:
            raise ValueError("Changed follow-up traces")
        if kind == "fields":
            values = repeat.launch_refinement.read(body, d[key]["names"])
            rows = repeat.paths.refinement_rows(values)
            yield "refinements", "proposed", g.table(rows, prior.parent.REFINEMENT)
        else:
            keys = [(x[0], x[1]) for x in body]
            if keys != sorted(set(keys)) or m.g.stamp(keys) != d[key]["ordered"]:
                raise ValueError("Unexpected probes")
            yield (
                "launches",
                "direct",
                g.table(repeat.direct_rows(lab, d["service"], keys, body), indexed.LAUNCH),
            )


def counts(d):
    return m.sizes(d["direct"]["recorded"])


def make():
    d, h, settings = plans()
    lab, parts, cut = stock()
    out = [
        ("plans", "settings", settings),
        ("rotors", "geometry", parts),
        ("cuts", "geometry", cut),
    ]
    out.append(("training", "train", g.table(m.training(*p.h.training()), TRAIN)))
    panel, report, initial = io.archive("initial", h["plan"], None, "check")
    if panel != d["plan"] or report != d["initial"]:
        raise ValueError("Unexpected test observations")
    words = panel["drafts"]
    out.extend(questions(words, initial))
    seen = p.h.states([items[0] for items in initial])
    out.extend(decisions(d, words, seen))
    _, note, rest = io.archive("alternatives", h["plan"], h["choices"], "check")
    if note != d["alternatives"]:
        raise ValueError("Changed trials")
    out.append(("trials", "test", g.table(trials(words, initial, rest), prior.TRIAL)))
    scores, details = m.grade.study(h["plan"], h["choices"], h["alternatives"])
    if dict(**scores, archive=digest(m.grade.DETAILS)) != d["result"] or m.grade.read_detail(
        d["result"]["archive"]
    ) != c.write(details):
        raise ValueError("Different test details")
    out.extend(records(d, h, lab))
    if len(out) != sum(map(len, counts(d).values())) or any(
        counts(d)[name][part] != len(data) for name, part, data in out
    ):
        raise ValueError("Changed question or measurement counts")
    return d, out


def prepare(dest):
    pkg = Package(dest, link_large=True)
    for name, path in sources().items():
        pkg.add(path, "provenance/" + name)
    d, tables = make()
    for name, part, table in tables:
        package.store(pkg, name, part, part, table)
    expected = counts(d)
    if pkg.totals != expected:
        raise ValueError("Changed archive sizes")
    pkg.finish(
        CARD, "AtomPile Gear Inspections", "questions", {k: turn_live.CAD[k] for k in ("S8", "H16")}
    )
    return dict(
        **integrity.verify(dest, sha256=digest(dest / "manifest.json")),
        counts=expected,
        card=digest(CARD),
        **details(),
    )


def check(folder, sha, public=False):
    if not public:
        integrity.verify(folder, sha256=sha)
        if any(digest(folder / "provenance" / k) != digest(v) for k, v in sources().items()):
            raise ValueError("Different study sources")
    db = m.evidence(folder, sha256=sha)
    d, tables = make()
    for name, part, table in tables:
        indexed.earlier.same(db, name, part, table)
    if m.joined.documents(db, m.PLANS)[0] != d:
        raise ValueError("Changed original plans")
    return dict(dataset=sha, counts=counts(d), **details(), **m.replay(db))
