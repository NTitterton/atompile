"""Explore the two-bridge search from downloaded AtomPile tables.

IDs are local to carbon budget and zero-based. The last two columns contain
restoration numbers 0 through 76. The internal arrays use 20 through 96.
Only drawings with an eligible verdict passed the full geometry checks.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import bridge_forces as final
from . import support_repairs as earlier

joined = earlier.joined
recipe = earlier.recipe
screen = final.screen
s, b = final.s, final.b
readout, game = s.readouts, s.p
LEVELS = b.LEVELS
NAME = "bridge-search"
DIRECTORY = joined.root(NAME)
FIELDS = tuple("cut_" + str(i) for i in range(6)) + ("fill_0", "fill_1")
PLANS = dict(
    rules="rules-two-bridges",
    play="rules-bridge-game",
    recipe="cut-recipe",
    fixture="trim-service-plan",
    pairs="bridge-interactions",
    library="restored-paths-list",
    study="bridge-game",
    tokens="bridge-tokens",
    fit="bridge-fit",
    logits="bridge-players",
    picks="bridge-choices",
    graded="bridge-screen",
    forces="two-bridges",
)


def split(level):
    if type(level) is not int or level not in LEVELS:
        raise ValueError("Expected a saving of 16, 20 or 24 carbons")
    return "minus" + str(level)


def sizes(attempted, measured, tested):
    n = sum(b.SIZES.values())
    limit = 3 * (s.DRAW + s.KEEP * len(s.METHODS))
    if (
        any(type(k) is not int for k in (attempted, measured, tested))
        or not 3 * s.DRAW <= measured <= min(attempted, limit)
        or attempted > n
        or not 3 <= tested <= 3 * (len(s.FORCE) + len(s.REFINE))
    ):
        raise ValueError("Inconsistent search and measurement counts")
    return dict(
        plans=dict(settings=len(PLANS)),
        rotors=dict(geometry=2),
        cuts=dict(geometry=1),
        paths=dict(geometry=b.N),
        programs={split(k): b.SIZES[k] for k in LEVELS},
        inspections=dict(geometry=attempted),
        interactions=dict(basis=b.COUNT),
        training=dict(train=b.rf.COUNT),
        questions=dict(pairs=game.ACTIVE),
        readouts=dict(pairs=game.CONTEXTS * len(readout.order(False))),
        coefficients=dict(train=game.ACTIVE),
        nominations=dict(test=limit),
        forecasts=dict(test=measured),
        springs=dict(test=measured),
        trials=dict(test=tested),
        loads=dict(test=8 * tested),
    )


def evidence(root=DIRECTORY, *, sha256=None):
    if sha256 is None:
        sha256 = joined.guide.read()["editions"].get(NAME, {}).get("manifest")
    if not joined.valid(sha256):
        raise ValueError("Supply a trusted Bridge Search manifest")
    db = joined.Snapshot(root, sha256=sha256)
    c = db.counts
    try:
        expected = sizes(c["inspections"]["geometry"], c["springs"]["test"], c["trials"]["test"])
    except KeyError as e:
        raise ValueError("Missing Bridge Search table") from e
    if c != expected:
        raise ValueError("Unexpected Bridge Search counts")
    return db


def columns(codes):
    if (
        codes.dtype != np.uint8
        or codes.ndim != 2
        or codes.shape[1] != 8
        or not len(codes)
        or np.any(codes[:, 1:] <= codes[:, :-1])
        or codes[:, 5].max() >= b.SPLIT
        or codes[:, 6].min() < b.SPLIT
        or codes[:, 7].max() >= b.N
    ):
        raise ValueError("Unordered or out-of-range program")
    return {k: codes[:, i] if i < 6 else codes[:, i] - b.SPLIT for i, k in enumerate(FIELDS)}


def programs(db, level, *, offset=0, take=None):
    """Stream NumPy arrays of local paths. Row offset is the program number."""
    part = split(level)
    if (
        type(offset) is not int
        or not 0 <= offset < b.SIZES[level]
        or (
            take is not None and (type(take) is not int or not 1 <= take <= b.SIZES[level] - offset)
        )
    ):
        raise ValueError("Program range out of bounds")
    count = 0
    for batch in db.batches("programs", part, offset=offset, take=take, batch_size=16384):
        if tuple(batch.schema.names) != FIELDS or any(
            x.null_count or str(x.type) != "uint8" for x in batch.columns
        ):
            raise ValueError("Different program schema")
        a = np.column_stack([x.to_numpy() for x in batch.columns])
        if np.any(a[:, 6:] >= b.N - b.SPLIT):
            raise ValueError("Unknown restoration")
        check = a.copy()
        check[:, 6:] += b.SPLIT
        columns(check)
        count += len(a)
        yield a
    if count != (take if take is not None else b.SIZES[level] - offset):
        raise ValueError("Incomplete program range")


def program(db, level, index):
    """One eight-integer action without reading any predictions or results."""
    screen.identifier(level, index)
    (block,) = programs(db, level, offset=index, take=1)
    return block[0].tolist()


def inspect_rows(f, claims):
    for level in LEVELS:
        part = claims["by_carbon"][str(level)]
        codes = b.matrix(f, level)
        for key in sorted(part["geometry"], key=int):
            i = int(key)
            data = part["geometry"][key]
            if key != str(i):
                raise ValueError("Different program ID")
            name = screen.identifier(level, i)
            s.ok(data)
            yield dict(
                gear=name,
                level=level,
                index=i,
                paths=b.action(codes[i].tolist()),
                status=data["status"],
                carbon_sha256=data.get("carbon_sha256"),
                caps=data.get("caps"),
                drift_A=data.get("drift_A"),
            )


@dataclass(frozen=True)
class Workshop:
    stock: recipe.Library
    features: dict
    checked: dict

    def removed(self, name):
        if (
            not isinstance(name, str)
            or name not in self.checked
            or self.checked[name]["status"] != "eligible"
        ):
            raise ValueError("Use a geometry-checked eligible drawing")
        row = self.checked[name]
        key = list(row["paths"][:6]) + [i + b.SPLIT for i in row["paths"][6:]]
        if b.action(key) != row["paths"]:
            raise ValueError("Unsorted paths")
        sites = b.edit(self.features, self.stock.base, key)
        if b.rf.cut.edge.stamp(sites) != row["carbon_sha256"]:
            raise ValueError("Different vacancies")
        return sites

    def build(self, name):
        """Reconstruct a checked drawing in local coordinates. No force data are needed."""
        sites = self.removed(name)
        level = self.checked[name]["level"]
        part, _ = recipe.parts.remove(self.stock.stock, np.array(sites, np.int64))
        if self.stock.driver.mass_mDa + part.mass_mDa != b.MASSES[level]:
            raise ValueError("Changed gear mass")
        return self.stock.driver, part


def library(db):
    """Download rotors, cuts, paths and inspections from the geometry splits."""
    (cut,) = joined.rows(db, "cuts", "geometry")
    if cut["sha256"] != recipe.PIN:
        raise ValueError("Changed stock recipe")
    stock = recipe.from_tables(db, recipe.parse(cut["content"].encode()))
    f = earlier.factory(stock, joined.rows(db, "paths", "geometry"))
    checked = {}
    last = None
    for row in joined.rows(db, "inspections", "geometry"):
        key = row["level"], row["index"]
        name = screen.identifier(*key)
        if row["gear"] != name or name in checked or (last is not None and last >= key):
            raise ValueError("Wrong inspection order")
        values = {
            k: row[k] for k in ("status", "carbon_sha256", "caps", "drift_A") if row[k] is not None
        }
        s.ok(values)
        checked[name] = row
        last = key
    return Workshop(stock, f, checked)


def training(records):
    for i, entry in enumerate(records):
        yield dict(
            id=i,
            **{
                k: entry.get(k)
                for k in ("paths", "status", "carbon_sha256", "caps", "drift_A", "k_A2", "margin")
            },
        )


def restore(db):
    records = []
    for i, row in enumerate(joined.rows(db, "training", "train")):
        if row["id"] != i:
            raise ValueError("Different training order")
        item = dict(paths=row["paths"], status=row["status"])
        if item["status"] == "eligible":
            item.update({k: row[k] for k in ("carbon_sha256", "caps", "drift_A", "k_A2", "margin")})
        records.append(item)
    if list(training(records)) != list(joined.rows(db, "training", "train")):
        raise ValueError("Different six-path examples")
    return records


def interactions(note):
    f = note["features"]
    lookup = {v: i for i, v in enumerate(game.markers(f))}
    for row, coef in zip(note["inputs"], note["terms"], strict=True):
        yield dict(**row, delta=coef, marker=lookup.get(tuple(row["ids"])))


TEXT = """Two edits inside a carbon gear. Goal at 1070 pN nm is 20000 to 40000 microdegrees on every signed load.
Parent twists in microdegrees by axis, sectors, plus and minus
0 04 {a[0]:05d} {a[1]:05d}
1 15 {a[2]:05d} {a[3]:05d}
2 26 {a[4]:05d} {a[5]:05d}
3 37 {a[6]:05d} {a[7]:05d}
Each row gives signed carbon count, angle in degrees, radius and height in tenths of an angstrom, signed energy change and four twist changes in ppm. Negative carbon means remove, positive means restore. Positive twist change means softer.
{first}
{second}
Extra twist change from using both together in ppm
{pair}
Should a design include both edits? A favors, B avoids. Also name the weakest axis 0 to 3."""


def rounded(x):
    return min(999999, max(-999999, b.closest(int(x), 100)))


def vector(values):
    return " ".join(f"{rounded(x):+07d}" for x in values)


def marker(path, term):
    side, sites, a, r, z, u = path
    return f"{side * len(sites):+03d} {a:03d} {r:03d} {z:+04d} {side * u:+07d} " + vector(term)


def prompts(note):
    f = note["features"]
    single, pair = b.arrays(note)
    readings = [round(1000 * f["angles_mdeg"][axis + s]) for axis in b.AXES for s in ("+", "-")]
    paths = [marker(t, z) for t, z in zip(f["chains"], single, strict=True)]
    return [
        TEXT.format(a=readings, first=paths[i], second=paths[j], pair=vector(pair[i, j]))
        for i, j in game.markers(f)
    ]


def question_rows(note):
    for i, (pair, body) in enumerate(
        zip(game.markers(note["features"]), prompts(note), strict=True)
    ):
        yield dict(marker=i, left=pair[0], right=pair[1], prompt=body)


def questions(db):
    """Return unpadded pair prompts in model order, without predictions or outcomes."""
    result = []
    last = None
    for i, row in enumerate(joined.rows(db, "questions", "pairs")):
        pair = (row["left"], row["right"])
        if (
            i != row["marker"]
            or not 0 <= pair[0] < b.SPLIT
            or not pair[0] < pair[1] < b.N
            or (last is not None and last >= pair)
            or not isinstance(row["prompt"], str)
            or not row["prompt"]
        ):
            raise ValueError("Different prompt sequence")
        result.append(row["prompt"])
        last = pair
    if len(result) != game.ACTIVE:
        raise ValueError("Missing prompt")
    return result


def readouts(raw):
    for name, values in readout.unpack(raw).items():
        for i, row in enumerate(values):
            yield dict(
                player=name,
                context=i,
                marker=i % game.ACTIVE,
                padding=i >= game.ACTIVE,
                logits=row.tolist(),
            )


def recover(db):
    stream = joined.rows(db, "readouts", "pairs")
    buf = {}
    for name in readout.order(False):
        scores = np.empty((game.CONTEXTS, game.WIDTH), dtype="<f4")
        for i in range(game.CONTEXTS):
            v = next(stream, None)
            if (
                not v
                or (v["player"], v["context"], v["marker"], v["padding"])
                != (name, i, i % game.ACTIVE, i >= game.ACTIVE)
                or len(v["logits"]) != game.WIDTH
            ):
                raise ValueError("Different ordering or missing scores")
            scores[i] = v["logits"]
        buf[name] = scores
    if next(stream, None) is not None:
        raise ValueError("Trailing scores")
    raw = {}
    start = 0
    for i, n in enumerate(readout.SIZES):
        raw[str(i)] = readout.pack({k: v[start : start + n] for k, v in buf.items()}, n)
        start += n
    return raw


def coefficients(claims):
    for i, v in enumerate(claims["coefficients"]):
        yield dict(marker=i, ridge=v)


def nominations(claims):
    for level in LEVELS:
        group = claims["by_carbon"][str(level)]["choices"]
        for player in ("sample", *s.METHODS):
            ballot = group[player]
            for i, (index, rank) in enumerate(
                zip(ballot["accepted"], ballot["ranks"], strict=True)
            ):
                yield dict(
                    gear=screen.identifier(level, index),
                    level=level,
                    index=index,
                    player=player,
                    position=i,
                    rank=rank,
                )


def forecasts(claims):
    for level in LEVELS:
        plans = claims["by_carbon"][str(level)]
        for i in s.accepted(plans["choices"]):
            yield dict(
                gear=screen.identifier(level, i), level=level, index=i, **plans["forecasts"][str(i)]
            )


def replay(db):
    """Repeat the full search, selection and force grading with NumPy and Arrow."""
    from .bridge_replay import run

    return run(db)
