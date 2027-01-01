"""Rebuild gears and play matched repair menus using verified Parquet tables only.

The test partition requires removal of path 15. Keep the two layouts in one
pair, all four rotations and all eight physical test signs together.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import cut_recipe as recipe
from . import load_tables as joined
from . import support_forces as panel

result = panel.study
g = result.g
p, r = panel.p, panel.p.inventory
rank = panel.run.players
NAME = "support-repairs"
DIRECTORY = joined.root(NAME)
PLANS = dict(
    rules="rules-paired-supports",
    roster="rules-restored-paths",
    recipe="cut-recipe",
    fixture="trim-service-plan",
    original="four-cuts-list",
    earlier="four-cuts-choices",
    library="restored-paths-list",
    submissions="restored-paths-choices",
    comparison="restored-paths",
    questions="support-questions",
    examples="support-training",
    prompts="support-tokens",
    fit="support-fit",
    picks="support-choices",
    result="paired-supports",
    forces="support-forces",
)
INDICES = range(4)
LETTERS = "ABCD"
TRACKS = ("repair", "challenge")
SPLITS = ("train", "test")
FORCE = ("search", "repair")
WIDTH = g.game.COLS


def sizes(ntrain, ntest, eligible_train, eligible_test, measured):
    if (
        any(
            type(n) is not int or n % 4 or not 4 <= n <= 2 * p.CAPS[k]
            for k, n in zip(SPLITS, (ntrain, ntest), strict=True)
        )
        or not 4 * ntrain <= eligible_train
        or not 4 * ntest <= eligible_test
        or eligible_train + eligible_test > r.COUNT
        or not 1 <= measured <= len(rank.PLAYERS) + 12
    ):
        raise ValueError("Inconsistent Support Repairs table sizes")
    totals = dict(search=measured, repair=panel.N * 4)
    menus = dict(train=ntrain, test=ntest)
    return dict(
        rotors=dict(geometry=2),
        cuts=dict(geometry=1),
        paths=dict(geometry=rank.WIDTH),
        programs=dict(geometry=r.COUNT),
        springs=dict(train=eligible_train, test=eligible_test),
        inputs=menus,
        targets=menus,
        questions={role: ntest * 4 for role in TRACKS},
        nominations=dict(search=len(rank.PLAYERS) * rank.TOP),
        readouts=dict(test=ntest * 4 * len(g.order(False))),
        decisions=dict(repair=ntest * len(g.DESIGN), challenge=ntest * len(g.CHALLENGE)),
        trials=totals,
        loads={k: v * 8 for k, v in totals.items()},
        plans=dict(settings=len(PLANS)),
    )


def evidence(root=DIRECTORY, *, sha256=None):
    if sha256 is None:
        sha256 = joined.guide.read()["editions"].get(NAME, {}).get("manifest")
    if not joined.valid(sha256):
        raise ValueError("Need a trusted Support Repairs manifest")
    db = joined.Snapshot(root, sha256=sha256)
    c = db.counts
    try:
        expected = sizes(
            c["inputs"]["train"],
            c["inputs"]["test"],
            c["springs"]["train"],
            c["springs"]["test"],
            c["trials"]["search"],
        )
    except KeyError as e:
        raise ValueError("Missing Support Repairs table") from e
    if c != expected:
        raise ValueError("Wrong table sizes")
    return db


def paths(f):
    for j, (kind, sites, angle, radius, z, ppm) in enumerate(f["chains"]):
        yield dict(
            edit="cut" if kind < 0 else "fill",
            path=j if kind < 0 else j - r.REMOVALS,
            sites=sites,
            angle_deg=angle,
            radius_tenth_A=radius,
            height_tenth_A=z,
            energy_ppm=kind * ppm,
            unrounded_ppm=kind * f["ppm"][j],
        )


def programs(rows):
    for i, row in enumerate(rows):
        action = row["paths"]
        yield dict(
            id=i,
            gear=rank.name(action),
            removed=action[:5],
            restored=action[-1],
            partition=p.part(action[:5]),
            status=row["status"],
            carbon_sha256=row.get("carbon_sha256"),
            caps=row.get("caps"),
            drift_A=row.get("drift_A"),
        )


def springs(rows, mode):
    if mode not in SPLITS:
        raise ValueError("Unknown spring partition")
    for i, row in enumerate(rows):
        if row["status"] == "eligible" and p.part(row["paths"][:5]) == mode:
            yield dict(
                id=i,
                gear=rank.name(row["paths"]),
                carbon_sha256=row["carbon_sha256"],
                k_A2=row["k_A2"],
                margin=row["margin"],
            )


def restore(db, f):
    """Join spring labels only onto the eligible programs in the corresponding split."""
    streams = {k: joined.rows(db, "springs", k) for k in SPLITS}
    rows = []
    for i, (item, expected) in enumerate(
        zip(joined.rows(db, "programs", "geometry"), r.enumerate_moves(f), strict=True)
    ):
        action = item["removed"] + [item["restored"]]
        if list(expected) != action or item["id"] != i or p.part(action[:5]) != item["partition"]:
            raise ValueError("Changed path order or split")
        info = dict(paths=action, status=item["status"])
        if info["status"] == "eligible":
            row = next(streams[item["partition"]], None)
            if (
                not row
                or row["id"] != i
                or row["gear"] != item["gear"]
                or row["carbon_sha256"] != item["carbon_sha256"]
                or set(row) != {"id", "gear", "carbon_sha256", "k_A2", "margin"}
            ):
                raise ValueError("Reassigned spring response")
            info.update(
                carbon_sha256=row["carbon_sha256"],
                caps=item["caps"],
                drift_A=item["drift_A"],
                k_A2=row["k_A2"],
                margin=row["margin"],
            )
        rows.append(info)
    if any(next(stream, None) is not None for stream in streams.values()) or list(
        programs(rows)
    ) != list(joined.rows(db, "programs", "geometry")):
        raise ValueError("Unexpected inventory rows")
    return rows


@dataclass(frozen=True)
class Workshop:
    stock: recipe.Library
    features: dict
    proposals: dict

    def build(self, gear):
        """Return an indexed driver and hydrogen-capped follower in their own coordinates."""
        if type(gear) is not str or gear not in self.proposals:
            raise ValueError("Use an eligible program name")
        action, digest = self.proposals[gear]
        sites = r.sites(self.stock.base, self.features, action)
        if r.cut.edge.stamp(sites) != digest:
            raise ValueError("Wrong carbon sites")
        follower, _ = recipe.parts.remove(self.stock.stock, np.array(sites, dtype=np.int64))
        if follower.mass_mDa + self.stock.driver.mass_mDa != r.MASS:
            raise ValueError("Different wheel mass")
        return self.stock.driver, follower


def factory(stock, rows):
    chains = list(rows)
    counts = [r.REMOVALS, r.RESTORES]
    if (
        len(chains) != rank.WIDTH
        or [x["edit"] for x in chains] != ["cut"] * counts[0] + ["fill"] * counts[1]
        or [x["path"] for x in chains] != [i for n in counts for i in range(n)]
        or tuple(tuple(item["sites"]) for item in chains[: counts[0]]) != stock.chains
    ):
        raise ValueError("Changed support sites")
    return dict(
        chains=[[-1 if row["edit"] == "cut" else 1, row["sites"]] for row in chains],
        conflicts=[],
        touches=[],
    )


def library(db):
    """Only the four geometry tables are needed to export one of the eligible drawings."""
    (cut,) = joined.rows(db, "cuts", "geometry")
    if cut["sha256"] != recipe.PIN:
        raise ValueError("Changed base recipe")
    stock = recipe.from_tables(db, recipe.parse(cut["content"].encode()))
    features = factory(stock, joined.rows(db, "paths", "geometry"))
    proposals = {}
    for z in joined.rows(db, "programs", "geometry"):
        if z["status"] == "eligible":
            a = z["removed"] + [z["restored"]]
            name = rank.name(a)
            if name != z["gear"] or name in proposals:
                raise ValueError("Unknown or repeated name")
            proposals[name] = (tuple(a), z["carbon_sha256"])
    return Workshop(stock, features, proposals)


def menus(cases):
    for row in cases:
        yield dict(id=row["id"], removed=row["removed"], menu=row["menu"], **row["inputs"])


def inputs(db, part="test"):
    if part not in SPLITS:
        raise ValueError("Use train or test")
    for row in joined.rows(db, "inputs", part):
        yield dict(
            id=row["id"],
            removed=row["removed"],
            menu=row["menu"],
            inputs={k: row[k] for k in ("cuts", "fills", "twists_udeg")},
        )


def order(shift):
    if type(shift) is not int or shift not in INDICES:
        raise ValueError("Expected shift 0 to 3")
    return [(shift + j) % 4 for j in INDICES]


def ident(track, i, shift):
    if track not in TRACKS:
        raise ValueError("Unexpected track")
    return f"{track}-{i:03d}-{shift}"


def question(track, rows, i, shift):
    if type(i) is not int or not 0 <= i < len(rows):
        raise ValueError("Unknown drawing number")
    label = ident(track, i, shift)
    inputs = rows[i]["inputs"]

    def display(v):
        return " ".join(map(str, v))

    remove = "\n".join(display(v) for v in inputs["cuts"])
    restore = "\n".join(
        f"{a} " + display(inputs["fills"][j]) for a, j in zip(LETTERS, order(shift), strict=True)
    )
    intro = (
        "Five carbon paths have been removed from a 16-tooth hydrocarbon gear. "
        "Restore exactly one path. All four options give a mass of 121998.151 Da with the driver. "
        "At 1070 pN nm each signed twist magnitude should stay between 20000 and 40000 microdegrees. "
        "The margin is the smaller distance to either limit, negative outside that range. "
        "A repair is worth its smallest estimated margin over eight signed loads. "
        "The four diameters are 0 (sectors 0 and 4), 1 (1 and 5), 2 (2 and 6), 3 (3 and 7).\n"
        "Original gear plus and minus twists in microdegrees, in diameter order\n"
        + display(inputs["twists_udeg"])
        + "\n"
        "Path columns give carbon count, angle in degrees, radius and height in tenths of an angstrom, "
        "and local strain energy change in parts per million.\n"
        "Removed paths and losses\n"
        + remove
        + "\nPossible restorations and gains\n"
        + restore
        + "\n"
    )
    if track == "repair":
        task = "Choose the repair with the highest worst margin. Return a JSON object with id and choice, a letter A to D."
    else:
        task = (
            "Choose each repair’s weakest diameter, taking the worse of its two signs. "
            "Return a JSON object with id and axes, a list of four integers 0 to 3, one for each repair A to D in order."
        )
    return dict(id=label, prompt=intro + task)


def questions(track, rows):
    for i in range(len(rows)):
        for shift in INDICES:
            yield question(track, rows, i, shift)


def nominations(doc):
    for k in rank.PLAYERS:
        values = doc["players"][k]
        for i, gear in enumerate(values["shortlist"], 1):
            yield dict(
                player=k,
                position=i,
                gear=gear,
                first=i == 1,
                refined=gear == values.get("refined"),
                tested=gear in doc["jobs"],
            )


def readouts(raw, n):
    for name, values in g.unpack(raw, n).items():
        for i, z in enumerate(values):
            yield dict(player=name, id=i // 4, shift=i % 4, logits=z.tolist())


def recover(db, n):
    stream = joined.rows(db, "readouts", "test")
    buf = {name: np.empty((n * 4, WIDTH), dtype="<f4") for name in g.order(False)}
    for name, table in buf.items():
        for i in range(n * 4):
            row = next(stream, None)
            if (
                not row
                or row["player"] != name
                or row["id"] != i // 4
                or row["shift"] != i % 4
                or len(row["logits"]) != WIDTH
            ):
                raise ValueError("Reordered or missing score")
            table[i] = row["logits"]
    if next(stream, None) is not None:
        raise ValueError("Unexpected score rows")
    raw = {}
    offset = 0
    for i, length in enumerate(g.sizes(n)):
        raw[str(i)] = g.pack({k: v[offset : offset + length] for k, v in buf.items()}, length)
        offset += length
    return raw


def decisions(votes):
    for role, group in zip(TRACKS, ("restoration", "diameter"), strict=True):
        items = []
        for k, answers in sorted(votes[group].items()):
            for i, answer in zip(votes["order"], answers, strict=True):
                items.append(dict(player=k, id=i, choices=[answer] if role == "repair" else answer))
        yield role, items


def replay(db):
    from . import support_replay

    return support_replay.run(db)
