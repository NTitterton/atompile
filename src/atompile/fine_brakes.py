"""Compare the three field estimates on the same drawings, wheel by wheel.

Fine Brakes keeps 1,092 wheels submitted on 480 random problems and all
1,129 orientations around Uniform. Every outcome is public. Do not score
missing random proposals as failures. Reserve new problems for blind tests.
"""

from __future__ import annotations

from dataclasses import dataclass

from . import fine_cuts as comparison
from . import five_brakes as game
from . import rim_survey as survey

d, joined, score = game.d, game.joined, game.scores
NAME = "fine-brakes"
DIRECTORY = joined.root(NAME)
FIELD = ("screen", "short", "fine")
GRID = ("20fs", "5fs", "1.25fs")
ROLES = comparison.PLAYERS
PLANS = {
    **game.PLANS,
    "random_rules": "rules-fine-cuts",
    "motors": "rules-drive-modes",
    "survey_rules": "rules-rim-survey",
    "answers": "fine-cuts-choices",
    "random": "fine-cuts",
    "modes": "drive-modes",
    "roster": "rim-survey-plan",
    "survey": "rim-survey",
    "finals": "survey-contact",
}
COUNTS = {"test": 1092, "repeat": 1129}


def sizes():
    return dict(
        rotors=dict(geometry=2),
        cuts=dict(geometry=1),
        starts=dict(settings=128),
        pairs=dict(COUNTS),
        moves=dict(test=1920),
        ranking=dict(repeat=1128),
        launches=dict(reference=1280, final=2560, survey=2560),
        plans=dict(settings=len(PLANS)),
    )


def evidence(root=DIRECTORY, *, sha256=None):
    if sha256 is None:
        sha256 = joined.guide.read()["editions"].get(NAME, {}).get("manifest")
    if not joined.valid(sha256):
        raise ValueError("Supply a trusted Fine Brakes manifest")
    db = joined.Snapshot(root, sha256=sha256)
    if db.counts != sizes():
        raise ValueError("Wrong Fine Brakes inventory")
    return db


def observation(item, j):
    ok = (item.robust >> j) & 1
    sums = None
    if ok:
        pos = (item.robust & ((1 << j) - 1)).bit_count()
        sums = dict(zip(score.ORDER, item.sums[pos].tolist(), strict=True))
    return dict(
        passed=[bool(mask >> j & 1) for mask in item.masks],
        all_five=bool(ok),
        credit=int(item.rewards()[j]),
        micro_eV=sums,
    )


@dataclass(frozen=True)
class Pair:
    """One orientation and three sets of five pass masks. Low bit is start zero."""

    drawing: str
    screen: score.Result
    short: score.Result
    fine: score.Result

    def __post_init__(self):
        if (
            type(self.drawing) is not str
            or len(self.drawing) != 16
            or set(self.drawing) - set("0123")
        ):
            raise ValueError("A drawing has 16 teeth")
        if not all(isinstance(x, score.Result) for x in self.steps):
            raise ValueError("Missing field result")

    @property
    def steps(self):
        return self.screen, self.short, self.fine

    @property
    def joint(self):
        return score.dual(self.short, self.fine)

    def start(self, j):
        """Both fine settings must pass to keep their average work credit."""
        if type(j) is not int or not 0 <= j < 128:
            raise ValueError("Start index outside 0 to 127")
        row = {k: observation(item, j) for k, item in zip(GRID, self.steps, strict=True)}
        a, b = row["5fs"], row["1.25fs"]
        ok = a["all_five"] and b["all_five"]
        numerator = a["credit"] + b["credit"] if ok else 0
        opening, drive, motion = d.loads.CODE[j]
        return dict(
            start=j,
            opening=opening,
            drive=drive,
            condition=motion,
            fields=row,
            both=ok,
            numerator=numerator,
            divisor=2 * d.SCALE,
            change=int(ok) - int(row["20fs"]["all_five"]),
        )

    def row(self):
        body = {}
        for k, v in zip(FIELD, self.steps, strict=True):
            fields = game.screen(self.drawing, v)
            del fields["drawing"]
            body[k] = fields
        robust = self.short.robust & self.fine.robust
        return dict(
            drawing=self.drawing,
            **body,
            joint=self.joint,
            gained=(robust & ~self.screen.robust).bit_count(),
            lost=(self.screen.robust & ~robust).bit_count(),
        )


def recover(row):
    w = row["drawing"]
    if any("drawing" in row[k] for k in FIELD):
        raise ValueError("Duplicate drawing field")
    p = Pair(w, *(game.recover(dict(drawing=w, **row[k])) for k in FIELD))
    if d.encode(p.row()) != d.encode(row):
        raise ValueError("Changed joint decision or transitions")
    return p


def pairs(db, split="test"):
    """Iterate unique orientations in drawing order. Each appears once per split."""
    if split not in COUNTS:
        raise ValueError("Use test or repeat")
    last = ""
    for _, row in zip(range(COUNTS[split]), joined.rows(db, "pairs", split), strict=True):
        item = recover(row)
        if item.drawing <= last:
            raise ValueError("Repeated or reordered wheel")
        yield item
        last = item.drawing


def moves(plan, lookup):
    for item in plan["drawings"]:
        for player in ROLES:
            code = item["choices"][player]
            w = d.complete(item["draft"], code)
            pair = lookup[w]
            counts = comparison.outcomes(*pair.steps)
            yield dict(
                index=item["index"],
                draft=item["draft"],
                player=player,
                cuts=code,
                drawing=w,
                passes=[counts[k][1].bit_count() for k in comparison.METHODS],
                credit=[int(counts[k][0]) for k in comparison.METHODS],
            )


def rankings(order, table, labels):
    for group in ("single", "double"):
        field = order[group]
        final = {w: i for i, w in enumerate(survey.rank(field, table), 1)}
        for i, w in enumerate(field, 1):
            t = table[w]
            work = [t["work"][k] for k in GRID[1:]]
            yield dict(
                drawing=w,
                edits=1 if group == "single" else 2,
                entry=next((k for k, v in labels.items() if v == w), ""),
                coarse_rank=i,
                joint_rank=final[w],
                passes=[t["coarse"], *(t["steps"][s] for s in GRID[1:]), t["robust"]],
                joint_credit=t["credit"],
                shared=t["shared"],
                vs_uniform_gained=t["gained"],
                vs_uniform_lost=t["lost"],
                qualified=t["qualified"],
                reference_micro_eV=[v["reference"] for v in work],
                candidate_micro_eV=[v["candidate"] for v in work],
            )


def shortlist(db, n=24):
    """Best by joint count, credit and code among the first n coarse double edits."""
    if type(n) is not int or not 1 <= n <= 1080:
        raise ValueError("Choose from 1 to 1080")
    candidates = []
    ranks = set()
    records = joined.rows(db, "ranking", "repeat")
    for i, row in zip(range(1128), records, strict=True):
        single = i < 48
        if row["edits"] != (1 if single else 2) or row["coarse_rank"] != (
            i + 1 if single else i - 47
        ):
            raise ValueError("Wrong coarse shortlist order")
        if single:
            continue
        ranks.add(row["joint_rank"])
        if row["coarse_rank"] <= n:
            candidates.append(row)
    if ranks != set(range(1, 1081)):
        raise ValueError("Fine ranking is incomplete")
    return min(candidates, key=lambda r: r["joint_rank"])


def _masks(records, drawings):
    """One bit per successful start, per brake and per fine resolution."""
    group = {w: {s: [0] * 5 for s in (5.0, 1.25)} for w in drawings}
    seen = set()
    for row in records:
        word, step, j = row["drawing"], row["step_fs"], row["start"]
        brake = d.loads.LOADS.index(row["brake_pN_nm"])
        key = (word, step, brake, j)
        if (
            word not in group
            or step not in group[word]
            or type(j) is not int
            or not 0 <= j < 128
            or type(row["passed"]) is not bool
            or key in seen
            or (row["opening"], row["drive"], row["condition"]) != d.loads.CODE[j]
        ):
            raise ValueError("Missing, repeated or misaligned direct trial")
        seen.add(key)
        if row["passed"]:
            group[word][step][brake] |= 1 << j
    if len(seen) != len(group) * 1280:
        raise ValueError("Missing contact launches")
    return {
        w: score.combined(tuple(by_step[5.0])) & score.combined(tuple(by_step[1.25]))
        for w, by_step in group.items()
    }


def transfer(db):
    """Which *same* starts pass both fine settings under fields and direct forces?"""
    labels = {"uniform": d.REFERENCE}
    for row in joined.rows(db, "ranking", "repeat"):
        role = row["entry"]
        if role:
            if role in labels:
                raise ValueError("Duplicate entry")
            labels[role] = row["drawing"]
    sets = {"reference": ["uniform"], "final": ["learned", "search"], "survey": ["full", "matched"]}
    if (
        set(labels) != {k for roles in sets.values() for k in roles}
        or len(set(labels.values())) != 5
    ):
        raise ValueError("Uniform and four distinct entries required")
    selected = {v for v in labels.values()}
    field = {}
    for row in joined.rows(db, "pairs", "repeat"):
        w = row["drawing"]
        if w in selected:
            if w in field:
                raise ValueError("Repeated orientation")
            q = recover(row)
            field[w] = q.short.robust & q.fine.robust
    if field.keys() != selected:
        raise ValueError("Missing finalist")
    output = {}
    for part, group in sets.items():
        masks = _masks(joined.rows(db, "launches", part), [labels[s] for s in group])
        for key in group:
            w = labels[key]
            a, b = field[w], masks[w]
            output[key] = dict(
                drawing=w,
                field=a.bit_count(),
                direct=b.bit_count(),
                shared=(a & b).bit_count(),
                gained=[i for i in range(128) if (b & ~a) >> i & 1],
                lost=[i for i in range(128) if (a & ~b) >> i & 1],
            )
    return output


def replay(db):
    """Repeat the field and direct grading on CPU using packaged results."""
    from . import fine_brake_replay

    return fine_brake_replay.run(db)
