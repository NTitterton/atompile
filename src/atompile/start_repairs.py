"""One equal-mass edit after a failed start. Play and score without a model or a simulator."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import islice

import numpy as np

from . import launch_contact as real
from . import tooth_launches as launches

fine = real.fine
grade, c, g, s = fine.grade, fine.c, fine.g, fine.s
joined = launches.joined
NAME = "start-repairs"
DIRECTORY = joined.root(NAME)
PLANS = dict(
    rules="rules-launch-repair",
    service="rules-five-loads",
    plan="launch-repair-plan",
    inputs="launch-training",
    tokens="launch-tokens",
    fit="launch-fit",
    choices="launch-picks",
    answers="launch-transfer",
    result="launch-repair",
    refined="launch-refinement",
    direct="launch-contact",
)
SEATS = (*c.SINGLE, *c.TESTERS)
GROUPS = {k: len(g.panel_ids(k)) for k in g.PARTS}
WITH_CHOICES = g.PARTS[1:]


def sizes(n, f):
    if type(n) is not int or not 4 <= n <= 6 or type(f) is not int or not 258 <= f <= 387:
        raise ValueError("Unexpected direct or fine roster")
    return dict(
        requests=GROUPS.copy(),
        trials={k: v * g.G for k, v in GROUPS.items()},
        decisions={k: GROUPS[k] * len(SEATS) for k in WITH_CHOICES},
        starts=dict(settings=s.N),
        refinements=dict(proposed=2 * f),
        rotors=dict(geometry=n + 1),
        launches=dict(direct=2 * s.N * n),
        plans=dict(settings=len(PLANS)),
    )


def evidence(root=DIRECTORY, *, sha256=None):
    if sha256 is None:
        sha256 = joined.guide.read()["editions"].get(NAME, {}).get("manifest")
    if not joined.valid(sha256):
        raise ValueError("Need trusted Start Repairs manifest")
    db = joined.Snapshot(root, sha256=sha256)
    actual = db.counts
    n = actual.get("rotors", {}).get("geometry", 0) - 1
    count = actual.get("refinements", {}).get("proposed", 0)
    if actual != sizes(n, count // 2):
        raise ValueError("Different repair table sizes")
    return db


def number(split, index):
    ids = g.panel_ids(split)
    if type(index) is not int or not 0 <= index < len(ids):
        raise ValueError("Outside this question split")
    return ids[index]


def request(i, word, draft):
    """Only the observed starts enter this row. No estimate of an alternative appears."""
    return dict(
        id=i,
        draft=word,
        prompt=g.prompt(word, draft),
        initial=draft.passed.bit_count(),
        passed=s.flags(draft.passed).tolist(),
    )


def questions(db, split="test"):
    for i, row in zip(g.panel_ids(split), joined.rows(db, "requests", split), strict=True):
        passed = s.mask(np.asarray(row["passed"]))
        dummy = s.Outcome(passed, 0, "0" * 64)
        if row != request(i, row["draft"], dummy):
            raise ValueError("Changed prompt or starting feedback")
        yield row


def ask(db, split, index):
    number(split, index)
    return next(islice(questions(db, split), index, index + 1))


def edit(word, position, digit):
    if (
        type(position) is not int
        or not 0 <= position < 16
        or type(digit) is not int
        or not 0 <= digit <= 3
    ):
        raise ValueError("Use one tooth and a replacement cut from 0 through 3")
    s.number(word)
    if int(word[position]) == digit:
        raise ValueError("The original cut is not an edit")
    return position * 3 + digit - int(digit > int(word[position]))


def replacement(word, proposed):
    """Turn a complete revised drawing into one legal action."""
    s.number(word)
    s.number(proposed)
    diffs = [i for i in range(16) if word[i] != proposed[i]]
    if len(diffs) != 1:
        raise ValueError("Change exactly one tooth")
    pos = diffs[0]
    return edit(word, pos, int(proposed[pos]))


def _trial(i, action, name, original, x):
    a = action // 3
    b = int(name[a]) if action >= 0 else -1
    change = grade.compare(original.passed, x.passed)
    return dict(
        id=i,
        action=action,
        word=name,
        tooth=a,
        cut=b,
        passed=x.pack()[0],
        reserve=x.pack()[1],
        trace=x.trace,
        **change,
    )


def trials(i, word, raw):
    if len(raw) != g.G:
        raise ValueError("Expected a parent and 48 edits")
    target = g.teacher(raw)
    for j, name in enumerate(g.edits(word)):
        yield dict(**_trial(i, j - 1, name, raw[0], raw[j]), teacher=(j == target + 1))


def recover(i, word, records):
    original = list(records)
    rows = [s.Outcome.unpack([r["passed"], r["reserve"], r["trace"]]) for r in original]
    if original != list(trials(i, word, rows)):
        raise ValueError("Different tooth action, mask, teacher or outcome")
    return rows


@dataclass(frozen=True)
class Game:
    split: str
    index: int
    draft: str
    measurements: tuple

    @property
    def task(self):
        return request(number(self.split, self.index), self.draft, self.measurements[0])

    @property
    def target(self):
        return g.teacher(self.measurements)

    def payoff(self):
        """Return the 48 by 8 reward matrix for a simultaneous move."""
        return g.payoffs(g.changes(self.measurements)[None])[0].astype(np.float64) / 8

    def play(self, action):
        """Apply the same fallback to every player. Report every changed start."""
        tooth, cut = g.action(self.draft, action)
        observation, proposal = self.measurements[0], self.measurements[action + 1]
        a, b = observation.passed, proposal.passed
        detail = grade.compare(a, b)
        word = g.edits(self.draft)[action + 1]
        keep = detail["change"] > 0

        def codes(bits):
            return np.flatnonzero(s.flags(bits)).tolist()

        return dict(
            id=number(self.split, self.index),
            draft=self.draft,
            action=action,
            tooth=tooth,
            cut=cut,
            word=word,
            accepted=keep,
            installed=word if keep else self.draft,
            gained_codes=codes(b & ~a),
            lost_codes=codes(a & ~b),
            **detail,
        )


def games(db, split="train"):
    it = iter(joined.rows(db, "trials", split))
    for index, question in enumerate(questions(db, split)):
        word = question["draft"]
        outcomes = recover(question["id"], word, islice(it, g.G))
        game = Game(split, index, word, tuple(outcomes))
        if game.task != question:
            raise ValueError("Different starting launches")
        yield game
    if next(it, None) is not None:
        raise ValueError("Extra outcomes")


def submit(db, actions, split="test"):
    """Take one legal edit per draft, in split order. No averaging over attempts."""
    if len(actions) != len(g.panel_ids(split)) or any(
        type(i) is not int or not 0 <= i < g.ACTIONS for i in actions
    ):
        raise ValueError("Supply exactly one legal action per request")
    items = [game.play(j) for game, j in zip(games(db, split), actions, strict=True)]
    total = sum(v["gain"] for v in items)
    return dict(improved=sum(v["accepted"] for v in items), mean=total / len(items), details=items)


def decision(word, index, name, note, scores):
    if type(index) is not int or not 0 <= index < c.N or name not in SEATS:
        raise ValueError("Unknown game or player")
    if name not in c.PLAYERS:
        if scores is not None:
            raise ValueError("Unexpected aggregate logits")
    else:
        c.raw.values(name, [scores], 1)
    picks = note["picks"]
    tester = name in c.TESTERS
    move = picks["conditions" if tester else "moves"][name][index]
    edited = None if tester else picks["edited"][name][index]
    digits = (None, None) if tester else g.action(word, move)
    if (
        type(move) is not int
        or (tester and not 0 <= move < 8)
        or (not tester and edited != g.edits(word)[1 + move])
    ):
        raise ValueError("Unexpected decision")
    return dict(
        id=g.TRAIN + index,
        draft=word,
        player=name,
        tester=tester,
        choice=move,
        word=edited,
        tooth=digits[0],
        cut=digits[1],
        logits=scores,
    )


def proposals(db, split):
    if split not in WITH_CHOICES:
        raise ValueError("No predictions on training games")
    yield from joined.rows(db, "decisions", split)


def recover_scores(db, d):
    raw = {k: [] for k in c.PLAYERS}
    for part in WITH_CHOICES:
        line = iter(proposals(db, part))
        for i in g.panel_ids(part):
            word = g.draft(d["plan"], i)
            for name in SEATS:
                row = next(line, None)
                if row is None:
                    raise ValueError("Truncated ballot")
                scores = row["logits"]
                if name in raw:
                    raw[name].append(scores)
                elif scores is not None:
                    raise ValueError("Unexpected network outputs for an aggregate")
                if row != decision(word, i - g.TRAIN, name, d["choices"], scores):
                    raise ValueError("Changed physical action or submission order")
        if next(line, None) is not None:
            raise ValueError("Extra decision")
    return raw, c.verify(d["choices"], d["plan"], d["inputs"], raw)


def check(d, h):
    spec = d["rules"]
    panel = d["plan"]
    first, second = d["inputs"], d["answers"]
    train, test = d["fit"], d["choices"]
    summary, short, direct = d["result"], d["refined"], d["direct"]
    if (
        len(set(g.draft(panel, i) for i in range(g.TOTAL))) != g.TOTAL
        or any(len(panel[k]) != n for k, n in GROUPS.items())
        or panel["example"] != spec["example"]
        or (spec["train"], spec["test"], spec["seed"]) != (g.TRAIN, g.NEW, g.SEED)
        or spec["grid"] != [2, 2, g.STEP]
        or spec["load_pN_nm"] != 925
        or any(
            doc["rules"] != h["rules"]
            for doc in (panel, first, second, train, test, summary, short, direct)
        )
        or any(
            doc["plan"] != h["plan"]
            for doc in (first, second, train, test, summary, short, direct, d["tokens"])
        )
        or any(doc["choices"] != h["choices"] for doc in (summary, short, direct))
        or first["proposals"] is not None
        or second["proposals"] != h["choices"]
        or first["study"] != second["study"]
        or first["study"] != short["study"]
        or first["study"]["fields"] != spec["fields"]
        or direct["selection"] != spec["protocol"]
        or d["tokens"]["inputs"] != h["inputs"]
        or train["training"] != h["inputs"]
        or train["tokens"] != h["tokens"]
        or test["tokens"] != h["tokens"]
        or test["fit"] != h["fit"]
        or test["inputs"] != h["inputs"]
        or summary["inputs"] != h["inputs"]
        or summary["answers"] != h["answers"]
        or short["grade"] != h["result"]
        or direct["refinement"] != h["refined"]
        or direct["service"] != h["service"]
        or d["service"]["loads_pN_nm"][2] != spec["load_pN_nm"]
    ):
        raise ValueError("Different split, pass, code or report")


def panels(rows):
    """Restore both recording phases without counting any test draft twice."""
    if sorted(rows) != list(range(g.TOTAL)):
        raise ValueError("Incomplete set of start games")
    first, second = {}, {}
    for i, game in rows.items():
        if number(game.split, game.index) != i or len(game.measurements) != g.G:
            raise ValueError("Wrong measurement position")
        first[i] = list(game.measurements[: g.G if i < g.TRAIN else 1])
        if i >= g.TRAIN:
            second[i] = list(game.measurements[1:])
    return first, second


def history(rows, split):
    if split not in ("inputs", "answers"):
        raise ValueError("Unexpected measurement phase")
    origin = 0 if split == "inputs" else g.TRAIN
    for base in range(origin, g.TOTAL, 8):
        batch = []
        for i in range(base, base + 8):
            game = rows[i]
            words = g.edits(game.draft)
            for j in g.trials(split, i):
                batch.append([words[j], game.measurements[j].pack()])
        yield batch


def training(rows):
    records = [rows[i] for i in range(g.TRAIN)]
    deltas = np.stack([g.changes(item.measurements) for item in records])
    targets = [item.target for item in records]
    best = np.maximum(0, deltas.sum(2))
    return dict(
        teacher=targets,
        table=g.prior([x.draft for x in records], deltas),
        training=dict(
            initial=sum(x.measurements[0].passed.bit_count() for x in records),
            possible=int(best.max(1).sum()),
            improvable=int((best.max(1) > 0).sum()),
            beneficial=int((best > 0).sum()),
            all=int(best.sum()),
        ),
    )


def primary(db, d):
    raw = {number(part, q.index): q for part in g.PARTS for q in games(db, part)}
    first, second = panels(raw)
    for i, game in raw.items():
        if game.draft != g.draft(d["plan"], i):
            raise ValueError("Reordered games")
    for stage in ("inputs", "answers"):
        payload = list(history(raw, stage))
        count = sum(map(len, payload)) * s.N
        doc = d[stage]
        if (
            g.stamp(payload) != doc["payload"]
            or doc["measurements"] != count
            or doc["repeats"] != count
            or doc["split"] != stage
        ):
            raise ValueError("Changed launch history")
    values = training(raw)
    prompts = {k: g.stamp([raw[i].task["prompt"] for i in g.panel_ids(k)]) for k in g.PARTS}
    if d["inputs"]["prompts"] != prompts or any(v != d["inputs"][k] for k, v in values.items()):
        raise ValueError("Changed supervision or prompts")
    _, logp = recover_scores(db, d)
    stats, rows = grade.evaluate(d["plan"], first, second, d["choices"], logp)
    if any(g.stamp(d["result"][k]) != g.stamp(v) for k, v in stats.items()):
        raise ValueError("Changed paired grade")
    return stats, rows


def refinement_rows(cases, rows):
    labels = fine.read(rows, fine.unique(cases))
    names = {word: (q, case) for q, case in enumerate(cases) for word in case.values()}
    for word, pair in labels.items():
        index, case = names[word]
        for step, x in zip(fine.PHASES[:2], pair, strict=True):
            passed, reserve, trace = x.pack()
            yield dict(
                id=index + g.TRAIN,
                word=word,
                panel=step,
                passed=passed,
                reserve=reserve,
                trace=trace,
                count=x.passed.bit_count(),
                draft=word == case["draft"],
                table=word == case["table"],
                ensemble=word == case["ensemble"],
            )


def refinements(db, cases):
    records = list(joined.rows(db, "refinements", "proposed"))
    out = []
    if len(records) % 2:
        raise ValueError("Need both fine steps")
    for r, t in zip(records[::2], records[1::2], strict=True):
        out.append([r["word"], *[[v["passed"], v["reserve"], v["trace"]] for v in (r, t)]])
    if records != list(refinement_rows(cases, out)):
        raise ValueError("Missing or substituted timestep")
    return out


def inventory(db, drawings):
    parts = {}
    for row in joined.rows(db, "rotors", "geometry"):
        word = row["gear"]
        if word in parts or row["sha256"] != launches.signature(row):
            raise ValueError("Changed bonds or atoms")
        parts[word] = row
    if set(parts) != {"S8", *drawings}:
        raise ValueError("Missing or unrelated components")
    for name, spec in drawings.items():
        mass = 0
        for k, rotor in (("driver", "S8"), ("follower", name)):
            z = parts[rotor]["atomic_numbers"]
            if spec[k] != parts[rotor]["sha256"] or spec[k + "_atoms"] != len(z):
                raise ValueError("Changed gear")
            mass += joined.st.mass(np.array(z))
        if spec["name"] != name or mass != spec["mass_mDa"]:
            raise ValueError("Wrong mass or gear label")
    return parts


def direct(db, d, cases, records):
    info = d["direct"]
    target = real.targets(cases)
    names = fine.unique(target)
    drawings = info["drawings"]
    if (
        target != info["requests"]
        or sorted(drawings) != names
        or info["names"] != info["assignments"]["fresh"]
        or sorted(w for key in ("fresh", "control", "nominees") for w in info["assignments"][key])
        != names
    ):
        raise ValueError("Unexpected direct drawing")
    parts = inventory(db, drawings)
    saved = list(joined.rows(db, "launches", "direct"))
    ordered = launches.ungroup({"choices": dict(drawings=drawings)}, "new", saved)
    new = [q for q in ordered if q["key"][2] in info["names"]]
    n = 8 * len(new)
    if (
        info["payload"] != g.stamp(new)
        or n != info["recorded"]
        or n != info["repeated"]
        or info["reused"] + n != len(saved)
        or sum(row["result"]["steps"] for item in new for row in item["records"]) != info["steps"]
    ):
        raise ValueError("Different measured and reused launches")
    scores = real.motion.matrix(drawings, d["service"], ordered)
    if saved != list(launches.start_rows(ordered, scores)):
        raise ValueError("Saved labels differ from direct traces")
    estimated = fine.read(records, fine.unique(cases))
    result = real.report(target, scores, {k: estimated[k] for k in names})
    if any(g.stamp(info[k]) != g.stamp(v) for k, v in result.items()):
        raise ValueError("Changed direct grade")
    return dict(
        launches=len(saved),
        atom_records=sum(len(u["atomic_numbers"]) for u in parts.values()),
        cases={key: rec["observed"]["both"] for key, rec in result["trials"].items()},
    )


def replay(db):
    """Recompute the original training labels, choices and all three grading procedures."""
    d, h = joined.documents(db, PLANS)
    check(d, h)
    if list(joined.rows(db, "starts", "settings")) != [launches.key_data(i) for i in range(s.N)]:
        raise ValueError("Changed launch positions")
    metrics, coarse = primary(db, d)
    cases = fine.requested(d["plan"], d["choices"])
    records = refinements(db, cases)
    result = dict(
        **fine.summary(cases, records), study_changes=fine.comparison(cases, records, coarse)
    )
    if any(g.stamp(d["refined"][k]) != g.stamp(v) for k, v in result.items()):
        raise ValueError("Different paired fine results")
    return dict(
        primary=metrics["primary"],
        fine=result["results"]["both"]["paired"],
        **direct(db, d, cases, records),
    )
