"""Read Neighbor Repairs and replay each prescribed edit without CUDA or simulation."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import islice

import numpy as np

from . import neighbor_contacts as direct
from . import start_repairs as history

fine = direct.fine
assessment = fine.assessment
m, panel = assessment.m, assessment.panel
joined, launches, g, s = history.joined, history.launches, history.g, history.s
NAME = "neighbor-repairs"
DIRECTORY = joined.root(NAME)
PLANS = dict(
    rules="rules-neighbor-repairs",
    service="rules-five-loads",
    training="launch-training",
    old="launch-repair-plan",
    reference="launch-fit",
    development="tooth-neighbors",
    plan="neighbor-drawings",
    initial="neighbor-initial",
    fit="neighbor-fit",
    choices="neighbor-choices",
    measurements="neighbor-alternatives",
    result="neighbor-results",
    refined="neighbor-steps",
    direct="neighbor-contacts",
)
SEATS = (*m.DESIGNERS, *m.TESTERS)
N = panel.DRAWS
OFFSET = g.TOTAL


def sizes(n, f):
    if (
        type(n) is not int
        or not 2 * fine.DIRECT <= n <= 4 * fine.DIRECT
        or type(f) is not int
        or not 2 * N <= f <= 4 * N
    ):
        raise ValueError("Expected distinct parent and child drawings")
    return dict(
        requests=dict(test=N),
        trials=dict(test=N * g.G),
        decisions={k: N * len(SEATS) for k in m.CASES},
        starts=dict(settings=s.N),
        interactions=dict(fit=336),
        excluded=dict(search=6656, balance=17619),
        refinements=dict(proposed=2 * f),
        rotors=dict(geometry=n + 1),
        launches=dict(direct=2 * s.N * n),
        plans=dict(settings=len(PLANS)),
    )


def evidence(root=DIRECTORY, *, sha256=None):
    if sha256 is None:
        sha256 = joined.guide.read()["editions"].get(NAME, {}).get("manifest")
    if not joined.valid(sha256):
        raise ValueError("Need a trusted Neighbor Repairs manifest")
    db = joined.Snapshot(root, sha256=sha256)
    actual = db.counts
    n = actual.get("rotors", {}).get("geometry", 0) - 1
    f = actual.get("refinements", {}).get("proposed", 0) // 2
    if actual != sizes(n, f):
        raise ValueError("Different panel sizes")
    return db


def number(i):
    if type(i) is not int or not 0 <= i < N:
        raise ValueError("Outside the new panel")
    return OFFSET + i


def questions(db):
    """Read just one Parquet table containing the original, unedited observations."""
    for i, row in zip(range(N), joined.rows(db, "requests", "test"), strict=True):
        before = s.mask(np.asarray(row["passed"]))
        observation = s.Outcome(before, 0, "0" * 64)
        if row != history.request(number(i), row["draft"], observation):
            raise ValueError("Changed prompt, prior or observation")
        yield row


def ask(db, index=0):
    number(index)
    return next(islice(questions(db), index, index + 1))


@dataclass(frozen=True)
class Game:
    index: int
    draft: str
    measurements: tuple

    @property
    def task(self):
        return history.request(number(self.index), self.draft, self.measurements[0])

    def payoff(self):
        """Designer actions by tester choices, in the units used for self-play."""
        return g.payoffs(g.changes(self.measurements)[None])[0].astype(np.float64) / 8

    def play(self, action):
        tooth, cut = g.action(self.draft, action)
        word = g.edits(self.draft)[1 + action]
        before = self.measurements[0].passed
        now = self.measurements[1 + action].passed
        detail = assessment.reference.compare(before, now)
        keep = detail["change"] > 0
        return dict(
            id=number(self.index),
            action=action,
            draft=self.draft,
            word=word,
            tooth=tooth,
            cut=cut,
            accepted=keep,
            installed=word if keep else self.draft,
            gained_codes=np.flatnonzero(s.flags(now & ~before)).tolist(),
            lost_codes=np.flatnonzero(s.flags(before & ~now)).tolist(),
            **detail,
        )


def games(db):
    trials = iter(joined.rows(db, "trials", "test"))
    for i, request in enumerate(questions(db)):
        word = request["draft"]
        raw = history.recover(number(i), word, islice(trials, g.G))
        entry = Game(i, word, tuple(raw))
        if entry.task != request:
            raise ValueError("Mismatched original launches")
        yield entry
    if next(trials, None) is not None:
        raise ValueError("Extra alternatives")


def submit(db, actions):
    if len(actions) != N or any(type(a) is not int or a not in range(g.ACTIONS) for a in actions):
        raise ValueError("Submit exactly one replacement per new question")
    details = [job.play(a) for job, a in zip(games(db), actions, strict=True)]
    gain = sum(r["gain"] for r in details)
    return dict(
        gain=gain,
        mean=gain / N,
        raw=sum(r["change"] for r in details),
        better=sum(r["accepted"] for r in details),
        accepted_new=sum(r["added"] for r in details if r["accepted"]),
        accepted_losses=sum(r["lost"] for r in details if r["accepted"]),
        details=details,
    )


def decision(index, word, name, moves, logits):
    if name not in SEATS:
        raise ValueError("Unknown player")
    if name in m.RAW:
        m.old.raw.values(name.partition("-")[2] if "-" in name else name, [logits], 1)
    elif logits is not None:
        raise ValueError("Extra logits on an estimate or aggregate")
    tester = name in m.TESTERS
    action = moves[name][index]
    if type(action) is not int or action not in range(8 if tester else g.ACTIONS):
        raise ValueError("Out of range action")
    edited = None if tester else g.edits(word)[action + 1]
    tooth, cut = (None, None) if tester else g.action(word, action)
    return dict(
        id=number(index),
        draft=word,
        player=name,
        tester=tester,
        choice=action,
        word=edited,
        tooth=tooth,
        cut=cut,
        logits=logits,
    )


def choices(note, case):
    return {**m.choices(note["picks"], case), **note["picks"]["cases"][case]["testers"]}


def recover_scores(db, d):
    note = d["choices"]
    words = d["plan"]["drafts"]
    data = {}
    for case in m.CASES:
        ballots = iter(joined.rows(db, "decisions", case))
        moves = choices(note, case)
        raw = {k: [] for k in m.RAW}
        for i, word in enumerate(words):
            for name in SEATS:
                row = next(ballots, None)
                if row is None or row != decision(i, word, name, moves, row["logits"]):
                    raise ValueError("Missing or inconsistent player decision")
                if name in raw:
                    raw[name].append(row["logits"])
        if next(ballots, None) is not None:
            raise ValueError("Extra ballot")
        data[case] = raw
    logp = m.verify(note, words, d["development"], d["training"]["table"], data)
    return data, logp


def check(d, h):
    prior, group = d["training"], d["old"]
    trials, submitted, answers = d["initial"], d["choices"], d["measurements"]
    results = d["result"]
    refined, direct_info = d["refined"], d["direct"]
    if (
        h["rules"] != panel.PIN
        or any(
            d[k]["rules"] != h["rules"]
            for k in (
                "plan",
                "development",
                "initial",
                "choices",
                "measurements",
                "result",
                "refined",
                "direct",
            )
        )
        or any(
            d[k]["plan"] != h["plan"]
            for k in ("initial", "choices", "measurements", "result", "refined", "direct")
        )
        or (prior["plan"], prior["split"]) != (h["old"], "inputs")
        or d["development"]["drafts"] != g.stamp(group["train"])
        or trials["proposals"] is not None
        or (trials["split"], answers["split"]) != ("initial", "alternatives")
        or trials["study"] != answers["study"]
        or trials["study"] != refined["study"]
        or submitted["fit"] != h["fit"]
        or submitted["reference"] != h["reference"]
        or submitted["development"] != h["development"]
        or submitted["observed"] != h["initial"]
        or answers["proposals"] != h["choices"]
        or results["measurements"] != h["measurements"]
        or results["picks"] != h["choices"]
        or results["observed"] != h["initial"]
        or results["fit"] != h["fit"]
        or refined["choices"] != h["choices"]
        or refined["grade"] != h["result"]
        or direct_info["choices"] != h["choices"]
        or direct_info["refinement"] != h["refined"]
        or results["bootstrap"] != d["rules"]["bootstrap"]
        or any(
            d["rules"]["sources"]["reports/" + PLANS[k] + ".json"] != h[k]
            for k in ("old", "training", "reference")
        )
    ):
        raise ValueError("Different study design, observations or submissions")


def coefficients(weights):
    """Label every integer coefficient in the training feature order."""
    terms = panel.model.Prior(panel.model.LOCAL, tuple(weights)).weights
    i = 0
    for offset in (0, 1, 2):
        for tooth in range(16):
            for first in range(3):
                for second in range(3) if offset else [None]:
                    yield dict(
                        index=i,
                        tooth=tooth,
                        other=(tooth + offset) % 16 if offset else None,
                        component=first,
                        second=second,
                        weight=terms[i],
                        scale=panel.model.SCALE,
                    )
                    i += 1
    if i != len(terms):
        raise ValueError("Different local basis")


def local_rule(db):
    rows = list(joined.rows(db, "interactions", "fit"))
    weights = [r["weight"] for r in rows]
    if rows != list(coefficients(weights)):
        raise ValueError("Mislabeled interaction term")
    return weights


def exclusion(db, d):
    items = {}
    for split, count in (("search", 6656), ("balance", 17619)):
        rows = list(joined.rows(db, "excluded", split))
        words = [row["word"] for row in rows]
        if (
            len(words) != count
            or len(set(words)) != count
            or rows != [dict(index=i, word=w) for i, w in enumerate(words)]
        ):
            raise ValueError("Incomplete or reordered exclusion set")
        items[split] = words
    blocked = list(map(s.number, items["balance"]))
    if (
        blocked != sorted(blocked)
        or panel.draw(items["search"], d["old"], set(blocked)) != d["plan"]
    ):
        raise ValueError("Failed to reproduce the fresh drawings")


def primary(db, d):
    words = d["plan"]["drafts"]
    cards = list(games(db))
    initial = [[game.measurements[0]] for game in cards]
    alternatives = [list(game.measurements[1:]) for game in cards]
    if [game.draft for game in cards] != words:
        raise ValueError("Different submitted order")
    for split, doc, rows in (
        ("initial", d["initial"], initial),
        ("alternatives", d["measurements"], alternatives),
    ):
        tape = []
        for block in panel.BLOCKS:
            raw = []
            for i in panel.index(block):
                names = [words[i]] if split == "initial" else g.edits(words[i])[1:]
                raw.extend([[name, x.pack()] for name, x in zip(names, rows[i], strict=True)])
            tape.append(raw)
        count = sum(map(len, tape))
        if (
            doc["payload"] != g.stamp(tape)
            or doc["drawings"] != count
            or doc["measurements"] != count * s.N
            or doc["repeats"] != count * s.N
        ):
            raise ValueError("Changed action masks or trace identifiers")
    prompts = {k: panel.prompts(d["plan"], initial, k == "swapped") for k in m.CASES}
    if (
        d["choices"]["prompts"] != prompts
        or d["initial"]["prompts"] != {k: g.stamp(v) for k, v in prompts.items()}
        or sum(row[0].passed.bit_count() for row in initial) != d["initial"]["initial"]
    ):
        raise ValueError("Changed measurements in starting reports")
    _, logp = recover_scores(db, d)
    stats, records = assessment.evaluate(
        words, initial, alternatives, d["choices"], logp, d["development"]
    )
    if any(g.stamp(d["result"][k]) != g.stamp(value) for k, value in stats.items()) or d["result"][
        "payload"
    ] != g.stamp(records):
        raise ValueError("Different primary grading")
    return stats, records


def refinement_rows(cases, raw):
    rows = fine.read(raw, fine.unique(cases))
    index = {w: (i, case) for i, case in enumerate(cases) for w in case.values()}
    for word, values in rows.items():
        i, case = index[word]
        for step, x in zip(fine.PHASES[:2], values, strict=True):
            passed, reserve, trace = x.pack()
            yield dict(
                id=number(i),
                word=word,
                panel=step,
                passed=passed,
                reserve=reserve,
                trace=trace,
                count=x.passed.bit_count(),
                draft=word == case["draft"],
                table=word == case["table"],
                neighbors=word == case["neighbors"],
                corrected=word == case["corrected-league"],
            )


def refinements(db, cases):
    rows = list(joined.rows(db, "refinements", "proposed"))
    raw = []
    for a, b in zip(rows[::2], rows[1::2], strict=True):
        raw.append([a["word"], *[[v["passed"], v["reserve"], v["trace"]] for v in (a, b)]])
    if rows != list(refinement_rows(cases, raw)):
        raise ValueError("Mismatched repeated timestep or action")
    return raw


def contacts(db, d, cases, records):
    info = d["direct"]
    selected = direct.targets(cases, d["plan"]["drafts"])
    names = fine.unique(selected)
    drawings = info["drawings"]
    if selected != info["requests"] or info["names"] != names or sorted(drawings) != names:
        raise ValueError("Need the first four requests in order")
    pieces = history.inventory(db, drawings)
    launches_view = list(joined.rows(db, "launches", "direct"))
    ordered = launches.ungroup({"choices": dict(drawings=drawings)}, "new", launches_view)
    n = len(launches_view)
    if (
        info["payload"] != g.stamp(ordered)
        or n != info["recorded"]
        or n != info["repeated"]
        or info["steps"]
        != sum(item["result"]["steps"] for group in ordered for item in group["records"])
    ):
        raise ValueError("Missing or altered direct records")
    matrices = direct.motion.matrix(drawings, d["service"], ordered)
    if launches_view != list(launches.start_rows(ordered, matrices)):
        raise ValueError("Changed physical measurements")
    estimates = fine.read(records, fine.unique(cases))
    summary = direct.report(selected, matrices, {name: estimates[name] for name in names})
    if any(g.stamp(info[k]) != g.stamp(v) for k, v in summary.items()):
        raise ValueError("Different direct comparison")
    return dict(
        launches=n,
        atom_records=sum(len(v["atomic_numbers"]) for v in pieces.values()),
        direct=summary["results"]["both"],
    )


def replay(db):
    """Check draw order, prompts, model outputs and three grades from public tables alone."""
    d, h = joined.documents(db, PLANS)
    check(d, h)
    if local_rule(db) != d["development"]["weights"]["neighbors"]:
        raise ValueError("Different published estimator")
    exclusion(db, d)
    if list(joined.rows(db, "starts", "settings")) != [launches.key_data(i) for i in range(s.N)]:
        raise ValueError("Changed launch case ordering")
    outcome, details = primary(db, d)
    cases = fine.requested(d["plan"]["drafts"], d["choices"])
    rows = refinements(db, cases)
    actual = dict(
        **fine.summary(cases, rows), study_changes=fine.comparison(cases, rows, details["observed"])
    )
    n = len(rows) * s.N * 2
    if (
        n != d["refined"]["measurements"]
        or n != d["refined"]["repeats"]
        or fine.unique(cases) != d["refined"]["names"]
        or any(g.stamp(d["refined"][k]) != g.stamp(v) for k, v in actual.items())
    ):
        raise ValueError("Different refined comparison")
    observed = outcome["cases"]["observed"]["methods"]
    return dict(
        primary={k: observed[k]["gain"] for k in (*fine.METHODS, "best")},
        fine=actual["results"]["both"],
        **contacts(db, d, cases, rows),
    )
