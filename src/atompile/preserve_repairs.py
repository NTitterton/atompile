"""Play Preserve with real test scores. Keep the original if any working start breaks."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import islice

import numpy as np

from atombench import launch

from . import one_challenge as one
from . import protected_checks as checks
from . import protected_choices as network
from . import repair_instruction as wording
from . import repair_paths as earlier

g, s, p = network.g, network.s, network.p
grade = checks.grade
previous, history, launches, joined = (
    earlier.previous,
    earlier.history,
    earlier.launches,
    earlier.joined,
)
NAME = "preserve-repairs"
DIRECTORY = joined.root(NAME)
N = p.N
OFFSET = earlier.OFFSET + earlier.N
PLANS = dict(
    rules="rules-protected-starts",
    service="rules-five-loads",
    constant="rules-one-challenge",
    language="rules-keep-every-pass",
    training="launch-training",
    development="tooth-neighbors",
    original="centered-fit",
    history="three-repairs-plan",
    learning="protected-training",
    fit="protected-fit",
    plan="protected-drawings",
    initial="protected-initial",
    choices="protected-choices",
    alternatives="protected-alternatives",
    result="protected-starts",
    fine="protected-steps",
    direct="protected-direct",
    fixed_fit="one-challenge-fit",
    fixed="one-challenge-choices",
    challenge="one-challenge",
    explicit="keep-every-pass",
    rewritten="keep-every-pass-result",
)
SCORES = tuple(network.order.SCORES)
FIXED = ("base", *map(str, one.SEEDS))
CASES = (*network.CASES, "explicit", "fixed")
LABELS = (*p.MODES, "explicit", "fixed")


def sizes(n, f):
    if (
        type(n) is not int
        or not 2 * len(p.DIRECT) <= n <= (1 + len(p.RECHECK)) * len(p.DIRECT)
        or type(f) is not int
        or not 2 * N <= f <= (1 + len(p.RECHECK)) * N
    ):
        raise ValueError("Unexpected refinement count")
    return dict(
        questions=dict(test=N),
        requests=dict(test=N),
        trials=dict(test=N * g.G),
        decisions={
            **{k: N * len(p.METHODS) for k in p.MODES},
            "explicit": N * len(p.PLAYERS),
            "fixed": N,
        },
        predictions={k: N * len(FIXED if k == "fixed" else SCORES) for k in CASES},
        starts=dict(settings=s.N),
        training=dict(train=p.TRAIN),
        transitions=dict(fit=256),
        interactions=dict(fit=336),
        excluded=dict(rotations=network.panel.PREVIOUS, balance=network.panel.REMOVED),
        refinements=dict(proposed=f * 2),
        rotors=dict(geometry=n + 1),
        launches=dict(direct=256 * n),
        plans=dict(settings=len(PLANS)),
    )


def evidence(root=DIRECTORY, *, sha256=None):
    if sha256 is None:
        sha256 = joined.guide.read()["editions"].get(NAME, {}).get("manifest")
    if not joined.valid(sha256):
        raise ValueError("Need a verified Preserve Repairs manifest")
    db = joined.Snapshot(root, sha256=sha256)
    actual = db.counts
    n = actual.get("rotors", {}).get("geometry", 0) - 1
    f = actual.get("refinements", {}).get("proposed", 0) // 2
    if actual != sizes(n, f):
        raise ValueError("Unexpected Preserve panel sizes")
    return db


def number(i):
    if type(i) is not int or not 0 <= i < N:
        raise ValueError("Outside the Preserve panel")
    return OFFSET + i


def question(i, word, before):
    """The public benchmark instruction differs from both model prompts."""
    number(i)
    task = launch.instruction(word, before.passed)
    for old, new in (
        (
            "Keep the change only for more passing starts.",
            "Keep every pass and fix a failed start.",
        ),
        (
            "Pick one edit to maximize total passes.",
            "Pick one edit. You win only if at least one 0 becomes a 1 and no 1 becomes a 0.",
        ),
    ):
        if task.count(old) != 1:
            raise ValueError("Changed base instruction")
        task = task.replace(old, new)
    return dict(id=f"preserve.{i:04d}", prompt=task)


def questions(db):
    """A standalone table for a blind attempt. Exposes neither alternatives nor answers."""
    for i, item in zip(range(N), joined.rows(db, "questions", "test"), strict=True):
        if set(item) != {"id", "prompt"} or item["id"] != f"preserve.{i:04d}" or not item["prompt"]:
            raise ValueError("Invalid question or order")
        yield item


def request(i, word, before):
    raw = history.request(number(i), word, before)
    return dict(**raw, explicit=wording.revise(raw["prompt"]))


def observations(db):
    for i, row in zip(range(N), joined.rows(db, "requests", "test"), strict=True):
        before = s.Outcome(s.mask(np.asarray(row["passed"])), 0, "0" * 64)
        if row != request(i, row["draft"], before):
            raise ValueError("Different original or explicit prompt")
        yield row


def ask(db, index=0):
    number(index)
    return next(islice(questions(db), index, index + 1))


def trials(index, word, measurements):
    """Outcome records. The unchanged drawing has action, tooth and cut set to −1."""
    if len(measurements) != g.G:
        raise ValueError("Incomplete replacement panel")
    for j, (candidate, outcome) in enumerate(zip(g.edits(word), measurements, strict=True)):
        passed, reserve, trace = outcome.pack()
        tooth, cut = g.action(word, j - 1) if j else (-1, -1)
        yield dict(
            id=number(index),
            action=j - 1,
            word=candidate,
            tooth=tooth,
            cut=cut,
            passed=passed,
            reserve=reserve,
            trace=trace,
            **p.compare(measurements[0].passed, outcome.passed),
        )


@dataclass(frozen=True)
class Game:
    index: int
    draft: str
    measurements: tuple

    def __post_init__(self):
        number(self.index)
        s.number(self.draft)
        if len(self.measurements) != g.G or any(
            not isinstance(v, s.Outcome) for v in self.measurements
        ):
            raise ValueError("Need the original and 48 replacements")

    @property
    def task(self):
        return question(self.index, self.draft, self.measurements[0])

    def payoff(self):
        """48 designer actions by 8 test conditions. A strict win pays one against every tester."""
        masks = np.stack([s.flags(x.passed) for x in self.measurements])
        return p.labels(masks[None])[1][0].astype(np.float64) / 8

    def play(self, action):
        tooth, cut = g.action(self.draft, action)
        word = g.edits(self.draft)[1 + action]
        before, after = self.measurements[0].passed, self.measurements[1 + action].passed
        record = p.compare(before, after)
        keep = bool(record["wins"])
        return dict(
            id=number(self.index),
            question=f"preserve.{self.index:04d}",
            draft=self.draft,
            action=action,
            tooth=tooth,
            cut=cut,
            word=word,
            accepted=keep,
            installed=word if keep else self.draft,
            gained_codes=np.flatnonzero(s.flags(after & ~before)).tolist(),
            lost_codes=np.flatnonzero(s.flags(before & ~after)).tolist(),
            **record,
        )


def games(db):
    attempts = iter(joined.rows(db, "trials", "test"))
    for i, (q, obs) in enumerate(zip(questions(db), observations(db), strict=True)):
        data = list(islice(attempts, g.G))
        results = tuple(s.Outcome.unpack([r["passed"], r["reserve"], r["trace"]]) for r in data)
        word = obs["draft"]
        game = Game(i, word, results)
        if (
            data != list(trials(i, word, results))
            or q != game.task
            or obs != request(i, word, results[0])
        ):
            raise ValueError("Unexpected drawing, outcome or changed start")
        yield game
    if next(attempts, None) is not None:
        raise ValueError("Unexpected extra alternatives")


def submit(db, actions):
    if (
        not isinstance(actions, (list, tuple))
        or len(actions) != N
        or any(type(k) is not int or k not in range(g.ACTIONS) for k in actions)
    ):
        raise ValueError("Submit one legal action per draft")
    results = [trial.play(k) for trial, k in zip(games(db), actions, strict=True)]
    return dict(summary=grade.summary(results), details=results)


def training_rows(words, boards, details):
    """An entire one-tooth neighborhood stays together. No test measurements."""
    if len(words) != p.TRAIN or boards.shape != (p.TRAIN, g.G, s.N):
        raise ValueError("Require all 512 fit groups")
    for i, (word, rows) in enumerate(zip(words, boards, strict=True)):
        choices = details["scores"]
        yield dict(
            index=i,
            fold=i % p.model.FOLDS,
            draft=word,
            masks=[f"{s.mask(x):032x}" for x in rows],
            neighbors=choices["neighbors"][i],
            prior=choices["prior"][i],
            teacher=details["teacher"][i],
            reward=details["reward"][i],
        )


def transitions(stats):
    values = stats.pack()
    for i in range(256):
        yield dict(
            index=i,
            tooth=i // 16,
            source=i // 4 % 4,
            target=i % 4,
            **{k: v[i] for k, v in values.items()},
        )


def transition_table(db):
    rows = list(joined.rows(db, "transitions", "fit"))
    counts = {
        k: [row[k] for row in rows] for k in ("count", "successes", "passes", "lost", "gains")
    }
    data = p.Statistics.unpack(counts)
    if rows != list(transitions(data)):
        raise ValueError("Changed transition key or count")
    return data


def fit(db, d):
    """Recompute the transitions, withheld-fold prior and all 196,608 payoffs."""
    rows = list(joined.rows(db, "training", "train"))
    words = [row["draft"] for row in rows]
    if len(rows) != p.TRAIN or g.stamp(words) != d["learning"]["drafts"]:
        raise ValueError("Changed training inputs")
    boards = np.stack([np.stack([s.flags(int(x, 16)) for x in row["masks"]]) for row in rows])
    estimates = p.tabulate(words, boards)
    weights = previous.local_rule(db)
    if (
        weights != d["development"]["weights"]["neighbors"]
        or estimates.pack() != transition_table(db).pack()
    ):
        raise ValueError("Changed deployment priors")
    geometry = np.asarray([r["neighbors"] for r in rows], dtype=np.int64)
    scores = p.out_of_fold(words, boards, geometry)
    gain, loss = p.matrix(boards)
    net = gain.sum(2) - loss.sum(2)
    actions = {"table": p.model.table(words, net), **{k: v.argmax(1) for k, v in scores.items()}}
    soft, raw = p.labels(boards)
    details = dict(
        scores={k: v.tolist() for k, v in scores.items()},
        actions={k: v.tolist() for k, v in actions.items()},
        estimates=estimates.pack(),
        teacher=soft.tolist(),
        reward=raw.tolist(),
    )
    if (
        list(training_rows(words, boards, details)) != rows
        or g.stamp(details) != d["learning"]["payload"]
        or g.stamp(details["scores"]["prior"]) != d["fit"]["prior"]
        or g.stamp(details["teacher"]) != d["fit"]["teacher"]
        or g.stamp(details["reward"]) != d["fit"]["payoff"]
    ):
        raise ValueError("Training labels or scores changed")
    return estimates, p.model.Prior(p.model.LOCAL, tuple(weights))


def validate(d, h):
    """Bind the three experiments to identical test observations and measurements."""
    if set(d) != set(PLANS) or set(h) != set(PLANS):
        raise ValueError("Missing Preserve study files")
    bound = d["rules"]["sources"]
    if (
        h["rules"] != p.PIN
        or h["constant"] != one.PIN
        or h["language"] != wording.PIN
        or any(
            bound[f"reports/{PLANS[k]}.json"] != h[k]
            for k in ("history", "training", "development", "original")
        )
    ):
        raise ValueError("Changed shared protocol or earlier drawings")
    links = {
        "plan": dict(rules="rules", study="history"),
        "learning": dict(study="rules", training="training"),
        "fit": dict(study="rules", development="learning", previous_fit="original"),
        "initial": dict(rules="rules", plan="plan"),
        "choices": dict(
            rules="rules",
            plan="plan",
            training="learning",
            observed="initial",
            fit="fit",
            reference="original",
        ),
        "alternatives": dict(rules="rules", plan="plan", proposals="choices"),
        "result": dict(
            study="rules",
            plan="plan",
            observed="initial",
            fit="fit",
            picks="choices",
            alternatives_report="alternatives",
            training="learning",
        ),
        "fixed_fit": dict(study="constant", original="fit"),
        "fixed": dict(
            study="constant", plan="plan", observed="initial", primary="choices", fit="fixed_fit"
        ),
        "challenge": dict(study="constant", primary="result", observed="initial", fixed="fixed"),
        "explicit": dict(rules="language", observed="initial", plan="plan", fit="fit"),
        "rewritten": dict(
            rules="language", grade="result", original="choices", explicit="explicit"
        ),
        "fine": dict(study="rules", plan="plan", picks="choices", score="result"),
        "direct": dict(
            study="rules", plan="plan", picks="choices", score="result", refinement="fine"
        ),
    }
    if any(d[k][a] != h[b] for k, pairs in links.items() for a, b in pairs.items()):
        raise ValueError("Different rules, inputs, players or grades")
    if (
        d["initial"]["proposals"] is not None
        or d["initial"]["study"] != d["alternatives"]["study"]
        or d["choices"]["transition_data"] != d["learning"]["payload"]
        or d["choices"]["prompts"] != d["initial"]["prompts"]
        or d["choices"]["prompts"]["observed"] != d["explicit"]["earlier"]
        or d["choices"]["priors"]["observed"] != d["explicit"]["prior"]
        or (d["initial"]["split"], d["alternatives"]["split"]) != ("initial", "alternatives")
    ):
        raise ValueError("Changed prompt or statistical baseline")


def decisions(case, d):
    if case in p.MODES:
        return d["choices"]["actions"][case]
    if case == "explicit":
        return d["explicit"]["actions"]
    if case == "fixed":
        return {"fixed": d["fixed"]["choices"]}
    raise ValueError("Unknown decision set")


def selections(case, d):
    methods = decisions(case, d)
    names = p.METHODS if case in p.MODES else p.PLAYERS if case == "explicit" else ("fixed",)
    if set(methods) != set(names) or any(len(v) != N for v in methods.values()):
        raise ValueError("Missing method or proposal")
    for i, w in enumerate(d["plan"]["drafts"]):
        words = g.edits(w)
        for k in names:
            action = methods[k][i]
            tooth, cut = g.action(w, action)
            yield dict(
                id=number(i), player=k, choice=action, tooth=tooth, cut=cut, word=words[action + 1]
            )


def prediction(case, i, w, name, values):
    number(i)
    if case not in CASES or name not in (FIXED if case == "fixed" else SCORES):
        raise ValueError("Unexpected score panel")
    s.number(w)
    return dict(id=number(i), word=w, player=name, logits=values)


def activation_rows(case, words, raw):
    if case not in CASES or len(words) != N:
        raise ValueError("Unexpected score table")
    names = FIXED if case == "fixed" else SCORES
    for j in range(network.CHUNKS):
        sl = network.window(j)
        key = network.key("shifted" if case == "shifted" else "observed", j)
        group = raw[key]
        values = group if case == "fixed" else network.unpack(group)
        if set(values) != set(names):
            raise ValueError("Missing model scores")
        for i in range(sl.start, sl.stop):
            for name in names:
                yield prediction(
                    case,
                    i,
                    words[i],
                    name,
                    values[name][i - sl.start]
                    if case == "fixed"
                    else values[name][i - sl.start].tolist(),
                )


def readout(db, index=0, case="observed"):
    """Return one prompt and each model’s exact decision scores at this position."""
    number(index)
    if case not in CASES:
        raise ValueError("Expected observed, shifted, explicit or fixed")
    obs = next(islice(observations(db), index, index + 1))
    text = obs["prompt"]
    if case == "explicit":
        text = obs["explicit"]
    if case == "shifted":
        other = (index + 1) % N
        alternate = next(islice(observations(db), other, other + 1))
        dummy = s.Outcome(s.mask(np.asarray(alternate["passed"])), 0, "0" * 64)
        text = g.prompt(obs["draft"], dummy)
    names = FIXED if case == "fixed" else SCORES
    stream = joined.rows(db, "predictions", case)
    start = index * len(names)
    output = {}
    for k, row in zip(names, islice(stream, start, start + len(names)), strict=True):
        values = row["logits"]
        if row != prediction(case, index, obs["draft"], k, values):
            raise ValueError("Changed readout identity")
        width = (
            network.m.old.raw.width("base" if k == "base" else "league-" + k)
            if case == "fixed"
            else network.dims(k)
        )
        if len(values) != width or not np.isfinite(np.asarray(values, dtype=float)).all():
            raise ValueError("Invalid scores")
        output[k] = values
    return dict(prompt=text, logits=output)


def replay(db):
    """Independently recover and grade the public records without a GPU."""
    from . import preserve_replay

    return preserve_replay.run(db)
