"""Play and audit edits to an indexed gear with one inspection per proposed edit."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import islice

import numpy as np

from atombench import launch

from . import inspection_checks as refine
from . import tooth_launches as starts
from . import tooth_recipe

c, p, grade = refine.c, refine.p, refine.grades
g, s, dev = p.game, p.screen, c.dev
joined = starts.joined
NAME = "gear-inspections"
DIRECTORY = joined.root(NAME)
N, D, T = p.EVAL, c.D, c.T
PLANS = dict(
    rules="rules-one-inspection",
    service="rules-five-loads",
    recipe="tooth-recipe",
    learning="inspection-training",
    prompts="inspection-tokens",
    fit="inspection-fit",
    plan="inspection-drawings",
    initial="inspection-initial",
    choices="inspection-choices",
    alternatives="inspection-alternatives",
    result="one-inspection",
    fine="inspection-steps",
    direct="inspection-direct",
)


def sizes(n):
    if (
        type(n) is not int
        or n % 2
        or not 2 * (D + 1) * refine.SMALL <= n <= 4 * D * len(p.DETAIL) * refine.SMALL
    ):
        raise ValueError("Unexpected count of direct probes")
    return dict(
        rotors=dict(geometry=2),
        cuts=dict(geometry=1),
        training=dict(train=p.TRAIN),
        starts=dict(settings=T),
        questions=dict(designer=N, tester=N),
        requests=dict(test=N),
        trials=dict(test=N * (D + 1)),
        decisions={k: N * sum(map(len, c.ROSTERS.values())) for k in p.CASES},
        predictions={k: N * len(c.WIDTH) for k in p.CASES},
        refinements=dict(proposed=refine.N * (D + 1) * len(refine.PANELS)),
        launches=dict(direct=n),
        plans=dict(settings=len(PLANS)),
    )


def evidence(root=DIRECTORY, *, sha256=None):
    if sha256 is None:
        sha256 = joined.guide.read()["editions"].get(NAME, {}).get("manifest")
    if not joined.valid(sha256):
        raise ValueError("Need a trusted Gear Inspections manifest")
    db = joined.Snapshot(root, sha256=sha256)
    if db.counts != sizes(db.counts.get("launches", {}).get("direct", 0)):
        raise ValueError("Different inspection table sizes")
    return db


def geometry(db):
    (entry,) = joined.rows(db, "cuts", "geometry")
    if set(entry) != {"sha256", "content"} or entry["sha256"] != tooth_recipe.PIN:
        raise ValueError("Expected the published H16 recipe")
    return tooth_recipe.from_tables(db, tooth_recipe.parse(entry["content"].encode()))


def index(i):
    if type(i) is not int or not 0 <= i < N:
        raise ValueError("Use an inspection number from 0 through 2047")
    return i


def flags(passed, reserve):
    return p.r.flags(s.flags(passed), s.flags(reserve))


def bits(status):
    if (
        not isinstance(status, np.ndarray)
        or status.shape != (T,)
        or status.dtype != np.uint8
        or np.any(status > 2)
    ):
        raise ValueError("Expected 128 trits")
    return "".join(map(str, status.tolist()))


def state(text):
    if type(text) is not str or len(text) != T or set(text) - set("012"):
        raise ValueError("Expected 128 start readings")
    return np.frombuffer(text.encode(), dtype=np.uint8) - ord("0")


def trits(passed, reserve):
    if (
        type(passed) is not int
        or type(reserve) is not int
        or not 0 < passed < 1 << T
        or not 0 <= reserve < 1 << T
        or reserve & ~passed
    ):
        raise ValueError("Invalid original measurements")
    return "".join(str(((passed >> j) & 1) + ((reserve >> j) & 1)) for j in range(T))


def prompt(role, word, passed, reserve):
    launch.edits(word)
    bits = trits(passed, reserve)
    rows = [
        "S8 drives H16 against a 925 pN nm brake. Each H16 tooth has one equal-mass cut.",
        "Cuts 0 lower+, 1 lower-, 2 upper+, 3 upper-. The original drawing is " + word + ".",
        "Each proposal replaces one digit. Number the 48 proposals from 0 to 47 by tooth from left to right, then by new digit in increasing order, skipping the current digit.",
        "At each opening the eight starts are " + ", ".join(launch.CONDITIONS) + ".",
        "Start ID = 8 * opening + position in that list. Both begin at zero.",
        "0 failed, 1 passed with little margin, 2 passed with reserve. Original starts by opening",
        *(f"{k:02d}  {bits[8 * k : 8 * k + 8]}" for k in range(16)),
    ]
    if role == "designer":
        rows.append(
            'Choose one proposal that gains at least one new passing start and loses none. Return only {"move": j} with one integer proposal index j.'
        )
    elif role == "tester":
        rows.append(
            'For each proposal, pick one originally passing start likely to fail after that edit. You get one point for each detected failure. Return only {"checks": [...]} with exactly 48 integer start IDs in proposal order, each from 0 to 127. You may reuse a start across proposals.'
        )
    else:
        raise ValueError("Choose the designer or tester role")
    return "\n".join(rows)


def question(role, i, word, old):
    return dict(
        id=f"inspect.{role}.{index(i):04d}", prompt=prompt(role, word, old.passed, old.reserve)
    )


def questions(db, role="tester"):
    """Select just the prompts, with no counterfactual or answer columns."""
    if role not in c.ROSTERS:
        raise ValueError("Choose an inspection role")
    for i, row in zip(range(N), joined.rows(db, "questions", role), strict=True):
        if (
            set(row) != {"id", "prompt"}
            or row["id"] != f"inspect.{role}.{i:04d}"
            or not row["prompt"]
        ):
            raise ValueError("Changed question identity")
        yield row


def request(i, word, old):
    s.number(word)
    return dict(
        id=index(i),
        draft=word,
        initial=bits(flags(old.passed, old.reserve)),
        passed=old.passed.bit_count(),
    )


def observations(db):
    for i, row in zip(range(N), joined.rows(db, "requests", "test"), strict=True):
        status = state(row["initial"])
        old = s.Outcome(s.mask(status > 0), s.mask(status == 2), "0" * 64)
        if not old.passed or row != request(i, row["draft"], old):
            raise ValueError("Different observations")
        yield row


def ask(db, i=0):
    index(i)
    return next(islice(observations(db), i, i + 1))


def training(words, states):
    p.r.check(words, states, True)
    if len(words) != p.TRAIN:
        raise ValueError("Incomplete historical panel")
    strict, targets = dev.teaching(*p.r.changes(states))
    for i, (word, panel) in enumerate(zip(words, states, strict=True)):
        yield dict(
            id=i,
            source="launch" if i < g.TRAIN else "preserve",
            draft=word,
            fold=i % dev.FOLDS,
            initial=bits(panel[0]),
            after=[bits(r) for r in panel[1:]],
            strict=np.flatnonzero(strict[i]).tolist(),
            teacher=np.flatnonzero(targets[i]).tolist(),
        )


def training_data(db):
    words = []
    states = np.empty((p.TRAIN, D + 1, T), dtype=np.uint8)
    examples = list(joined.rows(db, "training", "train"))
    for i, example in zip(range(p.TRAIN), examples, strict=True):
        words.append(example["draft"])
        for target, text in zip(states[i], [example["initial"], *example["after"]], strict=True):
            target[:] = state(text)
    if any(r != q for r, q in zip(examples, training(words, states), strict=True)):
        raise ValueError("Different training folds or teacher")
    return words, states


def trial_rows(i, word, panel):
    if len(panel) != D + 1:
        raise ValueError("Need one original and all 48 edits")
    for j, (name, observed) in enumerate(zip(g.edits(word), panel, strict=True)):
        tooth, cut = g.action(word, j - 1) if j else (-1, -1)
        passed, reserve, trace = observed.pack()
        yield dict(
            id=index(i),
            action=j - 1,
            word=name,
            tooth=tooth,
            cut=cut,
            passed=passed,
            reserve=reserve,
            trace=trace,
            **p.h.p.compare(panel[0].passed, observed.passed),
        )


@dataclass(frozen=True)
class Game:
    i: int
    draft: str
    panel: tuple

    def play(self, move, check):
        if (
            type(move) is not int
            or not 0 <= move < D
            or type(check) is not int
            or not 0 <= check < T
            or not self.panel[0].passed >> check & 1
        ):
            raise ValueError("Select an edit and one originally passing start")
        before = self.panel[0].passed
        after = self.panel[move + 1].passed
        return dict(
            draft=self.draft,
            edited=g.edits(self.draft)[move + 1],
            move=move,
            check=check,
            caught=not bool((after >> check) & 1),
            **p.h.p.compare(before, after),
        )


def games(db):
    rows = iter(joined.rows(db, "trials", "test"))
    for i, obs in enumerate(observations(db)):
        draft = obs["draft"]
        data = list(islice(rows, D + 1))
        panel = tuple(s.Outcome.unpack([r["passed"], r["reserve"], r["trace"]]) for r in data)
        if data != list(trial_rows(i, draft, panel)) or request(i, draft, panel[0]) != obs:
            raise ValueError("Changed original or reordered alternative")
        yield Game(i, draft, panel)
    if next(rows, None) is not None:
        raise ValueError("Extra counterfactual")


def play(db, i, move, check):
    index(i)
    return next(islice(games(db), i, i + 1)).play(move, check)


def choices(data):
    for i in range(N):
        for role, names in c.ROSTERS.items():
            for name in names:
                values = data[role][name][i]
                moves = values.tolist() if role == "tester" else [int(values)]
                yield dict(id=i, role=role, player=name, actions=moves)


def outputs(words, groups):
    for j in c.GROUPS:
        table = c.unpack(groups[str(j)])
        start = p.group(j, False).start
        for i, w in enumerate(words[p.group(j, False)]):
            for name in c.WIDTH:
                yield dict(id=start + i, word=w, player=name, logits=table[name][i].tolist())


def readout(db, i=0, case="observed"):
    """Return the precise network inputs, before using any action-dependent priors."""
    index(i)
    if case not in p.CASES:
        raise ValueError("Use observed or shifted")
    source = i if case == "observed" else (i + 1) % N
    observations_by_id = {j: x for j, x in enumerate(observations(db)) if j in (source, i)}
    draft = observations_by_id[i]["draft"]
    rows = joined.rows(db, "predictions", case)
    start = i * len(c.WIDTH)
    raw = {}
    for name, row in zip(c.WIDTH, islice(rows, start, start + len(c.WIDTH)), strict=True):
        if (
            row["id"] != i
            or row["word"] != draft
            or row["player"] != name
            or set(row) != {"id", "word", "player", "logits"}
        ):
            raise ValueError("Changed decision inputs")
        raw[name] = np.asarray([row["logits"]], dtype=np.float32)
    c.check_scores(raw, 1)
    return dict(
        draft=draft,
        seen=observations_by_id[i]["initial"],
        model_input=observations_by_id[source]["initial"],
        logits=raw,
    )


def replay(db):
    from . import inspection_replay

    return inspection_replay.run(db)
