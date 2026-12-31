"""Play recorded three-attempt repair paths and verify every launch, logit and choice."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import islice

import numpy as np

from . import neighbor_games as previous
from . import repair_checks as checks
from . import repair_order as order

joined, history, launches = previous.joined, previous.history, previous.launches
score, x = checks.score, order.series
s, g = x.s, x.g
NAME = "repair-paths"
DIRECTORY = joined.root(NAME)
N = x.N
OFFSET = previous.OFFSET + previous.N
PLANS = dict(
    rules="rules-three-repairs",
    service="rules-five-loads",
    training="launch-training",
    development="tooth-neighbors",
    original="neighbor-fit",
    fit="centered-fit",
    plan="three-repairs-plan",
    **{f"starts{j}": f"three-repairs-starts-{j}" for j in x.STAGES},
    **{f"moves{j}": f"three-repairs-choices-{j}" for j in x.ROUNDS},
    result="three-repairs",
    fine="three-repairs-steps",
    direct="three-repairs-direct",
)
TRIALS = 1534
ROUND = {1: "first", 2: "second", 3: "third"}
NEW = {1: 128, 2: 132, 3: 131}
INPUTS = sum(NEW.values())


def sizes(n):
    if type(n) is not int or not 2 <= n <= 10:
        raise ValueError("Expected the first draft and at most nine competing edits")
    return dict(
        requests=dict(test=N),
        attempts=dict(test=N * len(x.POLICIES) * len(x.ROUNDS)),
        outcomes=dict(screen=TRIALS),
        refinements=dict(proposed=2 * TRIALS),
        predictions={ROUND[j]: NEW[j] * len(order.SCORES) for j in x.ROUNDS},
        openings={ROUND[j]: N * len(x.MODEL) for j in x.ROUNDS},
        interactions=dict(fit=336),
        excluded=dict(rotations=69239, balance=17619),
        starts=dict(settings=s.N),
        rotors=dict(geometry=n + 1),
        launches=dict(direct=256 * n),
        plans=dict(settings=len(PLANS)),
    )


def evidence(root=DIRECTORY, *, sha256=None):
    if sha256 is None:
        sha256 = joined.guide.read()["editions"].get(NAME, {}).get("manifest")
    if not joined.valid(sha256):
        raise ValueError("Need a verified Repair Paths manifest")
    db = joined.Snapshot(root, sha256=sha256)
    if db.counts != sizes(db.counts.get("rotors", {}).get("geometry", 0) - 1):
        raise ValueError("Changed subjects or moves")
    return db


def number(index):
    if type(index) is not int or not 0 <= index < N:
        raise ValueError("Invalid initial index")
    return index + OFFSET


def questions(db):
    """Read only the starting observations. This table contains no alternative outcomes."""
    for j, row in zip(range(N), joined.rows(db, "requests", "test"), strict=True):
        before = s.Outcome(s.mask(np.asarray(row["passed"])), 0, "0" * 64)
        if row != history.request(number(j), row["draft"], before):
            raise ValueError("Changed original observation")
        yield row


def ask(db, index=0):
    number(index)
    return next(islice(questions(db), index, index + 1))


def outcome(turn, word, record):
    if type(turn) is not int or turn not in x.STAGES:
        raise ValueError("Unexpected new observation")
    s.number(word)
    val = s.Outcome.unpack(record)
    passed, reserve, trace = val.pack()
    return dict(
        turn=turn,
        word=word,
        passed=passed,
        reserve=reserve,
        trace=trace,
        starts=val.passed.bit_count(),
    )


def unpack(row):
    tape = [row["passed"], row["reserve"], row["trace"]]
    if outcome(row["turn"], row["word"], tape) != row:
        raise ValueError("Changed screen row")
    return s.Outcome.unpack(tape)


def screen(db):
    result = {}
    for row in joined.rows(db, "outcomes", "screen"):
        if row["word"] in result:
            raise ValueError("Duplicate measured drawing")
        result[row["word"]] = unpack(row)
    if len(result) != TRIALS:
        raise ValueError("Missing proposed drawing")
    return result


def action_row(i, policy, turn, draft, move, seen):
    if policy not in x.POLICIES or type(turn) is not int or turn not in x.ROUNDS:
        raise ValueError("Unknown proposal")
    w = move["parent"]
    before = seen[w]
    after = seen[move["target"]]
    j = move["action"]
    tooth, cut = g.action(w, j)
    return dict(
        id=number(i),
        policy=policy,
        turn=turn,
        draft=draft,
        prompt=g.prompt(w, before),
        tooth=tooth,
        cut=cut,
        parent_passed=before.pack()[0],
        target_passed=after.pack()[0],
        **move,
    )


def positions(d):
    result = {}
    for turn in x.ROUNDS:
        words = d[f"moves{turn}"]["words"]
        if (
            words != sorted(set(words))
            or len(words) != NEW[turn]
            or any(w in result for w in words)
        ):
            raise ValueError("Wrong set or order of model inputs")
        for j, word in enumerate(words):
            result[word] = (turn, j)
    return result


def opening_rows(turn, drafts, paths, seen, locations):
    for i, draft in enumerate(drafts):
        for k in x.MODEL:
            proposal = paths[k][i][turn - 1]
            current = proposal["parent"]
            source, offset = locations[current]
            if source > turn:
                raise ValueError("No prediction yet for this turn")
            yield dict(
                id=number(i),
                draft=draft,
                turn=turn,
                policy=k,
                current=current,
                eligible=proposal["eligible"],
                prompt=g.prompt(current, seen[current]),
                passed=seen[current].pack()[0],
                source=source,
                offset=offset,
            )


def before(db, index=0, turn=1, policy="league"):
    """Read only the observations at the start of this turn, before the next proposal."""
    if type(turn) is not int or turn not in x.ROUNDS or policy not in x.MODEL:
        raise ValueError("Choose a learned path and turn 1 to 3")
    key = number(index)
    offset = index * len(x.MODEL) + x.MODEL.index(policy)
    it = joined.rows(db, "openings", ROUND[turn])
    row = next(islice(it, offset, offset + 1), None)
    if row is None:
        raise ValueError("Missing path input")
    s.number(row["draft"])
    ref = row["source"]
    mask = row["eligible"]
    data = s.Outcome.unpack([row["passed"], "0" * 32, "a" * 64])
    if (
        (row["id"], row["turn"], row["policy"]) != (key, turn, policy)
        or turn == 1
        and row["draft"] != row["current"]
        or type(ref) is not int
        or not 1 <= ref <= turn
        or type(row["offset"]) is not int
        or not 0 <= row["offset"] < NEW[ref]
        or type(mask) is not str
        or len(mask) != 12
        or set(mask) - set("0123456789abcdef")
        or not int(mask, 16)
        or row["prompt"] != g.prompt(row["current"], data)
    ):
        raise ValueError("Mismatched decision input")
    return row


def readout(db, observation):
    """Only read the batch in which the model first saw this drawing."""
    source, offset = observation["source"], observation["offset"]
    start = offset * len(order.SCORES)
    stream = iter(
        islice(joined.rows(db, "predictions", ROUND[source]), start, start + len(order.SCORES))
    )
    data = recover(stream, source, [observation["current"]])
    order.extract(data, 1)
    return {k: v[0] for k, v in data.items()}


def attempt_rows(drafts, paths, seen):
    for i, draft in enumerate(drafts):
        for k in x.POLICIES:
            for j, move in zip(x.ROUNDS, paths[k][i], strict=True):
                yield action_row(i, k, j, draft, move, seen)


@dataclass(frozen=True)
class Path:
    """A single observed trajectory. Each call returns a fresh copy of its current row."""

    draft: str
    policy: str
    moves: tuple
    observations: dict

    def __post_init__(self):
        if self.policy not in x.POLICIES or len(self.moves) != 3:
            raise ValueError("Need one complete three-turn policy")
        route = x.Route(self.draft, self.draft)
        for j, move in enumerate(self.moves, 1):
            u = move["target"]
            if (
                move["turn"] != j
                or move["draft"] != self.draft
                or move["policy"] != self.policy
                or u is None
                or move["parent"] != route.current
                or move["prompt"] != g.prompt(route.current, self.observations[route.current])
                or (move["tooth"], move["cut"]) != g.action(route.current, move["action"])
                or move["parent_passed"] != self.observations[route.current].pack()[0]
                or move["target_passed"] != self.observations[u].pack()[0]
            ):
                raise ValueError("Wrong group, trajectory or held drawing")
            route, result = route.apply(move, self.observations)
            if move["installed"] != route.current or any(
                type(move[k]) is not type(v) or move[k] != v for k, v in result.items()
            ):
                raise ValueError("Inconsistent installation decision")

    def before(self, turn):
        """Only describe the installed drawing and unavailable moves."""
        if type(turn) is not int or turn not in x.ROUNDS:
            raise ValueError("Use turns 1 to 3")
        row = self.moves[turn - 1]
        return dict(
            draft=self.draft,
            current=row["parent"],
            turn=turn,
            prompt=row["prompt"],
            passed=row["parent_passed"],
            eligible=row["eligible"],
        )

    def step(self, turn):
        self.before(turn)
        return dict(self.moves[turn - 1])

    @property
    def gain(self):
        return self.moves[-1]["starts"] - self.observations[self.draft].passed.bit_count()


def follow(db, index=0, policy="league"):
    """Read one path using only the first reports, attempts and coarse launch masks."""
    number(index)
    if policy not in x.POLICIES:
        raise ValueError("Unknown policy")
    start = ask(db, index)
    selected = [
        row
        for row in joined.rows(db, "attempts", "test")
        if row["id"] == number(index) and row["policy"] == policy
    ]
    return Path(start["draft"], policy, tuple(selected), screen(db))


def validate(d, h):
    bound = d["rules"]["sources"]
    if (
        h["rules"] != x.PIN
        or d["plan"]["rules"] != x.PIN
        or any(
            bound[f"reports/{PLANS[k]}.json"] != h[k]
            for k in ("training", "development", "original")
        )
        or d["fit"]["previous_fit"] != h["original"]
        or d["fit"]["development"] != h["development"]
        or d["result"]["observations"] != [h[f"starts{j}"] for j in x.STAGES]
        or d["result"]["choices"] != [h[f"moves{j}"] for j in x.ROUNDS]
        or any(
            d[k]["study"] != x.PIN
            for k in (
                "fit",
                "result",
                "fine",
                "direct",
                *(f"starts{j}" for j in x.STAGES),
                *(f"moves{j}" for j in x.ROUNDS),
            )
        )
        or any(
            d[k]["plan"] != h["plan"]
            for k in (
                "result",
                "fine",
                "direct",
                *(f"starts{j}" for j in x.STAGES),
                *(f"moves{j}" for j in x.ROUNDS),
            )
        )
        or any(d[k]["fit"] != h["fit"] for k in ("result", *(f"moves{j}" for j in x.ROUNDS)))
        or any(d[k]["score"] != h["result"] for k in ("fine", "direct"))
        or d["direct"]["refinement"] != h["fine"]
    ):
        raise ValueError("Changed question, proposals or repeated measurement files")


def excluded(db, plan):
    items = {}
    for split, count in sizes(2)["excluded"].items():
        rows = list(joined.rows(db, "excluded", split))
        words = [row["word"] for row in rows]
        if (
            len(rows) != count
            or len(set(words)) != count
            or rows != [dict(index=i, word=w) for i, w in enumerate(words)]
        ):
            raise ValueError("Missing or reordered exclusions")
        items[split] = words
    balance = list(map(s.number, items["balance"]))
    rotations = items["rotations"]
    if (
        balance != sorted(balance)
        or rotations != sorted(rotations)
        or any(x.previous.cycle(w) != w for w in rotations)
    ):
        raise ValueError("Expected ordered exclusions and canonical rotations")
    blocked = x.Exclusions(frozenset(rotations), frozenset(balance))
    if x.draw(blocked) != plan:
        raise ValueError("Different initial drawing sample")
    return blocked


def prediction(turn, word, name, raw):
    if type(turn) is not int or turn not in x.ROUNDS or name not in order.SCORES:
        raise ValueError("Unregistered prediction")
    s.number(word)
    return dict(turn=turn, word=word, player=name, logits=raw)


def prediction_rows(turn, words, data):
    order.extract(data, len(words))
    for i, w in enumerate(words):
        for name in order.SCORES:
            yield prediction(turn, w, name, data[name][i])


def recover(stream, turn, words):
    data = {k: [] for k in order.SCORES}
    for w in words:
        for name in order.SCORES:
            item = next(stream, None)
            if item is None or item != prediction(turn, w, name, item["logits"]):
                raise ValueError("Incomplete, reordered or reassigned prediction")
            data[name].append(item["logits"])
    return data


def scored(turn, d, h, words, seen, data, rule):
    note = d[f"moves{turn}"]
    link = h[f"starts{turn - 1}"]
    texts = order.inputs(words, seen)
    ranks, stats = order.decode(words, rule, data)
    runs = note["runs"]
    manifest = dict(
        attempt=turn,
        observed=link,
        fit=h["fit"],
        plan=h["plan"],
        previous_fit=h["original"],
        study=x.PIN,
        actual=len(words),
        padded=len(order.padded(texts)),
        prompts=g.stamp(texts),
        words=words,
        policy=d["result"]["decoding"],
        reader=d["result"]["simulation"],
        environment=d["plan"]["process"],
    )
    if (
        any(v[k] != y for v in (note, *runs) for k, y in manifest.items())
        or note["payload"] != g.stamp(data)
        or note["stats"] != stats
        or len(runs) != 2
        or any(run["raw"] != note["payload"] for run in runs)
        or runs[0]["source"] != runs[1]["source"]
        or runs[0]["prefix"]["sha256"] != runs[1]["prefix"]["sha256"]
        or runs[0]["prefix"]["plan"] != runs[1]["prefix"]["plan"]
        or runs[0]["prefix"]["plan"]["prompts"] != g.stamp(order.padded(texts))
        or runs[0]["prefix"]["plan"]["words"] != g.stamp(words)
        or runs[0]["prefix"]["plan"]["observed"] != link
    ):
        raise ValueError("Predictions inconsistent with the observed drafts")
    return ranks


def register(db, d, h, blocked):
    """Advance only once after each assignment, just as when the observations were sealed."""
    drafts = d["plan"]["drafts"]
    paths = x.new_paths(drafts)
    table = d["training"]["table"]
    rule = x.model.Prior(x.model.LOCAL, tuple(d["development"]["weights"]["neighbors"]))
    if previous.local_rule(db) != d["development"]["weights"]["neighbors"]:
        raise ValueError("Different prior coefficients")
    locations = positions(d)
    measurements = iter(joined.rows(db, "outcomes", "screen"))
    ranked, seen, reports = {}, {}, []
    for turn in x.STAGES:
        if turn:
            prompt_words = x.queries(paths, ranked)
            predictions = iter(joined.rows(db, "predictions", ROUND[turn]))
            scores = recover(predictions, turn, prompt_words)
            if next(predictions, None) is not None:
                raise ValueError("Unused model predictions")
            ranked.update(scored(turn, d, h, prompt_words, seen, scores, rule))
            decisions = x.propose(paths, blocked, ranked, turn, rule, table)
            names = x.needed(decisions, seen)
            note = d[f"moves{turn}"]
            if g.stamp(decisions) != g.stamp(note["choices"]) or names != note["new"]:
                raise ValueError("Attempts differ from the saved ballots")
            link = h[f"moves{turn}"]
        else:
            names = sorted(drafts)
            link = h["plan"]
        batch = []
        for name in names:
            item = next(measurements, None)
            if item is None or (item["word"], item["turn"]) != (name, turn) or name in seen:
                raise ValueError("Missing, shifted or extra measurement")
            batch.append([name, unpack(item).pack()])
        seen.update(x.readings(names, batch))
        if turn:
            paths, events = x.advance(paths, decisions, seen)
            reports.append(events)
        info = d[f"starts{turn}"]
        if (
            info["from_submission"] != link
            or info["words"] != g.stamp(names)
            or info["payload"] != g.stamp(batch)
            or info["turn"] != turn
            or info["drawings"] != len(names)
            or info["cumulative_drawings"] != len(seen)
            or info["trials"] != len(names) * s.N
            or info["repeated"] != len(names) * s.N
            or info["reader"] != d["result"]["simulation"]
            or info["solver"] != d["starts0"]["solver"]
            or info["installed"]
            != {k: g.stamp([r.current for r in group]) for k, group in paths.items()}
            or info["decisions"] != (g.stamp(reports[-1]) if turn else None)
        ):
            raise ValueError("Wrong observation or installation record")
    if next(measurements, None) is not None or len(ranked) != INPUTS or len(seen) != TRIALS:
        raise ValueError("Excess or missing public evidence")
    routes = {k: [[stage[k][i] for stage in reports] for i in range(N)] for k in x.POLICIES}
    if (
        list(questions(db))
        != [history.request(number(i), w, seen[w]) for i, w in enumerate(drafts)]
        or list(joined.rows(db, "attempts", "test")) != list(attempt_rows(drafts, routes, seen))
        or d["result"]["payload"] != g.stamp(dict(drafts=drafts, paths=routes))
    ):
        raise ValueError("Inconsistent public trajectories")
    for turn in x.ROUNDS:
        if list(joined.rows(db, "openings", ROUND[turn])) != list(
            opening_rows(turn, drafts, routes, seen, locations)
        ):
            raise ValueError("Inconsistent observation before a proposal")
    masks = {w: seen[w].passed for w in sorted(seen)}
    result, _ = score.panel(drafts, routes, masks, masks)
    if any(g.stamp(d["result"][k]) != g.stamp(v) for k, v in result.items()):
        raise ValueError("Changed round results")
    return drafts, routes, masks


def refinement_rows(records):
    for word, values in records.items():
        for panel, item in zip(checks.PHASES, values, strict=True):
            passed, reserve, trace = item.pack()
            yield dict(
                word=word,
                panel=panel,
                passed=passed,
                reserve=reserve,
                trace=trace,
                starts=item.passed.bit_count(),
            )


def refinement(db, d, cases):
    rows = list(joined.rows(db, "refinements", "proposed"))
    names = sorted(cases[2])
    raw = [
        [a["word"], *[[row[k] for k in ("passed", "reserve", "trace")] for row in (a, b)]]
        for a, b in zip(rows[::2], rows[1::2], strict=True)
    ]
    values = previous.fine.read(raw, names)
    if rows != list(refinement_rows(values)):
        raise ValueError("Reordered fine steps or inconsistent start counts")
    panel = checks.compare(cases, checks.predicted(values, names))
    doc = d["fine"]
    if (
        doc["names"] != names
        or doc["recorded"] != len(raw) * s.N * 2
        or doc["repeated"] != doc["recorded"]
        or doc["payload"] != g.stamp(raw)
        or any(g.stamp(doc[k]) != g.stamp(v) for k, v in panel.items())
    ):
        raise ValueError("Changed refinement")
    return values


def subset(cases):
    drafts, routes, masks = cases
    scope = {k: routes[k][:1] for k in x.REPLAY}
    names = sorted({drafts[0]} | {row["target"] for group in scope.values() for row in group[0]})
    return drafts[:1], scope, {w: masks[w] for w in names}


def contacts(db, d, small, values):
    names = sorted(small[2])
    doc = d["direct"]
    drawings = doc["drawings"]
    if doc["names"] != names or sorted(drawings) != names:
        raise ValueError("Wrong direct design set")
    pieces = history.inventory(db, drawings)
    rows = list(joined.rows(db, "launches", "direct"))
    blocks = launches.ungroup({"choices": dict(drawings=drawings)}, "new", rows)
    if (
        doc["payload"] != g.stamp(blocks)
        or doc["recorded"] != len(rows)
        or doc["repeated"] != len(rows)
        or doc["steps"]
        != sum(run["result"]["steps"] for group in blocks for run in group["records"])
    ):
        raise ValueError("Inconsistent direct launch evidence")
    matrices = checks.direct.motion.matrix(drawings, d["service"], blocks)
    summary = checks.measured(small, matrices, {k: values[k] for k in names})
    if rows != list(launches.start_rows(blocks, matrices)) or any(
        g.stamp(doc[k]) != g.stamp(value) for k, value in summary.items()
    ):
        raise ValueError("Changed contact comparison")
    return dict(
        launches=len(rows),
        atom_records=sum(len(v["atomic_numbers"]) for v in pieces.values()),
        direct=gains(summary["actual"]["results"]["both"]),
    )


def gains(panel):
    return {
        k: item["starts"] - panel["initial"] for k, item in panel["rounds"][-1]["policies"].items()
    }


def replay(db):
    """Rebuild all proposals, grade all paths and recover the three direct replays on gear zero."""
    d, h = joined.documents(db, PLANS)
    validate(d, h)
    if list(joined.rows(db, "starts", "settings")) != [launches.key_data(i) for i in range(s.N)]:
        raise ValueError("Changed launch order")
    cases = register(db, d, h, excluded(db, d["plan"]))
    values = refinement(db, d, cases)
    return dict(
        primary=gains(d["result"]),
        fine=gains(d["fine"]["results"]["both"]),
        attempts=d["result"]["attempts"],
        **contacts(db, d, subset(cases), values),
    )
