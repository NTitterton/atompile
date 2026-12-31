"""Stage immutable three-round submissions and verify all earlier rounds before moving on."""

from __future__ import annotations

import gzip
import hashlib
from dataclasses import dataclass
from pathlib import Path

from atompile import repair_order as order
from atompile.fetch import digest

from . import neighbor_trials as earlier

x = order.series
g = x.g
p = x.previous
search = earlier.search
encode = search.encode
LIMIT = 3_000_000
SCORES = 14_000_000
BLOCK = 128
FIT_PIN = "3db04c0f6c27531dd1f324d95c7c9292b208c98b5ae89ed2e0af41d2949be53d"


def manifest():
    x.settings()
    prev = search.raw(search.TAPE, search.LIMIT)
    names = [w for row in prev[: x.s.ROUNDS + 1] for w, _ in row]
    banned = x.excludes(
        names,
        search.load(p.study.OLD),
        search.load(p.study.PLAN),
        search.load(p.PLAN),
        search.previous.excluded(),
    )
    return x.draw(banned), banned


def prepare(verify):
    if x.PLAN.is_symlink() or x.PLAN.exists() != verify:
        raise ValueError("Use either an empty output or the original plan")
    panel, _ = manifest()
    search.src.write_once(x.PLAN, encode(panel), verify)
    print(x.PLAN, digest(x.PLAN), panel["rejected"], panel["drafts"][0], flush=True)


def pin(path, expected=None):
    if path.is_symlink() or not path.is_file():
        raise ValueError("Missing or linked phase")
    actual = digest(path)
    if expected is not None and expected != actual:
        raise ValueError("Need the published digest of " + str(path))
    return actual


@dataclass
class State:
    paths: dict
    seen: dict
    rankings: dict
    reports: list
    banned: x.Exclusions
    rule: x.model.Prior
    table: dict
    link: str
    plan: str


def fresh(plan):
    if not plan:
        raise ValueError("Need the original panel")
    pin(x.PLAN, plan)
    manifest_doc, banned = manifest()
    search.src.write_once(x.PLAN, encode(manifest_doc), True)
    rule, table = x.conditions()
    return State(x.new_paths(manifest_doc["drafts"]), {}, {}, [], banned, rule, table, plan, plan)


def transaction(state, turn):
    if type(turn) is not int or turn not in x.ROUNDS or turn != len(state.reports) + 1:
        raise ValueError("Not the next round")
    pin(x.FIT, FIT_PIN)
    words = x.queries(state.paths, state.rankings)
    texts = order.inputs(words, state.seen)
    return dict(
        version="three-repairs-choices-1",
        study=x.PIN,
        plan=state.plan,
        fit=FIT_PIN,
        attempt=turn,
        previous_fit=digest(Path("reports/neighbor-fit.json")),
        observed=state.link,
        words=words,
        prompts=g.stamp(texts),
        actual=len(words),
        padded=len(order.padded(texts)),
        policy=digest(Path(order.__file__)),
        environment=digest(Path(x.__file__)),
        reader=digest(Path(__file__)),
    ), texts


def ballot(state, turn, data):
    prompts = x.queries(state.paths, state.rankings)
    new, stats = order.decode(prompts, state.rule, data)
    orders = state.rankings | new
    chosen = x.propose(state.paths, state.banned, orders, turn, state.rule, state.table)
    agenda = x.needed(chosen, state.seen)
    return dict(choices=chosen, new=agenda, stats=stats, payload=g.stamp(data)), new


def unique(row, key):
    return len({g.stamp(run[key]) for run in row}) == 1


def submitted(state, turn, expected):
    identity, texts = transaction(state, turn)
    path = x.nominal(turn, True)
    tape = x.nominal(turn, True, True)
    link = pin(path, expected)
    doc = search.load(path, LIMIT)
    data = search.raw(tape, SCORES)
    results, new = ballot(state, turn, data)
    runs = doc["runs"]
    if texts:
        if (
            len(runs) != 2
            or runs[0]["prefix"]["sha256"] != runs[1]["prefix"]["sha256"]
            or g.stamp(runs[0]["prefix"]["plan"]) != g.stamp(runs[1]["prefix"]["plan"])
            or any(r["raw"] != results["payload"] for r in runs)
            or not unique(runs, "source")
            or any(any(run[k] != v for k, v in identity.items()) for run in runs)
            or runs[0]["prefix"]["plan"]["prompts"] != g.stamp(order.padded(texts))
            or runs[0]["prefix"]["plan"]["words"] != g.stamp(identity["words"])
            or runs[0]["prefix"]["plan"]["observed"] != state.link
        ):
            raise ValueError("Different repeated inference inputs or predictions")
    elif runs:
        raise ValueError("No new input to predict")
    actual = dict(**identity, **results, runs=runs, logits=pin(tape))
    search.src.write_once(path, encode(actual), True)
    state.link = link
    state.rankings.update(new)
    return actual


def information(state, turn, expected):
    if not expected:
        raise ValueError("Require the published plan or round digest")
    choices = None
    if turn:
        submitted_doc = submitted(state, turn, expected)
        names = submitted_doc["new"]
        choices = submitted_doc["choices"]
    else:
        if expected != state.plan:
            raise ValueError("Different draft list")
        names = sorted(r.draft for r in state.paths["neighbors"])
    record = dict(
        version="three-repairs-starts-1",
        study=x.PIN,
        plan=state.plan,
        turn=turn,
        from_submission=state.link,
        words=g.stamp(names),
        solver=search.header(),
        reader=digest(Path(__file__)),
        launch_code=digest(Path(earlier.__file__)),
        drawings=len(names),
        trials=len(names) * x.s.N,
        repeated=len(names) * x.s.N,
    )
    return names, record, choices


def save(state, turn, job, create=None):
    names, record, choices = job
    out = x.nominal(turn)
    tape = x.nominal(turn, raw=True)
    if create is not None:
        raw = encode(create)
        if len(raw) > LIMIT or any(path.is_symlink() or path.exists() for path in (out, tape)):
            raise ValueError("Record once into an empty location")
        x.readings(names, create)
        search.src.write_once(tape, gzip.compress(raw, mtime=0), False)
    data = search.raw(tape, LIMIT)
    outcomes = x.readings(names, data)
    if set(state.seen) & set(outcomes) or create is not None and encode(data) != encode(create):
        raise ValueError("Repeated measurements or different saved rows")
    state.seen.update(outcomes)
    if turn:
        state.paths, report = x.advance(state.paths, choices, state.seen)
        state.reports.append(report)
    doc = dict(
        **record,
        archive=pin(tape),
        payload=hashlib.sha256(encode(data)).hexdigest(),
        installed={k: g.stamp([r.current for r in routes]) for k, routes in state.paths.items()},
        decisions=g.stamp(state.reports[-1]) if turn else None,
        cumulative_drawings=len(state.seen),
    )
    search.src.write_once(out, encode(doc), create is None)
    state.link = pin(out)
    return doc


def resume(plan, through, observed=None):
    if type(through) is not int or through not in (-1, *x.STAGES):
        raise ValueError("Invalid starting round")
    state = fresh(plan)
    for j in range(through + 1):
        expected = pin(x.nominal(j, True)) if j else plan
        job = information(state, j, expected)
        save(state, j, job)
    if observed is not None and state.link != observed:
        raise ValueError("Different observations")
    return state


def directory(root, turn, phase):
    x.nominal(turn)
    if phase not in g.PHASES:
        raise ValueError("Measure or repeat only")
    parent = root / f"round-{turn}"
    at = parent / phase
    if any(p.is_symlink() for p in (root, parent, at)):
        raise ValueError("Use dedicated result folders")
    return at


def blocks(names):
    if names != sorted(set(names)) or len(names) > x.N * len(x.POLICIES):
        raise ValueError("Unexpected board")
    return {
        f"group-{i // BLOCK:02d}.json": names[i : i + BLOCK] for i in range(0, len(names), BLOCK)
    }


def run(a):
    if (
        a.fields.is_symlink()
        or a.root.resolve().is_relative_to(a.fields.resolve())
        or a.fields.resolve().is_relative_to(a.root.resolve())
        or type(a.workers) is not int
        or not 1 <= a.workers <= 10
    ):
        raise ValueError("Separate cache and results and choose a valid worker count")
    state = resume(a.plan, a.turn - 1)
    names, record, _ = information(state, a.turn, a.commit)
    folder = directory(a.root, a.turn, a.phase)
    first = directory(a.root, a.turn, "measure")
    tasks = blocks(names)
    reverse = a.phase == "repeat"
    if reverse and {f.name for f in first.iterdir()} != set(tasks):
        raise ValueError("Complete the first pass")
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    search.m.f.budget(folder, a.reserve_gb, 4 * LIMIT)
    config = earlier.old.settings()
    controls = search.controls(search.inputs()[1])
    source = search.src.load(config["fields"], a.fields)
    search.sim.native()
    search.x.reference()
    fields = search.x.reduce_fields(source, *config["grid"][:2])
    for count, label in enumerate(list(tasks)[:: -1 if reverse else 1], 1):
        target = folder / label
        words = tasks[label]
        if target.exists():
            data = search.load(target)["rows"]
        else:
            data = search.batch(1, words, fields, a.workers, controls, reverse)
        x.readings(words, data)
        body = encode(dict(run=record, block=label, rows=data))
        if reverse:
            search.src.write_once(first / label, body, True)
        search.m.f.budget(folder, a.reserve_gb, 4 * LIMIT)
        search.src.write_once(target, body, False)
        print(a.phase, a.turn, count, "of", len(tasks), label, len(words), flush=True)


def collect(root, turn, job):
    names, record, _ = job
    tasks = blocks(names)
    pair = [directory(root, turn, phase) for phase in g.PHASES]
    for folder in pair:
        if {p.name for p in folder.iterdir()} != set(tasks):
            raise ValueError("Different measurement files")
    rows = []
    for label, words in tasks.items():
        data = search.load(pair[0] / label)["rows"]
        x.readings(words, data)
        for folder in pair:
            search.src.write_once(
                folder / label, encode(dict(run=record, block=label, rows=data)), True
            )
        rows.extend(data)
    return rows


def archive(a):
    if a.phase not in ("record", "verify", "check"):
        raise ValueError("Unknown archive operation")
    state = resume(a.plan, a.turn - 1)
    job = information(state, a.turn, a.commit)
    data = None if a.phase == "check" else collect(a.root, a.turn, job)
    if a.phase == "record":
        search.m.f.budget(x.nominal(a.turn).parent, a.output_reserve_gb, 2 * LIMIT)
    result = save(state, a.turn, job, data if a.phase == "record" else None)
    if data is not None and hashlib.sha256(encode(data)).hexdigest() != result["payload"]:
        raise ValueError("Changed measurement")
    print(x.nominal(a.turn), state.link, result["drawings"], result["trials"], flush=True)
