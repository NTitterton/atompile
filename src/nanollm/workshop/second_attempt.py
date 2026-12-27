"""Reroute repeated second proposals. Keep the original GPU batches and first edits."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from atompile.fetch import digest
from nanollm.gears.tournament import fingerprint
from nanollm.rival import game, league, program, repair, results, retry

from . import assess, cache, compare, one_cut, permanent, reset_test, traces

CONFIG = Path("configs/second-attempt.json")
PIN = "68ceb8df0b447f85a69d8e18ecf38b2fed75fd93f631c3bac16e71c620e6b458"
ROOT = Path("runs/second-attempt")
TARGETS = ("trained", "original")
PAIRS = (
    ("trained", "original"),
    ("trained", "league"),
    ("trained", "alternate"),
    ("trained", "rule"),
    ("trained", "fixed"),
    ("trained", "conditional"),
    ("alternate", "league"),
    ("rule", "fixed"),
)
PANELS = ("same", "transfer")


def config():
    if digest(CONFIG) != PIN:
        raise ValueError("Changed second attempt plan")
    return json.loads(CONFIG.read_bytes())


def targets():
    data = permanent.locked(permanent.SEAL, config()["inputs"]["permanent"])
    return {k: game.Build(*data["deployments"][k]) for k in TARGETS}


def plans(opening, first, second, probs, options):
    """Use no trial scores or target installation information here."""
    parent = first.apply(opening)
    updated = {k: retry.redirect(opening, parent, second, options[k]) for k in TARGETS}
    candidates = dict(
        league=second, **updated, alternate=retry.alternate(opening, parent, second, probs)
    )
    fixed = one_cut.offer(opening)
    step = retry.toward(fixed, options["trained"], fault=0)
    # The mechanical rule has no diagnosis, only its build and relative motion matter.
    return {
        **{k: [opening, parent, code.apply(parent)] for k, code in candidates.items()},
        "rule": [opening, fixed, step.apply(fixed)],
    }, {k: str(code) for k, code in candidates.items()}


def record(bank, build, score):
    if not 0 <= score <= 1 or bank.setdefault(build, score) != score:
        raise ValueError("Inconsistent grades for the same assembly")


def choose(lines, grades):
    choices, builds = {}, {}
    for k, line in lines.items():
        j = max(range(len(line)), key=lambda j: grades[line[j]])
        choices[k] = j
        builds[k] = line[j].program
    return choices, builds


def common(reset_sha):
    return dict(
        plan=PIN,
        script=digest(Path(__file__)),
        edit=digest(Path(retry.__file__)),
        reset=reset_sha,
        inputs=config()["inputs"],
    )


def indices(reset_sha):
    return reset_test.sessions() if reset_sha else range(assess.cfg()["sessions"])


def label(reset_sha):
    return "second" if reset_sha else "first"


def sessions(root, reset_sha):
    """Verify the full comparison before reading its greedy conditioned probabilities."""
    src = reset_test if reset_sha else assess
    pin = reset_sha or config()["inputs"]["first"]
    book = src.locked(src.SEAL, pin)
    select = reset_test.selection if reset_sha else assess.select
    saved, groups = select(root, book["models"])
    if saved != book:
        raise ValueError("Unexpected input measurements")
    for ids, group in zip(src.batches(), groups, strict=True):
        base = root / "choices" / f"batch-{ids[0]:03}"
        answer = league.restore(base / "answers-1.json.gz")
        known = {}
        for name in ("initial", "edits-0", "edits-1"):
            for pair, rows in traces.measurements(base / (name + ".json.gz")).items():
                record(known, pair, game.grade(rows))
        for j, (i, item) in enumerate(zip(ids, group["records"], strict=True)):
            position = j * len(assess.names()) + assess.names().index("league")
            arm = item["arms"]["league"]
            if answer["codes"][position] != arm["turns"][1]["code"] or item["index"] != i:
                raise ValueError("Incorrect batch positions")
            stress = repair.assignment(i)[1]
            bank = {b: score for (b, s), score in known.items() if s == stress}
            yield i, group["stamp"], arm, answer["probabilities"][position], bank


def simulate(root, i, phase, stamp, reset_sha, keys, pool, reserve, seal=None):
    if phase not in ("select", *PANELS) or (phase == "select") != (seal is None):
        raise ValueError("Only fine tests require a selection")
    repair.consistent(stamp, live=pool is not None)
    builds = list(dict.fromkeys(keys))
    _, local, other = repair.assignment(i)
    stress = other if phase == "transfer" else local
    mode = repair.plan()["select" if phase == "select" else "test"]
    key = fingerprint(dict(**common(reset_sha), id=i, phase=phase, simulator=stamp, selection=seal))
    path = root / f"{phase}-{i:03}.json.gz"
    if pool is not None:
        cache.budget(root, reserve, 1_000_000)
    groups, counts = assess.group(path, key, builds, [stress] * len(builds), mode, pool)
    return dict(zip(builds, groups, strict=True)), counts, fingerprint(league.restore(path))


def select(root, learned, reset_sha, pool=None, reserve=10):
    options = targets()
    cuts = one_cut.locked(one_cut.SEAL, config()["inputs"]["cut"])
    rows = []
    count = Counter()
    items = sessions(learned, reset_sha)
    for n, (i, stamp, arm, probs, bank) in zip(indices(reset_sha), items, strict=True):
        initial = repair.assignment(i)[0]
        a, b = [program.Edit.parse(t["code"]) for t in arm["turns"]]
        lines, codes = plans(initial, a, b, probs, options)
        if i != n or [bank[x] for x in lines["league"]] != arm["scores"]:
            raise ValueError("Inconsistent coarse grades")
        ref = cuts["builds"][i]
        for start, grade in zip(lines["rule"][:2], ref["grades"], strict=True):
            record(bank, start, grade)
        keys = [v[-1] for v in lines.values() if v[-1] not in bank]
        extra, counts, sha = simulate(root, i, "select", stamp, reset_sha, keys, pool, reserve)
        count.update(counts)
        for design, tests in extra.items():
            record(bank, design, game.grade(tests))
        choices, winners = choose(lines, bank)
        if winners["league"] != arm["build"] or choices["league"] != arm["choice"]:
            raise ValueError("Changed reference policy")
        deploy = dict(**winners, **{k: ref[k] for k in ("fixed", "conditional", "opening")})
        if set(deploy) != set(config()["methods"]):
            raise ValueError("Different policies from plan")
        rows.append(
            dict(
                index=i,
                first=str(a),
                second=codes,
                machines={k: [v.program for v in line] for k, line in lines.items()},
                scores={k: [bank[v] for v in line] for k, line in lines.items()},
                choices=choices,
                builds=deploy,
                trials=sha,
            )
        )
        if pool and (i + 1) % 8 == 0:
            print("Selected", i + 1, count, flush=True)
    return dict(**common(reset_sha), extra=dict(count), sessions=rows)


def frozen(path, sha, root, learned, reset_sha):
    if not sha or digest(path) != sha:
        raise ValueError("Provide the published selection digest")
    saved = json.loads(path.read_bytes())
    if saved != select(root, learned, reset_sha):
        raise ValueError("The recorded trials no longer give the same machines")
    return saved


def references(controls, first, learned, reset_sha, temp):
    """Recover both control arms and recheck the grades used for selection."""
    pin = config()["inputs"]["cut"]
    one_cut.restore(temp, league.restore(one_cut.EVIDENCE), pin)
    book = one_cut.locked(one_cut.SEAL, pin)
    if book != one_cut.select(temp, controls, first):
        raise ValueError("Changed grades for original cuts")
    groups = one_cut.play(temp, controls, first, pin)
    src = reset_test if reset_sha else assess
    sha = reset_sha or config()["inputs"]["first"]
    ref = src.locked(src.SEAL, sha)
    for i, entry in zip(indices(reset_sha), ref["builds"], strict=True):
        mapping = reset_test.slots(entry) if reset_sha else entry
        for panel in PANELS:
            saved = assess.panel(learned, sha, i, panel, mapping)
            bank = {}
            for k, rows in saved["results"].items():
                one_cut.add(bank, game.Build(*mapping[k]), rows, k)
            _, opening, fixed = groups[i, panel]
            measured = book["builds"][i]
            for k, rows in (("opening", opening), ("fixed", fixed)):
                one_cut.add(bank, game.Build(*measured[k]), rows, k)
            yield i, panel, saved["origin"], bank


def test(root, selection, sha, refs, pool=None, reserve=10):
    result = {label: {k: [] for k in config()["methods"]} for label in PANELS}
    count = Counter()
    trials = []
    reset_sha = selection["reset"]
    it = iter(refs)
    for i, entry in zip(indices(reset_sha), selection["sessions"], strict=True):
        builds = {k: game.Build(*v) for k, v in entry["builds"].items()}
        for label in PANELS:
            idx, phase, stamp, bank = next(it)
            if (i, label) != (idx, phase) or entry["index"] != i:
                raise ValueError("Missing reference panel")
            keys = [v for v in builds.values() if v not in bank]
            extra, counts, trial = simulate(
                root, i, label, stamp, reset_sha, keys, pool, reserve, seal=sha
            )
            count.update(counts)
            trials.append(trial)
            for v, rows in extra.items():
                one_cut.add(bank, v, rows, "new")
            for k, v in builds.items():
                result[label][k].append([bank[v][0]])
        if pool and (i + 1) % 8 == 0:
            print("Tested", i + 1, count, flush=True)
    if next(it, None) is not None:
        raise ValueError("Extra panel")
    return result, dict(count), fingerprint(trials)


def tally(selection):
    out = {}
    for k in selection["sessions"][0]["machines"]:
        changed = novel = accepted = selected = 0
        for row in selection["sessions"]:
            line = row["machines"][k]
            reference = row["machines"]["league"]
            novel += line[-1] not in line[:2]
            changed += line[-1] != reference[-1]
            accepted += row["choices"][k] == 2
            selected += row["builds"][k] != row["builds"]["league"]
        out[k] = dict(
            novel_second=novel,
            different_second=changed,
            accepted_second=accepted,
            different_deployment=selected,
        )
    return out


def measure(selection, sha, outputs):
    groups, counts, checks = outputs
    take = compare.resample()
    panels = {}
    for label, table in groups.items():
        scored = {k: results.scores(v) for k, v in table.items()}
        panels[label] = dict(
            summaries={k: results.summarize(v) for k, v in scored.items()},
            contrasts={f"{a}-{b}": compare.compare(scored[a], scored[b], take) for a, b in PAIRS},
        )
    return dict(
        **common(selection["reset"]),
        selection=sha,
        tests=checks,
        extra=dict(select=selection["extra"], test=counts),
        proposals=tally(selection),
        primary=panels["transfer"]["contrasts"]["trained-original"]["grade"],
        panels=panels,
    )


def files(reset_sha):
    return {f"{phase}-{i:03}.json.gz" for i in indices(reset_sha) for phase in ("select", *PANELS)}


def evidence(root, sha, reset_sha):
    names = files(reset_sha)
    if {p.name for p in root.glob("*.json.gz")} != names:
        raise ValueError("Unexpected launch record")
    return dict(
        **common(reset_sha),
        selection=sha,
        extra={k: league.restore(root / k) for k in sorted(names)},
    )


def restore(folder, archive, sha, reset_sha):
    doc = league.restore(archive)
    if (
        not sha
        or {k: v for k, v in doc.items() if k != "extra"}
        != dict(**common(reset_sha), selection=sha)
        or set(doc["extra"]) != files(reset_sha)
    ):
        raise ValueError("Expected the matching archive with all panels")
    folder.mkdir(parents=True, exist_ok=False)
    for name in sorted(files(reset_sha)):
        league.store(folder / name, doc["extra"][name])
