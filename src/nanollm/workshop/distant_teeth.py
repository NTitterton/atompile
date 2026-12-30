"""Check all 48 single and 1,080 double changes on Fixed Rim training data."""

from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from atompile import distant_teeth as d
from atompile.fetch import digest

from . import fixed_rim as study

g, c = study.g, study.c
PIN = "d7bc4ca45bcb1cdd4c2566d3e93bbb6f83977a304362851c2d23c5eeec9fb58e"
DETAIL = Path("reports/distant-teeth.json.gz")
REPORT = Path("reports/distant-teeth.json")
TASK = Path("reports/distant-teeth-practice.json")
TEXT = Path("examples/assembly/tooth-puzzle.md")
CAP = 24_000_000


def neighbors(base):
    return [base, *d.mutations(base, 1), *d.mutations(base, 2)]


def evaluate(windows, names):
    """All 16 windows in integer arithmetic for each neighboring drawing."""
    selections = np.stack([c.selected(name) for name in names])
    costs = np.empty((len(names), len(windows)), np.int64)
    for lo in range(0, len(names), 32):
        keys = selections[lo : lo + 32]
        costs[lo : lo + len(keys)] = sum(windows[:, j, keys[:, j]] for j in range(16)).T
    return costs


def direct(panel, names):
    """Reindex each signed sample by the actual contacting teeth. No window sums."""
    labels = np.array([[int(v) for v in name] for name in names], dtype=np.int64)
    costs = np.zeros((len(names), panel.ticks.shape[1]), np.int64)
    for scope, values in panel.blocks():
        index = np.zeros(len(names), np.int64)
        for tooth in scope:
            index = 4 * index + labels[:, tooth]
        costs += c.square(values)[index]
    return costs


def chosen(base, values, names, blocked, mode):
    if mode == "separate":
        return d.propose(base, values[:49], blocked)
    if mode not in ("one", "two"):
        raise ValueError("Unknown local search")
    stop = 49 if mode == "one" else len(names)
    worst = values[:stop].max(1)
    best = min(
        (int(v), name)
        for v, name in zip(worst, names[:stop], strict=True)
        if g.read(name) not in blocked
    )
    return best if best[0] < int(worst[0]) else (int(worst[0]), base)


def compare(base, table, excluded):
    """Check equality before maximization, including for the losing far moves."""
    names = neighbors(base)
    if (
        table.shape != (len(names), 2432)
        or table.dtype != np.int64
        or len(names) != len(set(names))
        or len(names) != 1 + d.SINGLE + d.DOUBLE
        or g.read(base) in excluded
        or table.min() < 0
        or table.max() > c.ANGLES * c.MISS**2
    ):
        raise ValueError("Invalid local table")
    high = table.max(1)
    ref = int(high[0])
    values = d.probes(base, table[:49])
    counts = {
        key: dict(allowed=0, improved=0, tied=0, nonadditive=0) for key in ("single", "far", "near")
    }
    max_error = 0
    for i, target in enumerate(names[1:], start=1):
        if g.read(target) in excluded:
            continue
        identical = True
        kind = "single"
        if i > 48:
            first, second, sep = d.components(base, target)
            estimate = values[first] + values[second] - values[base]
            kind = "far" if sep else "near"
            identical = np.array_equal(estimate, table[i])
            if sep and not identical:
                raise ValueError("Distant changes interacted at a fixed setting")
            max_error = max(max_error, int(np.abs(estimate - table[i]).max()))
        counts[kind]["allowed"] += 1
        counts[kind]["nonadditive"] += int(not identical)
        counts[kind]["improved"] += int(high[i] < ref)
        counts[kind]["tied"] += int(high[i] == ref)
    decisions = {k: chosen(base, table, names, excluded, k) for k in ("one", "two", "separate")}
    for value, target in decisions.values():
        if int(high[names.index(target)]) != value:
            raise ValueError("Estimated choice did not match measured cost")
    return dict(
        cost=ref,
        alternatives=counts,
        largest_error=max_error,
        decisions={k: dict(word=w, cost=a) for k, (a, w) in decisions.items()},
    )


def evaluate_search(panels, excluded, backup):
    terms = panels.reshape(-1, 16, 256)
    rounds = {}
    traces = {}
    outcomes = {}
    for mode in ("one", "two", "separate"):
        word = d.START
        path = []
        used = set()
        for _ in range(16):
            path.append(word)
            trial = neighbors(word)
            for target in trial[:49] if mode != "two" else trial:
                if g.read(target) not in excluded:
                    used.add(target)
            if word not in rounds:
                table = evaluate(terms, trial)
                if backup is not None:
                    for i in reversed(range(64)):
                        if not np.array_equal(
                            direct(backup[i], trial), table[:, 38 * i : 38 * (i + 1)]
                        ):
                            raise ValueError("Different direct read of the original angles")
                report = compare(word, table, excluded)
                rounds[word] = report
                traces[word] = dict(
                    probes=table[:49].tolist(),
                    worst=table.max(1).tolist(),
                    witness=table.argmax(1).tolist(),
                    excluded=[i for i, w in enumerate(trial) if g.read(w) in excluded],
                    sha256=hashlib.sha256(table.astype("<i8", copy=False).tobytes()).hexdigest(),
                )
                print(word, report["alternatives"], flush=True)
            target = rounds[word]["decisions"][mode]["word"]
            if target == word:
                break
            if target in path:
                raise ValueError("Cycle in strict descent")
            word = target
        else:
            raise ValueError("Search limit")
        outcomes[mode] = dict(path=path, unique=len(used), cost=rounds[word]["cost"])
    return outcomes, rounds, traces


def exercise(probes):
    table = np.asarray(probes, dtype=np.int64)
    problem = d.certificate(table)
    limits = []
    for index in problem["indices"]:
        site, k = divmod(index, 38)
        span, axial, register, _ = g.placement("train", site)
        limits.append(
            dict(
                site=site,
                register=register,
                span_mA=span,
                axial_mA=axial,
                load=c.torques("train")[k],
            )
        )
    solution = d.solve(problem["table"])
    if solution != d.solve(d.rounded(table)) or d.propose(d.START, table)[1] != solution[0][0]:
        raise ValueError("Different practice answer")
    return dict(version="fixed-tooth-practice-1", settings=limits, **problem)


def prompt(problem):
    matrix = np.asarray(problem["table"], dtype=np.int64)
    names = [chr(65 + i) for i in range(len(matrix))]
    header = "  ".join(f"{a:>6}" for a in names)

    def fields(nums):
        return "  ".join(f"{x:6d}" for x in nums)

    target = [
        "# Which two cuts can work together?",
        "",
        "A gear must run at every setting in the table. The sixteen teeth are numbered 0 through 15 around a circle. Each starts with cut 0. You may make one or two changes to cuts 1, 2 or 3. The gear keeps its mass.",
        "",
        "For two changes use different teeth at least four steps apart by the shorter route around the rim. Teeth 15 and 0 are one step apart. At this separation no angular contact window contains both edits. Their changes in squared torque error add **within each setting**.",
        "",
        "Each column is a setting. The first row gives the margin below the unmodified gear's worst cost. Each other row is a change in cost from a single edit. Subtract each selected row from the margin row. A negative cost change therefore helps.",
        "",
        "**Find a drawing with at least 2 units of margin in every column.** Answer with the sixteen cut digits in tooth order and the smallest remaining margin. Use the displayed integers. One unit is one (pN nm)².",
        "",
        "```text",
        "Tooth  Cut  " + header,
        "Margin      " + fields(matrix[:, 0]),
    ]
    for j in range(16):
        for k in range(1, 4):
            target.append(f"{j:5d}  {k:3d}  " + fields(matrix[:, j * 3 + k]))
    return "\n".join([*target, "```", ""])


def build(root, verify):
    locked = study.locked(PIN)
    db = study.tables.evidence(root, sha256=study.ARCHIVE)
    panels, excluded = study.inventory(db)
    backup = [study.tables.panel(db, "train", i) for i in range(64)] if verify else None
    paths, rounds, traces = evaluate_search(panels, excluded, backup)
    practice = exercise(traces[d.START]["probes"])
    study.sweep.record(TASK, practice, verify)
    TEXT.parent.mkdir(exist_ok=True, parents=True)
    study.a.scan.write_once(TEXT, prompt(practice).encode(), verify)
    raw = study.a.WRITE(traces)
    if len(raw) > CAP or DETAIL.is_symlink():
        raise ValueError("Unexpected proof file")
    if not verify:
        with DETAIL.open("xb") as fh:
            fh.write(gzip.compress(raw, mtime=0))
    with gzip.open(DETAIL, "rb") as fh:
        if raw != fh.read(CAP + 1):
            raise ValueError("Changed neighbors")
    result = dict(
        version="distant-teeth-1",
        archive=study.ARCHIVE,
        source=study.a.modules(d, study, study.search, c, g, study.tables),
        implementation=digest(Path(__file__)),
        plan=PIN,
        records=digest(DETAIL),
        practice=digest(TASK),
        text=digest(TEXT),
        settings=64 * 38,
        global_choice=locked["designs"]["fixed"]["16"]["word"],
        paths=paths,
        rounds=rounds,
        readings=len(traces) * 1129 * 2432 * 256,
    )
    study.sweep.record(REPORT, result, verify)
    return result


def replay():
    """Replay the separated policy and practice problem without the training archive."""
    doc = study.sweep.verify_file(REPORT, digest(REPORT))
    if (
        digest(DETAIL) != doc["records"]
        or DETAIL.is_symlink()
        or doc["implementation"] != digest(Path(__file__))
        or doc["source"] != study.a.modules(d, study, study.search, c, g, study.tables)
    ):
        raise ValueError("Different records")
    with gzip.open(DETAIL, "rb") as fh:
        raw = fh.read(CAP + 1)
    if len(raw) > CAP:
        raise ValueError("Oversized input")
    entries = json.loads(raw)
    exercise_doc = study.sweep.verify_file(TASK, doc["practice"])
    if (
        exercise_doc != exercise(entries[d.START]["probes"])
        or digest(TEXT) != doc["text"]
        or TEXT.read_text() != prompt(exercise_doc)
    ):
        raise ValueError("Different practice table")
    if set(entries) != set(doc["rounds"]):
        raise ValueError("Changed search records")
    for key, data in entries.items():
        draws = neighbors(key)
        probes = np.asarray(data["probes"], dtype=np.int64)
        exclude = {g.read(draws[i]) for i in data["excluded"]}
        cost, word = d.propose(key, probes, exclude)
        report = doc["rounds"][key]
        if (
            report["decisions"]["separate"] != dict(cost=cost, word=word)
            or cost != data["worst"][draws.index(word)]
            or probes.max(1).tolist() != data["worst"][:49]
            or probes.argmax(1).tolist() != data["witness"][:49]
            or report["cost"] != int(probes[0].max())
        ):
            raise ValueError("Changed probe sequence")
        for mode, n in (("one", 49), ("two", 1129)):
            v, a = min(
                (v, a)
                for v, a in zip(data["worst"][:n], draws[:n], strict=True)
                if g.read(a) not in exclude
            )
            if v >= report["cost"]:
                a = key
            if report["decisions"][mode] != dict(cost=v, word=a):
                raise ValueError("Changed local decision")
    for mode in ("one", "two", "separate"):
        route = doc["paths"][mode]
        path = route["path"]
        if not path or path[0] != d.START or len(set(path)) != len(path):
            raise ValueError("Changed root or duplicate drawing")
        for a, b in zip(path, [*path[1:], path[-1]], strict=True):
            if doc["rounds"][a]["decisions"][mode]["word"] != b:
                raise ValueError("Different path")
    return doc
