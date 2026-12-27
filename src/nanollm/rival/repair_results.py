"""Choose each repair before the transfer study and compare matched sessions."""

from __future__ import annotations

import json
import math
import shutil
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from atompile.fetch import digest
from nanollm.gears import tournament
from nanollm.gears.mount_report import compare_lock

from . import game as g
from . import league
from . import program as language
from . import repair as r


def players():
    return ("opening", *r.plan()["arms"])


def read(root):
    trials = [r.session(root, i) for i in range(r.size())]
    if (
        len(
            {
                z["generation"]["vocabulary"]
                for v in trials
                for key in r.LANGUAGE
                for z in v["arms"][key]["turns"]
            }
        )
        != 1
    ):
        raise ValueError("Model tokens changed during the study")
    return trials


def candidates(trials):
    if len(trials) != r.size():
        raise ValueError("A selection is required for every session")
    data = []
    for i, trial in enumerate(trials):
        start, stress, _ = r.assignment(i)
        if (
            trial["index"] != i
            or trial["parent"] != start.program
            or trial["stress"] != stress.vector
            or set(trial["arms"]) != set(r.plan()["arms"])
        ):
            raise ValueError("Changed starting machine, duty, session or policy")
        d = {"opening": start.program}
        for arm in r.plan()["arms"]:
            group = trial["arms"][arm]
            winner = group["choice"]
            if (
                winner != int(np.argmax(group["scores"]))
                or len(group["scores"]) != r.N_STEPS + 1
                or trial["grade"] != group["scores"][0]
            ):
                raise ValueError("Changed repair decision")
            parent = start
            steps = [parent.program]
            for move in group["turns"]:
                parent = language.Edit.parse(move["used"]).apply(parent)
                if parent.program != move["build"]:
                    raise ValueError("Different build in repair path")
                steps.append(parent.program)
            if len(steps) != r.N_STEPS + 1 or steps[winner] != group["build"]:
                raise ValueError("Inconsistent repair path")
            d[arm] = group["build"]
        data.append(d)
    return dict(
        plan=r.PIN, language=digest(Path(language.__file__)), policy=digest(r.SOURCE), builds=data
    )


def seal(root, path, *, verify):
    table = candidates(read(root))
    league.ensure(path, table, verify=verify)
    return digest(path)


def locked(path, sha):
    if not path.is_file() or digest(path) != sha:
        raise ValueError("Expected the recorded repair commitments")
    table = json.loads(path.read_bytes())
    if (
        set(table) != {"plan", "policy", "language", "builds"}
        or table["plan"] != r.PIN
        or table["language"] != digest(Path(language.__file__))
        or table["policy"] != digest(r.SOURCE)
    ):
        raise ValueError("Unexpected study or policy source")
    if len(table["builds"]) != r.size():
        raise ValueError("Absent commitments")
    for i, v in enumerate(table["builds"]):
        if set(v) != set(players()) or v["opening"] != r.assignment(i)[0].program:
            raise ValueError("Wrong policies or starting gear")
        for key in players():
            if g.Build(*v[key]).program != v[key]:
                raise ValueError("Ungradable mounting")
    return table


def panel(root, sha, index, name, fixed, pool=None):
    mode = r.plan()["test"]
    if name not in mode["panels"]:
        raise ValueError("Unknown repair panel")
    _, seen, hidden = r.assignment(index)
    stress = hidden if name == "transfer" else seen
    labels = [g.Build(*fixed[k]) for k in players()]
    group = list(dict.fromkeys(labels))
    path = root / name / f"session-{index:03}.json.gz"
    if not path.exists():
        if pool is None:
            raise ValueError("Missing evaluation session")
        results = g.matches(pool, group, [stress] * len(group), mode)
        league.store(
            path,
            dict(
                seal=sha,
                index=index,
                panel=name,
                stress=stress.vector,
                builds=[v.program for v in group],
                launches=results,
                origin=r.identity(),
            ),
        )
    z = league.restore(path)
    r.consistent(z["origin"], live=False)
    if (
        z["seal"] != sha
        or z["index"] != index
        or z["panel"] != name
        or z["stress"] != stress.vector
        or z["builds"] != [v.program for v in group]
    ):
        raise ValueError("Changed installation or deployed geometry")
    records = {b: g.check(b, stress, mode, s) for b, s in zip(group, z["launches"], strict=True)}
    return dict(
        results={k: records[b] for k, b in zip(players(), labels, strict=True)},
        unique=len(group),
        steps=sum(q["steps"] for a in records.values() for q in a),
        origin=z["origin"],
        file=digest(path),
    )


def test(root, path, sha, indices, workers, *, verify, reserve):
    builds = locked(path, sha)["builds"]
    with league.lock(root, verify=verify), ThreadPoolExecutor(max_workers=workers) as pool:
        for i in indices:
            if (
                not math.isfinite(reserve)
                or reserve < 1
                or not verify
                and shutil.disk_usage(root).free < reserve * 1e9
            ):
                raise ValueError("Invalid or insufficient disk reserve")
            for name in r.plan()["test"]["panels"]:
                panel(root, sha, i, name, builds[i], None if verify else pool)
            print("Checked session", i + 1, "of", r.size(), flush=True)


def samples():
    """Keep a common index for both policies and all starts within a session."""
    cfg = r.plan()["analysis"]
    count = len(g.openings())
    domain = r.plan()["sessions"]["per_opening"]
    rng = np.random.default_rng(cfg["seed"])
    shape = (cfg["resamples"], domain, count)
    return (np.arange(count) + count * rng.integers(0, domain, shape)).reshape((shape[0], -1))


def delta(a, b, indices):
    gap = np.subtract(a, b)
    if gap.shape != (r.size(),) or not np.all(np.isfinite(gap)):
        raise ValueError("Expected all paired measurements")
    draws = gap[indices].mean(axis=1)
    cuts = r.plan()["analysis"]["percentiles"]
    return dict(
        difference=float(gap.mean()),
        interval=np.percentile(draws, cuts).tolist(),
        wins=int((gap > 0).sum()),
        ties=int((gap == 0).sum()),
        losses=int((gap < 0).sum()),
        by_opening=gap.reshape(-1, min(r.size(), len(g.openings()))).mean(axis=0).tolist(),
    )


def learning(trials, indices):
    costs = {}
    opening = [a["grade"] for a in trials]
    grades = {"opening": opening}
    for k in r.plan()["arms"]:
        decisions = [t["arms"][k] for t in trials]
        best = [v["scores"][v["choice"]] for v in decisions]
        grades[k] = best
        actions = [v for a in decisions for v in a["turns"]]
        costs[k] = dict(
            improvement=delta(best, opening, indices),
            selections=[sum(v["choice"] == i for v in decisions) for i in range(3)],
            changed=sum(m["changed"] for m in actions),
            before_selection=[float(np.mean([z["scores"][i] for z in decisions])) for i in (1, 2)],
            grade=float(np.mean(best)),
        )
        if k in r.LANGUAGE:
            first = [z["turns"][0] for z in decisions]
            costs[k]["language"] = dict(
                diagnoses=sum(
                    language.Edit.parse(v["used"]).fault == v["diagnosis"] for v in actions
                ),
                first=sum(language.Edit.parse(v["used"]).fault == v["diagnosis"] for v in first),
                labels=dict(
                    sorted(Counter(language.FAULTS[v["diagnosis"]] for v in actions).items())
                ),
                predicted=dict(
                    sorted(
                        Counter(
                            language.FAULTS[language.Edit.parse(v["used"]).fault] for v in actions
                        ).items()
                    )
                ),
                unique_actions=len({a["used"][3:] for a in actions}),
                calls=len(actions),
                prompt_tokens=sum(a["generation"]["prompt_tokens"] for a in actions),
                action_tokens=sum(a["generation"]["completion_tokens"] for a in actions),
            )
    return dict(
        grade=float(np.mean(opening)),
        arms=costs,
        starts=4 * (len(trials) + sum(v["changed"] for v in costs.values())),
        paired=delta(grades["readings"], grades["blind"], indices),
    )


def comparison(rows, indices):
    groups = {k: [item["results"][k] for item in rows] for k in players()}
    grades = {k: [g.grade(a) for a in data] for k, data in groups.items()}
    controls = {}
    for k, data in groups.items():
        pass_count = [g.report(v)["passed"] for v in data]
        launches = [v for turn in data for v in turn]
        common = [
            (a, b)
            for x, y in zip(groups["readings"], data, strict=True)
            for a, b in zip(x, y, strict=True)
        ]
        paired = [
            a["credit"] - b["credit"] for a, b in common if a["admissible"] and b["admissible"]
        ]
        controls[k] = dict(
            grade=float(np.mean(grades[k])),
            passes=sum(pass_count),
            all_four=pass_count.count(4),
            launches=len(launches),
            coverage=sum(pass_count) / len(launches),
            credited=float(np.mean([a["credit"] for a in launches])),
            failed=dict(sorted(Counter(z["failed"][0] for z in launches if z["failed"]).items())),
            readings_minus=delta(grades["readings"], grades[k], indices),
            readings_only=sum(a["admissible"] and not b["admissible"] for a, b in common),
            control_only=sum(b["admissible"] and not a["admissible"] for a, b in common),
            common=len(paired),
            common_difference=float(np.mean(paired)) if paired else None,
        )
    machines = {tournament.fingerprint(row["origin"]): row["origin"] for row in rows}
    return dict(
        arms=controls,
        origins=machines,
        launches=sum(v["unique"] for v in rows) * 4,
        steps=sum(v["steps"] for v in rows),
        data=tournament.fingerprint([row["file"] for row in rows]),
    )


def measure(root, seal_path, sha, report, *, verify):
    fixed = locked(seal_path, sha)
    trials = read(root)
    if candidates(trials) != fixed:
        raise ValueError("Different machine after selection")
    ix = samples()
    panels = {}
    for name in r.plan()["test"]["panels"]:
        rows = [panel(root, sha, i, name, v) for i, v in enumerate(fixed["builds"])]
        panels[name] = comparison(rows, ix)
    data = dict(
        plan=r.PIN,
        seal=sha,
        sessions=len(trials),
        source=digest(Path(__file__)),
        selection=learning(trials, ix),
        panels=panels,
        primary=panels["transfer"]["arms"]["blind"]["readings_minus"],
    )
    if verify:
        compare_lock(json.loads(report.read_bytes()), data)
    else:
        tournament.save(report, data)
    return data["primary"]
