"""Turn sealed repair comparisons into flat decision and launch records."""

from __future__ import annotations

from dataclasses import asdict

import pyarrow as pa

from nanollm.rival import archive, game, program, repair, repair_results
from nanollm.rival.session import MODE, TEST

from . import assess, experience, traces

SESSION = pa.schema(
    dict(
        id=pa.string(),
        index=pa.int16(),
        policy=pa.string(),
        opening=archive.BUILD,
        installation=archive.STRESS,
        choice=pa.int8(),
        selected=archive.BUILD,
        scores=pa.list_(pa.float64()),
        passed=pa.int8(),
    )
)
EDIT = pa.schema(
    dict(
        id=pa.string(),
        candidate=pa.int8(),
        policy=pa.string(),
        before=archive.BUILD,
        after=archive.BUILD,
        prompt=pa.string(),
        input_tokens=pa.int16(),
        probabilities=experience.DISTRIBUTION,
        code=pa.string(),
        diagnosis=pa.int8(),
        correct_diagnosis=pa.bool_(),
        changed=pa.bool_(),
        passed=pa.int8(),
        grade=pa.float64(),
        retained=pa.bool_(),
    )
)
PANEL = pa.schema(
    dict(
        id=pa.string(),
        index=pa.int16(),
        policy=pa.string(),
        panel=pa.string(),
        build=archive.BUILD,
        installation=archive.STRESS,
        passed=pa.int8(),
        grade=pa.float64(),
    )
)
SCHEMAS = dict(
    sessions=SESSION, edits=EDIT, attempts=archive.LAUNCH, deployed=PANEL, trials=archive.LAUNCH
)


def sheet(rows, *, validator=traces.audit):
    sessions, edits, launches = [], [], []
    for data in rows:
        i, player = data["index"], data["agent"]
        name = f"repair.{i:03}.{player}"
        session = validator(data)
        records = list(session.entries())
        best, chosen = session.best
        sessions.append(
            dict(
                id=name,
                index=i,
                policy=player,
                opening=asdict(session.first),
                installation=asdict(session.installation),
                choice=session.choice,
                selected=asdict(best),
                scores=[r["summary"]["grade"] for r in records],
                passed=game.report(chosen)["passed"],
            )
        )
        before = session.first
        for j, entry in enumerate(records):
            build = game.Build(*entry["build"])
            launches.extend(
                archive.launches(name, j, build, session.installation, entry["measurements"], MODE)
            )
            if j:
                reply = data["replies"][j - 1]
                q = reply["prediction"] or {}
                called = program.Edit.parse(entry["edit"]).fault
                edits.append(
                    dict(
                        id=name,
                        candidate=j,
                        policy=player,
                        before=asdict(before),
                        after=asdict(build),
                        prompt=reply["prompt"],
                        input_tokens=q.get("tokens", q.get("prompt_tokens")),
                        probabilities=q.get("probabilities"),
                        code=entry["edit"],
                        diagnosis=entry["fault_before"],
                        correct_diagnosis=called == entry["fault_before"] if q else None,
                        changed=entry["changed"],
                        passed=entry["summary"]["passed"],
                        grade=entry["summary"]["grade"],
                        retained=session.choice == j,
                    )
                )
            before = build
    if len(sessions) != len({r["id"] for r in sessions}):
        raise ValueError("Repeated repair session")
    return {
        name: experience.table(SCHEMAS[name], items)
        for name, items in (("sessions", sessions), ("edits", edits), ("attempts", launches))
    }


def panels(root, other, sha, control_sha, deploy, controls, indices):
    """One index per initial machine and duty. Include the opening only once."""
    measured, launches = [], []
    for i in indices:
        _, same, transfer = repair.assignment(i)
        builds = controls["builds"][i].copy()
        if i < len(deploy["builds"]):
            gpt = deploy["builds"][i]
            if builds["opening"] != gpt["opening"]:
                raise ValueError("Changed opening across model studies")
            builds.update(gpt)
        for label, stress in (("same", same), ("transfer", transfer)):
            c = repair_results.panel(other, control_sha, i, label, controls["builds"][i])
            combined = c["results"].copy()
            if i < len(deploy["builds"]):
                z = assess.panel(root, sha, i, label, gpt)
                if c["results"]["opening"] != z["results"]["opening"]:
                    raise ValueError("Replicated launch disagrees")
                combined.update(z["results"])
            seen = {}
            for player, rows in combined.items():
                build = game.Build(*builds[player])
                if seen.setdefault(build, rows) != rows:
                    raise ValueError("Overlapping tests disagree")
                name = f"{label}.{i:03}.{player}"
                note = game.report(rows)
                measured.append(
                    dict(
                        id=name,
                        index=i,
                        policy=player,
                        panel=label,
                        build=asdict(build),
                        installation=asdict(stress),
                        passed=note["passed"],
                        grade=note["grade"],
                    )
                )
                launches.extend(archive.launches(name, 0, build, stress, rows, TEST))
    return dict(
        deployed=experience.table(PANEL, measured),
        trials=experience.table(archive.LAUNCH, launches),
    )


def tables(root, other, sha, control_sha, deploy, controls):
    traces.verify_settings()
    origin = deploy["models"]
    for batch in assess.batches():
        yield f"gpt-{batch[0]:03}", sheet(traces.gpt(root, batch, origin))
    for i in range(0, repair.size(), assess.BATCH):
        matches = range(i, min(i + assess.BATCH, repair.size()))
        group = sheet(row for j in matches for row in traces.controls(other, j))
        group.update(panels(root, other, sha, control_sha, deploy, controls, matches))
        yield f"comparison-{i:03}", group
