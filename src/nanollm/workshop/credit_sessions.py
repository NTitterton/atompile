"""Replay two blind and three supervised-policy comparisons for the same sessions."""

from __future__ import annotations

from dataclasses import asdict

from nanollm.gears.tournament import fingerprint
from nanollm.rival import archive, game, league, repair, session

from . import assess, credit_test, evaluations, experience, traces, withhold

BLIND = tuple("blind_" + name for name in withhold.NAMES)


def audit(data):
    player = data["agent"]
    slot = {name: key for key, name in credit_test.SLOTS.items()}.get(player)
    if slot is not None:
        return traces.audit(dict(data, agent=slot))
    if player not in BLIND:
        raise ValueError("Undefined comparator")
    k = player.removeprefix("blind_")
    i = data["index"]
    parent, stress, _ = repair.assignment(i)
    trace = session.Session.replay(data["session"])
    if (
        i not in range(withhold.settings()["sessions"])
        or not trace.finished
        or (trace.first, trace.installation) != (parent, stress)
    ):
        raise ValueError("Different blind inputs")
    current = session.Session(stress, parent, trace.initial)
    for attempt, reply in zip(data["session"]["candidates"][1:], data["replies"], strict=True):
        prompt = current.observation(readings=False)
        if reply["prompt"] != prompt:
            raise ValueError("Blind prompt contained extra information")
        pred = reply["prediction"]
        code = attempt["edit"]
        assess.verify_greedy(
            dict(
                conditioning=fingerprint(dict(prompts=[prompt], policies=[k])),
                probabilities=[pred["probabilities"]],
                tokens=[pred["tokens"]],
                codes=[code],
            ),
            [prompt],
            [k],
        )
        current.append(code, records=attempt["measurements"])
    return trace


def blind(root, indices, models):
    moves, bindings = withhold.answers(root, indices, models)
    directory = root / "proposals" / f"batch-{indices[0]:03}"
    codes = [league.restore(directory / f"codes-{step}.json.gz") for step in range(session.LIMIT)]
    for j, (i, group) in enumerate(zip(indices, moves, strict=True)):
        check = withhold.qualify(root, i, group, bindings, None)
        parent, stress, _ = repair.assignment(i)
        results = traces.measurements(root / "selection" / f"session-{i:03}" / "results.json.gz")
        for m, name in enumerate(withhold.NAMES):
            idx = j * len(withhold.NAMES) + m
            history = session.Session(stress, parent, results[parent, stress])
            replies = []
            for step, target in enumerate(group[name]):
                command = target["code"]
                if command != codes[step]["codes"][idx]:
                    raise ValueError("Unexpected order of proposals")
                build = game.Build(*target["build"])
                replies.append(
                    dict(
                        prompt=history.observation(readings=False),
                        prediction=dict(
                            tokens=target["tokens"], probabilities=codes[step]["probabilities"][idx]
                        ),
                    )
                )
                history.append(command, records=results[build, stress])
            if (
                history.best[0].program != check["deployments"][name]
                or history.choice != check["local"][name]["choice"]
            ):
                raise ValueError("Changed blind deployment")
            yield dict(index=i, agent="blind_" + name, replies=replies, session=history.record())


def sessions(root, empty, models):
    for batch in assess.batches():
        entries = (
            dict(row, agent=credit_test.SLOTS[row["agent"]])
            for row in traces.gpt(root, batch, models)
        )
        yield f"credit-{batch[0]:03}", evaluations.sheet(entries, validator=audit)
    for indices in withhold.groups():
        yield (
            f"blind-{indices[0]:03}",
            evaluations.sheet(blind(empty, indices, models["reference"]), validator=audit),
        )


def deployments(root, empty, pins, books):
    controlled, held = books
    current, blind_pin = pins
    readings = []
    records = []
    for i, choice in enumerate(controlled["builds"]):
        other = held["builds"][i]
        if choice["opening"] != other["opening"]:
            raise ValueError("Different machine before repairs")
        _, a, b = repair.assignment(i)
        labels = credit_test.slot_builds(choice)
        for panel, stress in (("same", a), ("transfer", b)):
            full = assess.panel(root, current, i, panel, labels)
            missing, meta = withhold.test_session(empty, i, panel, held, blind_pin, None)
            if full["origin"] != meta["host"]:
                raise ValueError("Different deployment hosts")
            credit_test.agree([(full, labels), ({"results": missing}, other)])
            agents = {
                name: (choice[name], full["results"][k]) for k, name in credit_test.SLOTS.items()
            }
            for tag in withhold.NAMES:
                agents["blind_" + tag] = (other[tag], missing[tag])
            for agent, (v, rows) in agents.items():
                key = f"{panel}.{i:03}.{agent}"
                build = game.Build(*v)
                stats = game.report(rows)
                readings.append(
                    dict(
                        id=key,
                        index=i,
                        policy=agent,
                        panel=panel,
                        build=asdict(build),
                        installation=asdict(stress),
                        passed=stats["passed"],
                        grade=stats["grade"],
                    )
                )
                records.extend(archive.launches(key, 0, build, stress, rows, session.TEST))
    return dict(
        deployed=experience.table(evaluations.PANEL, readings),
        trials=experience.table(archive.LAUNCH, records),
    )
