"""Portable two-step repair sessions. Recover the actual prompt before each attempt."""

from __future__ import annotations

from nanollm.gears.tournament import fingerprint
from nanollm.rival import game, league, repair
from nanollm.rival.session import LIMIT, MODE, Session

from . import assess


def condition(policy, index, step, history):
    if policy in assess.names():
        return history.observation()
    if policy in repair.LANGUAGE:
        b, records = history.current
        return repair.query(policy, index, step, b, history.installation, records)["prompt"]
    if policy not in repair.plan()["arms"]:
        raise ValueError("Unknown repair policy")
    return None


def audit(data, *, eligible=None):
    """Validate the supplied design history, six-field grammar and decision rule."""
    index, agent = data["index"], data["agent"]
    if eligible is None:
        eligible = range(assess.cfg()["sessions"])
    start, stress, _ = repair.assignment(index)
    trace = Session.replay(data["session"])
    if (
        (start, stress) != (trace.first, trace.installation)
        or not trace.finished
        or agent in assess.names()
        and index not in eligible
    ):
        raise ValueError("Unexpected starting assembly or incomplete repair")
    replay = Session(stress, start, trace.initial)
    for step, (reply, candidate) in enumerate(
        zip(data["replies"], data["session"]["candidates"][1:], strict=True)
    ):
        prompt = condition(agent, index, step, replay)
        if prompt != reply["prompt"]:
            raise ValueError("Unexpected observations")
        code = candidate["edit"]
        q = reply["prediction"]
        if agent in assess.names():
            out = dict(
                conditioning=fingerprint(dict(prompts=[prompt], policies=[agent])),
                probabilities=[q["probabilities"]],
                tokens=[q["tokens"]],
                codes=[code],
            )
            assess.verify_greedy(out, [prompt], [agent])
        elif agent in repair.LANGUAGE:
            if repair.validate(q) != code:
                raise ValueError("Different language model answer")
        elif q is not None:
            raise ValueError("Unexpected inference record for analytical or geometric control")
        replay.append(code, records=candidate["measurements"])
    return trace


def finish(index, policy, history, replies, expected, *, eligible=None):
    data = dict(index=index, agent=policy, session=history.record(), replies=replies)
    chosen = audit(data, eligible=eligible)
    if (
        chosen.best[0].program != expected["build"]
        or chosen.choice != expected["choice"]
        or [row["summary"]["grade"] for row in chosen.entries()] != expected["scores"]
    ):
        raise ValueError("Changed scores, tie-breaking or selected geometry")
    return data


def measurements(path):
    data = league.restore(path)
    return {
        (game.Build(*b), game.Installation(*s)): group
        for (b, s), group in zip(data["where"]["pairs"], data["records"], strict=True)
    }


def gpt(root, batch, origin, *, eligible=None):
    """Recover every proposal, including those which lost to a previous build."""
    proof = assess.repairs(root, batch, origin)
    folder = root / "choices" / f"batch-{batch[0]:03}"
    openings = measurements(folder / "initial.json.gz")
    tasks = {}
    answers = {}
    keys = [(i, k) for i in batch for k in assess.names()]
    previous = dict(zip(batch, proof["records"], strict=True))
    for i, k in keys:
        parent, stress, _ = repair.assignment(i)
        if previous[i]["index"] != i:
            raise ValueError("Wrong session order")
        tasks[i, k] = Session(stress, parent, openings[parent, stress])
        answers[i, k] = []
    for step in range(LIMIT):
        reply = league.restore(folder / f"answers-{step}.json.gz")
        tested = measurements(folder / f"edits-{step}.json.gz")
        for j, (i, k) in enumerate(keys):
            command = reply["codes"][j]
            history = tasks[i, k]
            prompt = condition(k, i, step, history)
            answers[i, k].append(
                dict(
                    prompt=prompt,
                    prediction=dict(
                        tokens=reply["tokens"][j], probabilities=reply["probabilities"][j]
                    ),
                )
            )
            b, old = history.current
            update = game.Build(*previous[i]["arms"][k]["turns"][step]["build"])
            history.append(
                command, records=old if update == b else tested[update, history.installation]
            )
    for i, k in keys:
        expected = previous[i]["arms"][k]
        yield finish(i, k, tasks[i, k], answers[i, k], expected, eligible=eligible)


def controls(root, index):
    proof = repair.session(root, index)
    path = root / "fit" / f"session-{index:03}"
    build, stress, _ = repair.assignment(index)
    opening = league.restore(path / "initial.json.gz")["results"]
    for label in repair.plan()["arms"]:
        history = Session(stress, build, opening)
        replies = []
        expected = proof["arms"][label]
        for step, turn in enumerate(expected["turns"]):
            replies.append(
                dict(prompt=condition(label, index, step, history), prediction=turn["generation"])
            )
            group = history.current[1]
            if turn["changed"]:
                group = league.restore(path / f"{label}-{step}.trial.json.gz")["results"]
            history.append(turn["used"], records=group)
        yield finish(index, label, history, replies, expected)


def verify_settings():
    if repair.N_STEPS != LIMIT or any(repair.plan()["select"][k] != v for k, v in MODE.items()):
        raise ValueError("Unexpected session protocol")
    seen = set(assess.names())
    if seen.intersection(repair.plan()["arms"]):
        raise ValueError("Policy name conflict")
