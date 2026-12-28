"""Online torque training and matched controls. Replay every physical choice on CPU."""

from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors.torch import load_file

from atompile.fetch import digest
from nanollm.gears.mount_report import compare_lock
from nanollm.gears.tournament import fingerprint, save
from nanollm.posttrain import encode
from nanollm.rival import game, league, policy

from . import cache, contest, experience, generate, onpolicy, study, supervised
from . import designer_control as control
from . import motor_game as g

DATA = control.DATA
WEIGHTS = ("adapter.safetensors", "optimizer.safetensors")
read = control.read


def recipe(arm):
    cfg = g.settings()
    if arm not in g.ARMS:
        raise ValueError("Unknown torque search")
    return dict(
        protocol=g.PIN,
        arm=arm,
        anchor=None if arm == "known" else cfg["anchor"],
        host=g.motor.host(),
        simulator=g.motor.sources(),
        editor=study.identity([g, onpolicy, encode, supervised, control]),
        base={
            k: v for k, v in control.recipe("frozen").items() if k in ("modules", "block", "packed")
        },
        source=digest(Path(__file__)),
    )


def origin(root, arm, *, verify):
    spec = recipe(arm)
    path = root / arm / "origin.json"
    if verify:
        host = read(path)["host"]
        league.consistent(host["launch"])
        spec["host"] = host
    league.ensure(path, spec, verify=verify)
    return digest(path)


def validate_seal(folder, arm, chain, *, portable=False):
    stored = read(folder / "commit.json")
    files = stored["files"]
    names = (*DATA, *WEIGHTS) if arm == "motor" else DATA
    if (
        stored["previous"] != chain
        or stored["arm"] != arm
        or set(files) != set(names)
        or any(digest(folder / k) != files[k] for k in names if not portable or k in DATA)
        or (stored["designer"] is None) != (arm != "motor")
        or stored["gradient_replays"] != int(arm == "motor")
    ):
        raise ValueError("Altered decision, trajectory or update")
    return stored


def update(
    folder, tape, decision, step, anchor, before, state, rewards, diagnoses, *, net, codec, check
):
    """Compare two independent optimizer reconstructions before releasing the hidden states."""

    def learn():
        return contest.replay_policy(
            tape, decision, net, codec, check, step, anchor, before, state, rewards, diagnoses
        )

    summary, factors, optimizer = learn()
    for name, values in zip(WEIGHTS, (factors, optimizer), strict=True):
        encode.save(values, folder / name)
    del factors, optimizer
    replay, repeat, moments = learn()
    compare_lock(summary, replay)
    for name, values in zip(WEIGHTS, (repeat, moments), strict=True):
        stored = load_file(folder / name)
        if set(stored) != set(values) or any(
            not torch.equal(stored[k], v) for k, v in values.items()
        ):
            raise ValueError(f"Could not reproduce {name} before closing the round")
    return summary


def online(folder, scratch, key, chain, step, prompts, before, *, net, codec, check):
    path = folder / DATA[1]
    if scratch is not None:
        _, draws = contest.sample(
            Path(scratch), chain, step, prompts, before, net=net, codec=codec, check=check
        )
        league.store(path, draws)
    decision = league.restore(path)
    if (
        decision["key"] != key
        or len(decision["states"]) != 64
        or codec is not None
        and decision["lengths"]
        != generate.context(codec, prompts)[1].repeat_interleave(contest.cfg()["children"]).tolist()
    ):
        raise ValueError("Changed policy inputs")
    return experience.action_check(decision, step), decision


def summarize(opening, replies, parents, children, stresses, actions, diagnoses, selected, pay):
    summary = contest.outcomes(
        opening, replies, parents, children, stresses, actions, diagnoses, selected
    )
    retained = contest.promote(opening, replies, selected)
    width = contest.cfg()["children"]
    summary.update(
        identical=sum(
            len(set(children[k : k + width])) == 1 for k in range(0, len(children), width)
        ),
        varied=sum(len(set(group)) > 1 for group in pay.tolist()),
        improved=sum(game.grade(t) > game.grade(b) for b, t in zip(opening, retained, strict=True)),
        completed=sum(all(v["admissible"] for v in row) for row in retained),
    )
    return summary


def play(
    root,
    arm,
    step,
    chain,
    parents,
    tester,
    opt,
    *,
    pool,
    anchor=None,
    net=None,
    codec=None,
    check=None,
    portable=False,
    contacts=False,
):
    folder = root / arm / f"round-{step:03}"
    commit = folder / "commit.json"
    sealed = commit.is_file()
    if sealed:
        record = validate_seal(folder, arm, chain, portable=portable)
        pool = None
    elif pool is None:
        raise ValueError("Missing round")
    else:
        folder.mkdir(exist_ok=True)
    offers, stresses, ids, prob = contest.challenge(tester, parents, step)
    opening = g.launches(folder / DATA[0], chain, parents, stresses, pool, contacts=contacts)
    prompts = [g.describe(b, s, z) for b, s, z in zip(parents, stresses, opening, strict=True)]
    diagnoses = [g.diagnosis(r) for r in opening]
    key = fingerprint(dict(previous=chain, step=step, inputs=prompts))
    width = contest.cfg()["children"]
    live = arm == "motor" and not sealed
    previous = folder.parent / f"round-{step - 1:03}"
    before = previous / WEIGHTS[0] if step else anchor
    state = previous / WEIGHTS[1] if step else None
    with TemporaryDirectory(dir=folder) if live else nullcontext() as scratch:
        if arm == "motor":
            actions, draws = online(
                folder,
                scratch,
                key,
                chain,
                step,
                prompts,
                before,
                net=net,
                codec=codec,
                check=check,
            )
        else:
            actions, draws = control.sample(
                arm,
                step,
                parents,
                prompts,
                diagnoses,
                key,
                folder / DATA[1],
                codec=codec,
                net=net,
                anchor=anchor,
                check=check,
            )
        children = [a.apply(parents[i // width]) for i, a in enumerate(actions)]
        replies = g.launches(
            folder / DATA[2],
            chain,
            children,
            [s for s in stresses for _ in range(width)],
            pool,
            contacts=contacts,
        )
        pay, status, winners = contest.slot_rewards(
            [g.project(r) for r in opening], children, [g.project(r) for r in replies]
        )
        retained = contest.promote(parents, children, winners)
        info = dict(
            step=step,
            selected=offers,
            parents=[b.program for b in parents],
            open_rewards=status,
            diagnoses=diagnoses,
            candidates=[b.program for b in children],
            rewards=pay.tolist(),
            winners=winners,
            retained=[b.program for b in retained],
            tester=policy.learn_tester(ids, prob, pay, tester, opt),
            results=summarize(
                opening, replies, parents, children, stresses, actions, diagnoses, winners, pay
            ),
        )
        if sealed:
            compare_lock(record["round"], info)
        else:
            metrics = None
            if live:
                metrics = update(
                    folder,
                    Path(scratch),
                    draws,
                    step,
                    anchor,
                    before,
                    state,
                    pay,
                    diagnoses,
                    net=net,
                    codec=codec,
                    check=check,
                )
            files = (*DATA, *WEIGHTS) if live else DATA
            save(
                commit,
                dict(
                    previous=chain,
                    arm=arm,
                    round=info,
                    designer=metrics,
                    gradient_replays=int(live),
                    files={k: digest(folder / k) for k in files},
                ),
            )
            record = validate_seal(folder, arm, chain)
    context = dict(
        round=record["round"],
        messages=prompts,
        sampled=draws,
        parents=parents,
        stresses=stresses,
        opening=opening,
        children=children,
        replies=replies,
        advantage=policy.advantages(pay).tolist(),
    )
    return retained, digest(commit), record, context


def run(
    arm,
    root=g.ROOT,
    *,
    pool=None,
    net=None,
    codec=None,
    check=None,
    anchor=None,
    reserve=10,
    limit=None,
    emit=None,
    portable=False,
    contacts=False,
):
    """Reuse the first Motor round in Frozen without copying its actions or private files."""
    verify = pool is None
    cfg = g.settings()["search"]
    n = cfg["rounds"] if limit is None else limit
    if (
        arm not in g.ARMS
        or type(n) is not int
        or not 1 <= n <= cfg["rounds"]
        or portable
        and not verify
    ):
        raise ValueError("Invalid arm, limit or request to train from a portable record")
    if not verify and (
        not 1 <= reserve <= 1e5
        or codec is None
        or arm != "known"
        and (anchor is None or digest(anchor) != g.settings()["anchor"])
        or (arm == "motor" or arm == "frozen" and n > 1)
        and (net is None or check is None)
    ):
        raise ValueError("Expected the approved training inputs and disk budget")
    folder = root / arm
    if not verify:
        folder.mkdir(parents=True, exist_ok=True)
    initial = origin(root, arm, verify=verify)
    chain = initial
    tester, opt, parents = contest.begin()
    rounds = []
    for step in range(n):
        shared = arm == "frozen" and step == 0
        if not verify:
            cache.budget(folder, reserve, 220_000_000 if arm == "motor" else 32_000_000)
        parents, seal, record, data = play(
            root,
            "motor" if shared else arm,
            step,
            origin(root, "motor", verify=True) if shared else chain,
            parents,
            tester,
            opt,
            pool=None if shared else pool,
            net=net,
            codec=codec,
            check=check,
            anchor=anchor,
            portable=portable,
            contacts=contacts,
        )
        chain = fingerprint(dict(origin=initial, shared=seal)) if shared else seal
        if emit is not None:
            emit(step, data)
        result = record["round"]["results"]
        rounds.append(
            dict(
                index=step,
                seal=seal,
                designer=record["designer"] if arm == "motor" else None,
                tester=record["round"]["tester"],
                outcomes=result,
            )
        )
        if not verify:
            print(
                arm,
                step + 1,
                "of",
                n,
                "promoted",
                result["promoted"],
                "improved",
                result["improved"],
                "retained",
                round(result["retained"]["score"], 5),
                flush=True,
            )
    if len(rounds) != cfg["rounds"]:
        return None
    launches = sum(v["outcomes"][k]["launches"] for v in rounds for k in ("parent", "repairs"))
    if launches != cfg["launches"]:
        raise ValueError("Different training budgets")
    adapter = None if arm == "known" else g.settings()["anchor"]
    if arm == "motor":
        adapter = record["files"][WEIGHTS[0]]
    summary = dict(
        protocol=g.PIN,
        arm=arm,
        origin=initial,
        rounds=rounds,
        launches=launches,
        new_launches=launches - (cfg["shared"] if arm == "frozen" else 0),
        final=[b.program for b in parents],
        adapter=adapter,
    )
    league.ensure(folder / "summary.json", summary, verify=verify)
    return summary
