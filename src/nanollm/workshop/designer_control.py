"""A controlled search for permanent machines, with learning disabled for the designer."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import torch
from safetensors.torch import load_file

from atompile.fetch import digest
from nanollm.gears.mount_report import compare_lock
from nanollm.gears.tournament import fingerprint, save
from nanollm.posttrain import backbone, text
from nanollm.rival import game, league, policy, program

from . import cache, contest, experience, generate, head, stream, study

PIN = "fd1a4d5842e0c2ff2ef83a36a53bebbca3aaf3ac3423fb083b8e581228b50300"
CONFIG = game.ROOT / "configs/designer-control.json"
ROOT = Path("runs/designer-control")
REFERENCE = study.ROOT / "league"
ARMS = ("local", "known", "frozen")
DATA = ("opening.json.gz", "proposal.json.gz", "answers.json.gz")
REPORTS = Path("reports")


def read(path):
    return json.loads(path.read_bytes())


@lru_cache(maxsize=1)
def settings():
    if digest(CONFIG) != PIN:
        raise ValueError("Different designer comparison")
    spec = read(CONFIG)
    search = spec["search"]
    cfg = contest.cfg()
    per = cfg["lanes"] * (1 + cfg["children"]) * 4
    if (
        spec["study"] != study.PIN
        or any(search[k] != cfg[k] for k in ("seed", "lanes", "rounds", "offers"))
        or search["candidates"] != cfg["children"]
        or set(search["arms"]) != {"online", *ARMS}
        or search["launches"] != per * cfg["rounds"]
        or search["new_launches"] != per * (len(ARMS) * cfg["rounds"] - 1)
    ):
        raise ValueError("Unequal simulator budget")
    for name, pin in spec["inputs"].items():
        if digest(REPORTS / (name + ".json")) != pin:
            raise ValueError("Different trained controls")
    return spec


def output(arm):
    if arm not in ARMS:
        raise ValueError("Unknown arm")
    return REPORTS / f"designer-{arm}.json"


def original():
    spec = settings()
    source = read(REPORTS / "repair-league.json")
    if (
        source["protocol"] != study.PIN
        or source["launches"] != spec["search"]["launches"]
        or source["rounds"][0]["seal"] != spec["shared"]
    ):
        raise ValueError("Different reference league")
    return source


def mutation(arm, step, parents, diagnoses):
    """The two non-language controls use identical local mounting distributions and uniforms."""
    if arm not in ("known", "local"):
        raise ValueError("A language policy is required for this arm")
    cfg = contest.cfg()
    if (
        len(parents) != cfg["lanes"]
        or len(diagnoses) != len(parents)
        or not 0 <= step < cfg["rounds"]
    ):
        raise ValueError("Incomplete search round")
    axes = program.domains()
    parts = torch.tensor([[axes[1].index(p.driver), axes[2].index(p.follower)] for p in parents])
    probs = torch.zeros((len(parts), head.N_FIELDS, head.WORDS), dtype=torch.float32)
    probs[torch.arange(len(parts)), 0, diagnoses] = 1.0
    for field, weights in enumerate(policy.local(parts), 1):
        if arm == "known" and field in (1, 2):
            probs[:, field, 0 if field == 1 else 59] = 1.0
        else:
            probs[:, field, list(axes[field])] = weights.float()
    probs = probs.repeat_interleave(cfg["children"], dim=0)
    values = torch.stack(
        [
            generate.draw(probs[:, i], seed=cfg["seed"], step=step, field=i)
            for i in range(head.N_FIELDS)
        ],
        1,
    )
    return dict(
        codes=[str(program.Edit(*v)) for v in values.tolist()], probabilities=probs.tolist()
    )


def sample(arm, step, parents, prompts, diagnoses, key, path, *, codec, net, anchor, check):
    cfg = contest.cfg()
    fixed = arm == "frozen"
    scripted = None if fixed else mutation(arm, step, parents, diagnoses)
    counts = None
    if codec is not None:
        _, lengths = generate.context(codec, prompts)
        counts = lengths.repeat_interleave(cfg["children"]).tolist()
    if not path.exists():
        if counts is None:
            raise ValueError("Missing proposal record")
        if fixed:
            if net is None or digest(anchor) != settings()["anchor"]:
                raise ValueError("Expected the unmodified supervised 120B designer")
            tape = generate.generate(
                net,
                codec,
                check,
                prompts,
                ["live"] * len(parents),
                {"live": load_file(anchor)},
                draws=cfg["children"],
                seed=cfg["seed"],
                step=step,
                temperature=cfg["temperature"],
                log=True,
            )
            if tape.lengths.tolist() != counts:
                raise ValueError("Changed lengths during generation")
            proposal = dict(codes=tape.codes, probabilities=tape.probabilities.tolist())
        else:
            proposal = scripted
        league.store(path, dict(key=key, lengths=counts, **proposal))
    data = league.restore(path)
    if (
        data["key"] != key
        or counts is not None
        and data["lengths"] != counts
        or scripted is not None
        and data != dict(key=key, lengths=data["lengths"], **scripted)
    ):
        raise ValueError("Different parent observations, prompts or scripted actions")
    return experience.action_check(data, step), data


def shared(source, parents, tester, opt):
    first = source / "round-000" / "commit.json"
    trial = original()
    if digest(first) != settings()["shared"]:
        raise ValueError("The shared step changed")
    retained, chain, brief, _, context = experience.replay(
        source, 0, trial["recipe"], parents, tester, opt
    )
    compare_lock(trial["rounds"][0], brief)
    return retained, chain, context


def round_of_play(
    folder, arm, step, parents, chain, tester, opt, *, pool, net, codec, anchor, check
):
    commit = folder / "commit.json"
    prior = read(commit) if commit.is_file() else None
    if prior is None and pool is None:
        raise ValueError("Incomplete round")
    if prior is not None:
        if prior["previous"] != chain or prior["files"] != {k: digest(folder / k) for k in DATA}:
            raise ValueError("Changed round evidence")
        pool = None
    else:
        folder.mkdir(exist_ok=True)
    offers, conditions, ids, probs = contest.challenge(tester, parents, step)
    opening = contest.launches(folder / DATA[0], chain, parents, conditions, pool)
    prompts = [
        program.describe(b, s, r) for b, s, r in zip(parents, conditions, opening, strict=True)
    ]
    diagnoses = [program.diagnosis(group) for group in opening]
    key = fingerprint(dict(previous=chain, step=step, inputs=prompts))
    actions, draws = sample(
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
    width = contest.cfg()["children"]
    children = [a.apply(parents[i // width]) for i, a in enumerate(actions)]
    replies = contest.launches(
        folder / DATA[2], chain, children, [s for s in conditions for _ in range(width)], pool
    )
    pay, status, winners = contest.slot_rewards(opening, children, replies)
    retained = contest.promote(parents, children, winners)
    metrics = contest.outcomes(
        opening, replies, parents, children, conditions, actions, diagnoses, winners
    )
    details = dict(
        step=step,
        selected=offers,
        parents=[b.program for b in parents],
        open_rewards=status,
        diagnoses=diagnoses,
        candidates=[b.program for b in children],
        rewards=pay.tolist(),
        winners=winners,
        retained=[b.program for b in retained],
        tester=policy.learn_tester(ids, probs, pay, tester, opt),
        results=metrics,
    )
    if prior is None:
        save(
            commit, dict(previous=chain, files={k: digest(folder / k) for k in DATA}, round=details)
        )
    else:
        compare_lock(prior["round"], details)
        details = prior["round"]
    context = dict(
        round=details,
        messages=prompts,
        sampled=draws,
        parents=parents,
        stresses=conditions,
        opening=opening,
        children=children,
        replies=replies,
        advantage=policy.advantages(pay).tolist(),
    )
    return retained, digest(commit), context


def recipe(arm):
    spec = settings()
    return dict(
        protocol=PIN,
        arm=arm,
        anchor=spec["anchor"] if arm == "frozen" else None,
        game=league.identity(),
        modules=study.identity(
            [contest, experience, generate, head, cache, program, policy, stream, backbone, text]
        ),
        source=digest(Path(__file__)),
        block=digest(Path(__file__).with_name("blocks.py")),
        packed=digest(Path(backbone.__file__).with_name("packed.py")),
    )


def run(
    arm,
    root=ROOT,
    source=REFERENCE,
    *,
    pool=None,
    net=None,
    codec=None,
    check=None,
    anchor=None,
    reserve=10,
    limit=None,
    emit=None,
):
    """A CPU replay reconstructs the entire live tester, without private states or a tokenizer."""
    verify = pool is None
    folder = root / arm
    cfg = contest.cfg()
    if arm not in ARMS or limit is not None and not 1 <= limit <= cfg["rounds"]:
        raise ValueError("Invalid arm or length")
    spec = recipe(arm)
    if anchor is not None and digest(anchor) != spec["anchor"]:
        raise ValueError("A frozen arm must keep its initial adapter")
    if not verify:
        folder.mkdir(parents=True, exist_ok=True)
    origin = folder / "origin.json"
    if verify:
        original_host = read(origin)["game"]
        league.consistent(original_host)
        spec["game"] = original_host
    league.ensure(origin, spec, verify=verify)
    identity = digest(origin)
    tester, optimizer, parents = contest.begin()
    chain = identity
    rounds = []
    for step in range(limit or cfg["rounds"]):
        if not verify:
            cache.budget(folder, reserve, 32_000_000)
        if step == 0 and arm == "frozen":
            parents, seal, context = shared(source, parents, tester, optimizer)
            chain = fingerprint(dict(origin=identity, shared=seal))
        else:
            parents, seal, context = round_of_play(
                folder / f"round-{step:03}",
                arm,
                step,
                parents,
                chain,
                tester,
                optimizer,
                pool=pool,
                net=net,
                codec=codec,
                anchor=anchor,
                check=check,
            )
            chain = seal
        if emit is not None:
            emit(step, context)
        info = context["round"]
        result = info["results"]
        rounds.append(dict(index=step, seal=seal, tester=info["tester"], outcomes=result))
        if not verify:
            print(arm, step + 1, "of", cfg["rounds"], "promoted", result["promoted"], flush=True)
    if len(rounds) != cfg["rounds"]:
        return None
    launches = sum(
        row["outcomes"][who]["launches"] for row in rounds for who in ("parent", "repairs")
    )
    if launches != settings()["search"]["launches"]:
        raise ValueError("Missing physical measurements")
    result = dict(
        protocol=PIN,
        arm=arm,
        origin=identity,
        adapter=spec["anchor"],
        rounds=rounds,
        launches=launches,
        final=[b.program for b in parents],
    )
    league.ensure(folder / "summary.json", result, verify=verify)
    return result
