"""One interactive round of committed GPT-OSS proposals and an opposing tester."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from atompile.fetch import digest
from nanollm.gears.mount_report import compare_lock
from nanollm.gears.tournament import fingerprint, save
from nanollm.posttrain import backbone, encode, text
from nanollm.rival import game as g
from nanollm.rival import league, policy, program

from . import cache, generate, head, onpolicy, stream, study, supervised

FILES = (
    "opening.json.gz",
    "proposal.json.gz",
    "answers.json.gz",
    "actions.safetensors",
    "tester.safetensors",
    "adapter.safetensors",
    "optimizer.safetensors",
)


def cfg():
    return study.settings()["league"]


def begin():
    torch.set_num_threads(1)
    torch.manual_seed(cfg()["seed"])
    tester = policy.Tester().double()
    base = g.settings()["training"]
    opt = torch.optim.AdamW(
        tester.parameters(), lr=base["tester_lr"], weight_decay=base["decay"], foreach=False
    )
    parents = g.openings()
    if cfg()["lanes"] % len(parents):
        raise ValueError("Unbalanced initial designs")
    return tester, opt, parents * (cfg()["lanes"] // len(parents))


def challenge(tester, parents, step):
    seed = cfg()["seed"]
    if len(parents) != cfg()["lanes"] or step not in range(cfg()["rounds"]):
        raise ValueError("Unexpected generation or population")
    offers = [g.draw(seed, 0, step, i, count=cfg()["offers"]) for i in range(len(parents))]
    stresses, ids, prob = policy.choose(tester, parents, offers, seed, step)
    return league.candidates(offers, stresses, ids, prob), stresses, ids, prob


def launches(path, root, builds, stresses, pool):
    key = fingerprint(
        dict(origin=root, builds=[b.program for b in builds], stress=[s.vector for s in stresses])
    )
    if not path.exists():
        if pool is None:
            raise ValueError("Missing physical measurements")
        records = g.matches(pool, builds, stresses, cfg())
        league.store(path, dict(key=key, records=records))
    data = league.restore(path)
    if data["key"] != key:
        raise ValueError("Changed duties, lines or machines")
    return [
        g.check(b, s, cfg(), r) for b, s, r in zip(builds, stresses, data["records"], strict=True)
    ]


def slot_rewards(groups, children, proposals):
    width = cfg()["children"]
    lanes = cfg()["lanes"]
    if len(groups) != lanes or len(children) != len(proposals) or len(proposals) != lanes * width:
        raise ValueError("Incomplete trajectories")
    pay = policy.tensor([g.grade(r, training=True) for r in proposals]).reshape(lanes, width)
    status = [g.grade(r, training=True) for r in groups]
    winner = [int(np.argmax([a, *b])) for a, b in zip(status, pay.tolist(), strict=True)]
    return pay, status, winner


def promote(parents, children, winners):
    count = cfg()["children"]
    return [
        b if w == 0 else children[i * count + w - 1]
        for i, (w, b) in enumerate(zip(winners, parents, strict=True))
    ]


def replay_choices(choice, step):
    table = torch.tensor(choice["probabilities"], dtype=torch.float32)
    if table.shape != (cfg()["lanes"] * cfg()["children"], head.N_FIELDS, head.WORDS):
        raise ValueError("Unexpected action matrix")
    moves = [program.Edit.parse(s) for s in choice["codes"]]
    if len(moves) != len(table) or table[:, ~head.field_mask("cpu")].any():
        raise ValueError("Invalid grammar")
    for field in range(head.N_FIELDS):
        values = generate.draw(table[:, field], seed=cfg()["seed"], step=step, field=field)
        if values.tolist() != [m.values[field] for m in moves]:
            raise ValueError("Different conditional draw")
    return moves


def sample(folder, before, step, questions, current, *, net, codec, check):
    path = folder / "proposal.json.gz"
    states = folder / "actions.safetensors"
    key = fingerprint(dict(previous=before, step=step, inputs=questions))
    if not path.is_file():
        if net is None:
            raise ValueError("Missing action record")
        tape = generate.generate(
            net,
            codec,
            check,
            questions,
            ["live"] * len(questions),
            {"live": load_file(current)},
            draws=cfg()["children"],
            seed=cfg()["seed"],
            step=step,
            temperature=cfg()["temperature"],
            log=True,
        )
        encode.save(onpolicy.compact(tape, cfg()["children"]), states)
        league.store(
            path,
            dict(
                key=key,
                probabilities=tape.probabilities.tolist(),
                codes=tape.codes,
                lengths=tape.lengths.tolist(),
                states=digest(states),
            ),
        )
    data = league.restore(path)
    if data["key"] != key or data["states"] != digest(states):
        raise ValueError("Different conditioning data")
    return replay_choices(data, step), data


def replay_policy(
    folder, decision, net, codec, check, step, anchor, before, previous, rewards, diagnoses
):
    tape = onpolicy.expand(load_file(folder / "actions.safetensors"), cfg()["children"])
    if (
        decision["codes"] != tape.codes
        or decision["probabilities"] != tape.probabilities.tolist()
        or decision["lengths"] != tape.lengths.tolist()
    ):
        raise ValueError("Unexpected saved probabilities or actions")
    check(force=True)
    editor = head.build(net, codec, head.Tuning(**study.settings()["tuning"]))
    return onpolicy.learn(
        editor,
        tape,
        load_file(anchor),
        load_file(before),
        load_file(previous) if previous else None,
        step,
        rewards,
        diagnoses,
        check,
    )


def outcomes(opening, replies, parents, children, stresses, actions, diagnoses, winners):
    width = cfg()["children"]

    def common(items):
        return dict(
            launches=len(items) * 4,
            steps=sum(r["steps"] for a in items for r in a),
            passed=sum(r["admissible"] for a in items for r in a),
            score=float(np.mean([g.grade(a) for a in items])),
        )

    return dict(
        parent=common(opening),
        repairs=common(replies),
        retained=common(promote(opening, replies, winners)),
        promoted=sum(v > 0 for v in winners),
        changed=sum(t != parents[i // width] for i, t in enumerate(children)),
        correct_diagnoses=sum(m.fault == diagnoses[i // width] for i, m in enumerate(actions)),
        distinct=len(set(children)),
        stress=[s.vector for s in stresses],
    )


def fit_step(
    root,
    step,
    chain,
    anchor,
    parents,
    tester,
    opt,
    pool=None,
    *,
    net=None,
    codec=None,
    check=None,
    recompute=False,
):
    """A verifier needs the receipts and checkpoint files. Gradient replay additionally needs CUDA."""
    verify = pool is None
    folder = root / f"round-{step:03}"
    receipt = folder / "commit.json"
    if not verify:
        folder.mkdir(exist_ok=True)
    sealed = json.loads(receipt.read_bytes()) if receipt.is_file() else None
    if verify and sealed is None:
        raise ValueError("No committed update")
    if sealed is not None and (
        sealed["previous"] != chain or sealed["files"] != {f: digest(folder / f) for f in FILES}
    ):
        raise ValueError("Changed rollout or update checkpoint")
    config, stresses, ids, probs = challenge(tester, parents, step)
    opening = launches(
        folder / "opening.json.gz", chain, parents, stresses, None if sealed else pool
    )
    questions = [
        program.describe(b, s, records)
        for b, s, records in zip(parents, stresses, opening, strict=True)
    ]
    diagnoses = [program.diagnosis(records) for records in opening]
    previous = root / f"round-{step - 1:03}"
    before = previous / "adapter.safetensors" if step else anchor
    state = previous / "optimizer.safetensors" if step else None
    actions, decision = sample(
        folder,
        chain,
        step,
        questions,
        before,
        net=None if sealed else net,
        codec=codec,
        check=check,
    )
    width = cfg()["children"]
    children = [move.apply(parents[i // width]) for i, move in enumerate(actions)]
    replies = launches(
        folder / "answers.json.gz",
        chain,
        children,
        [s for s in stresses for _ in range(width)],
        None if sealed else pool,
    )
    pay, status, chosen = slot_rewards(opening, children, replies)
    retained = promote(parents, children, chosen)
    t_report = policy.learn_tester(ids, probs, pay, tester, opt)
    result = outcomes(opening, replies, parents, children, stresses, actions, diagnoses, chosen)
    details = dict(
        step=step,
        selected=config,
        parents=[v.program for v in parents],
        open_rewards=status,
        diagnoses=diagnoses,
        candidates=[v.program for v in children],
        rewards=pay.tolist(),
        winners=chosen,
        retained=[v.program for v in retained],
        tester=t_report,
        results=result,
    )
    if sealed:
        compare_lock(sealed["round"], details)
        saved = load_file(folder / "tester.safetensors")
        live = tester.state_dict()
        if set(saved) != set(live) or not all(
            torch.allclose(saved[k], live[k], rtol=1e-9, atol=1e-10) for k in live
        ):
            raise ValueError("Challenger parameters disagree")
    if sealed is None or recompute:
        report, weights, optimizer = replay_policy(
            folder, decision, net, codec, check, step, anchor, before, state, pay, diagnoses
        )
        if sealed:
            compare_lock(sealed["designer"], report)
            for file, tensors in (("adapter", weights), ("optimizer", optimizer)):
                saved = load_file(folder / (file + ".safetensors"))
                if set(saved) != set(tensors) or not all(
                    torch.equal(saved[k], v) for k, v in tensors.items()
                ):
                    raise ValueError(f"Gradient replay did not recover the exact {file}")
        else:
            encode.save(weights, folder / "adapter.safetensors")
            encode.save(optimizer, folder / "optimizer.safetensors")
            encode.save(tester.state_dict(), folder / "tester.safetensors")
            sealed = dict(
                previous=chain,
                round=details,
                designer=report,
                files={f: digest(folder / f) for f in FILES},
            )
            save(receipt, sealed)
    return retained, digest(receipt), sealed


def recipe(anchor):
    return dict(
        initial=digest(anchor),
        game=league.identity(),
        run=study.PIN,
        source=study.identity(
            [head, supervised, generate, onpolicy, program, encode, cache, stream, backbone, text]
        ),
        block=digest(Path(__file__).with_name("blocks.py")),
        packed=digest(Path(backbone.__file__).with_name("packed.py")),
        procedure=digest(Path(__file__)),
    )


def train(
    root,
    anchor,
    *,
    pool=None,
    net=None,
    codec=None,
    check=None,
    reserve=10,
    limit=None,
    recompute=False,
):
    verify = pool is None
    if (not verify or recompute) and (net is None or codec is None or check is None):
        raise ValueError("The live adapter is required for updates")
    if limit is not None and not 1 <= limit <= cfg()["rounds"]:
        raise ValueError("Unexpected update count")
    path = root / "origin.json"
    experiment = recipe(anchor)
    if verify:
        original = json.loads(path.read_bytes())
        league.consistent(original["game"])
        experiment["game"] = original["game"]
    league.ensure(path, experiment, verify=verify)
    chain = digest(path)
    tester, opt, parents = begin()
    reports = []
    for step in range(limit or cfg()["rounds"]):
        if not verify:
            cache.budget(root, reserve, 220_000_000)
        parents, chain, proof = fit_step(
            root,
            step,
            chain,
            anchor,
            parents,
            tester,
            opt,
            pool,
            net=net,
            codec=codec,
            check=check,
            recompute=recompute,
        )
        detail = proof["round"]["results"]
        reports.append(
            dict(
                index=step,
                seal=chain,
                designer=proof["designer"],
                tester=proof["round"]["tester"],
                outcomes=detail,
            )
        )
        print(
            "Round",
            step + 1,
            "parent",
            round(detail["parent"]["score"], 5),
            "repairs",
            round(detail["repairs"]["score"], 5),
            "promotions",
            detail["promoted"],
            "seal",
            chain,
            flush=True,
        )
    if len(reports) != cfg()["rounds"]:
        return
    n = sum(v["outcomes"][s]["launches"] for v in reports for s in ("parent", "repairs"))
    if n != cfg()["rounds"] * cfg()["lanes"] * (cfg()["children"] + 1) * 4:
        raise ValueError("Unexpected simulator budget")
    final = root / f"round-{len(reports) - 1:03}" / "adapter.safetensors"
    summary = dict(
        recipe=digest(path),
        rounds=reports,
        launches=n,
        final=[b.program for b in parents],
        adapter=digest(final),
        protocol=study.PIN,
    )
    league.ensure(root / "league.json", summary, verify=verify)
    return summary
