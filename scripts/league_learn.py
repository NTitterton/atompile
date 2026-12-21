"""Fit the locked full-cycle policies and freeze choices on the original v1 five-action lists."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import check_league as audit
import cycle_panel as panel
import league_package as pack
import league_screen as inputs
import numpy as np
import placement_states as states
import portfolio
import torch
from safetensors.torch import load_file

from atompile.fetch import digest
from atompile.snapshot import Snapshot
from nanollm.gears import cycle_game, screen
from nanollm.gears.tournament import fingerprint
from nanollm.posttrain import cycle_policy as cp
from nanollm.posttrain import learn
from nanollm.posttrain.encode import save

ROOT = Path("runs/cycle-league")
FITS = "league-fits.json"
CHOICES = "league-choices.json"
AUDIT = "cycle-play-audit.json"


def variants(cfg):
    for branch in cfg["branches"]:
        for objective in cfg["objectives"]:
            yield branch, objective


def identity():
    return {
        p.name: digest(p)
        for p in [
            Path(__file__),
            *(Path(m.__file__) for m in (cp, learn, cycle_game, screen, inputs, states)),
        ]
    }


def views(records, features, dataset):
    positions = {e.id: j for j, e in enumerate(dataset.rows)}
    indexes = []
    output = []
    if len(positions) != len(dataset.rows) or list(records) != list(features):
        raise ValueError("Repeated prompts or changed feature order")
    for k, r in records.items():
        j = positions[k]
        ex = dataset.rows[j]
        if (
            ex.task != "drive"
            or set(ex.actions) != set(cp.ACTIONS)
            or json.loads(ex.details) != vars(r["brief"])
            or list(features[k]) != r["moves"]
        ):
            raise ValueError("Changed prompt or candidate order")
        output.append(
            cycle_game.ProposalSet(
                k,
                ex.prompt,
                tuple(r["moves"]),
                tuple(r["logp"]),
                tuple(tuple(screen.vector(features[k][c])) for c in r["moves"]),
            )
        )
        indexes.append(j)
    return output, indexes


def collect(a, role):
    if role not in ("play", "test"):
        raise ValueError("Expected self-play or test inputs")
    play = role == "play"
    take = inputs.train if play else inputs.testing
    spec, records, features, meta = take(a.reports)
    which = spec["training" if play else "test"]
    _, cfg = inputs.source.settings()
    archive = Snapshot(a.machines, sha256=cfg["machines"])
    states.CACHE = a.boundaries
    ds = states.features(archive, "drive", role)
    t, cert = states.recover(ds, "drive", role, a.states, archive.sha256)
    menus, idx = views(records, features, ds)
    if (
        cert["sha256"] != which["input"]
        or play
        and idx != list(range(len(ds.rows)))
        or not play
        and (len(ds.rows) != 960 or len(idx) != 96)
    ):
        raise ValueError("Unexpected GPT-OSS cache")
    observation = cp.Observations.from_views(menus, t["hidden"][idx])
    ranker = panel.read(a.reports / portfolio.SEAL)["weights"]
    info = dict(
        role=role,
        states=cert,
        measurements=fingerprint(meta),
        order=fingerprint(list(records)),
        requests=len(records),
        list_digest=fingerprint([list(v.codes) for v in menus]),
    )
    return spec, ranker, observation, info, records, features


def rewards(a, cfg, records, features):
    ref = panel.read(a.reports / pack.CERT)
    source = Snapshot(a.archive, sha256=ref["sha256"])
    review = panel.read(a.reports / AUDIT)
    if (
        review["sha256"] != source.sha256
        or review["episodes"] != 4800
        or review["matches"] != 120000
        or review["grades"] != 96000
        or review["motions"] != 27724
        or panel.read(source.root / "provenance/rule.json") != cycle_game.RULE
        or panel.read(source.root / "provenance/physics.json")["plan"]["context"]
        != review["motion_context"]
    ):
        raise ValueError("Unverified or different complete cycle data")
    rows = list(audit.verify.rows(source, "episodes"))
    if list(records) != [r["id"] for r in rows]:
        raise ValueError("Unexpected training games")
    audit.match_inputs(rows, records, features)
    x = np.array([cycle_game.delivery(r) for r in rows], dtype=np.float64)
    return cp.Feedback(x, cfg), dict(
        archive=source.sha256,
        review=digest(a.reports / AUDIT),
        observations=fingerprint(x.tolist()),
    )


def restore(path, certificate, branch, cfg, weights, seed):
    if digest(path) != certificate["sha256"]:
        raise ValueError("Changed fitted policy")
    network = cp.Policy(branch, cfg, weights, seed)
    network.load_state_dict(load_file(path), strict=True)
    if sum(p.numel() for p in network.parameters()) != certificate["parameters"] or not all(
        torch.isfinite(t).all() for t in network.state_dict().values()
    ):
        raise ValueError("Invalid fitted parameters")
    return network.eval()


def validate_arm(report, context, branch, objective, seed, cfg, n):
    curve = report["training"]
    batch = cfg["batch"]
    if (
        [r["epoch"] for r in curve] != list(range(1, cfg["epochs"] + 1))
        or report["context"] != context
        or report["branch"] != branch
        or report["objective"] != objective
        or report["seed"] != seed
        or any(
            r["updates"] * batch != n
            or r["duels"] != (n * cfg["group"] if objective == "duel" else 0)
            or not 0 <= r["same"] <= r["tied"] <= r["duels"]
            or not 0 <= r["wins"] <= r["duels"] - r["tied"]
            or not np.isfinite(list(r.values())).all()
            for r in curve
        )
    ):
        raise ValueError("Wrong policy or incomplete fit")


def train(a):
    spec, weights, x, info, records, features = collect(a, "play")
    cfg = spec["training"]
    feedback, grades = rewards(a, cfg, records, features)
    plan = dict(
        code=identity(),
        torch=str(torch.__version__),
        config=digest(inputs.CONFIG),
        train=info,
        source=grades,
    )
    context = fingerprint(plan)
    root = a.out / context
    panel.source.write_once(root / "plan.json", plan)
    reports = {}
    for branch, objective in variants(cfg):
        for seed in cfg["seeds"]:
            name = f"{branch}.{objective}.{seed}"
            path = root / (name + ".safetensors")
            meta = root / (name + ".json")
            if not meta.exists():
                network = cp.Policy(branch, cfg, weights, seed)
                curve = list(cp.run(network, x, feedback, objective, seed))
                receipt = dict(
                    context=context,
                    branch=branch,
                    objective=objective,
                    seed=seed,
                    parameters=sum(p.numel() for p in network.parameters()),
                    training=curve,
                )
                validate_arm(receipt, context, branch, objective, seed, cfg, len(x))
                save(network.state_dict(), path)
                panel.source.write_once(meta, dict(**receipt, sha256=digest(path)))
            rec = panel.read(meta)
            validate_arm(rec, context, branch, objective, seed, cfg, len(x))
            restore(path, rec, branch, cfg, weights, seed)
            reports[name] = rec
            print(name, rec["training"][-1]["greedy"], rec["sha256"], flush=True)
    result = dict(
        plan=plan,
        context=context,
        arms=reports,
        duels=sum(r["duels"] for v in reports.values() for r in v["training"]),
        updates=sum(r["updates"] for v in reports.values() for r in v["training"]),
    )
    panel.source.write_once(a.reports / FITS, result)
    print(context, len(reports), "fits", result["duels"], "duels", result["updates"], "updates")


def check_fit(folder):
    record = panel.read(folder / FITS)
    cfg = panel.read(inputs.CONFIG)["training"]
    plan = record["plan"]
    context = record["context"]
    if (
        context != fingerprint(plan)
        or plan["config"] != digest(inputs.CONFIG)
        or plan["code"] != identity()
        or plan["source"]["review"] != digest(folder / AUDIT)
        or plan["source"]["archive"] != panel.read(folder / pack.CERT)["sha256"]
        or plan["train"]["states"]["sha256"] != cfg["input"]
        or plan["train"]["measurements"] != fingerprint(panel.read(folder / inputs.TRAIN_SEAL))
        or set(record["arms"]) != {f"{b}.{o}.{s}" for b, o in variants(cfg) for s in cfg["seeds"]}
    ):
        raise ValueError("Changed recipe or training population")
    for b, o in variants(cfg):
        for seed in cfg["seeds"]:
            validate_arm(
                record["arms"][f"{b}.{o}.{seed}"],
                context,
                b,
                o,
                seed,
                cfg,
                plan["train"]["requests"],
            )
    if record["duels"] != sum(
        r["duels"] for v in record["arms"].values() for r in v["training"]
    ) or record["updates"] != sum(
        r["updates"] for v in record["arms"].values() for r in v["training"]
    ):
        raise ValueError("Inconsistent update counts")
    return record


def select(records, probabilities, cfg):
    choices = {}
    seen = set()
    for branch, objective in variants(cfg):
        prefix = f"{branch}.{objective}"
        p = []
        for seed in cfg["seeds"]:
            name = f"{prefix}.{seed}"
            seen.add(name)
            scores = np.asarray(probabilities[name], dtype=float)
            if scores.shape != (len(records), cycle_game.COUNT):
                raise ValueError("Incomplete probabilities")
            choices[name] = cp.combine([scores])
            p.append(scores)
        choices[prefix] = cp.combine(p)
    if seen != probabilities.keys():
        raise ValueError("Unexpected policy")
    return {
        k: {label: r["moves"][int(c[i])] for label, c in choices.items()}
        for i, (k, r) in enumerate(records.items())
    }


@torch.no_grad()
def predict(a):
    fits = check_fit(a.reports)
    plan = fits["plan"]
    root = a.out / fits["context"]
    if panel.read(root / "plan.json") != plan:
        raise ValueError("Different training run")
    spec, weights, x, info, records, _ = collect(a, "test")
    cfg = spec["training"]
    scores = {}
    for k, r in fits["arms"].items():
        net = restore(root / (k + ".safetensors"), r, r["branch"], cfg, weights, r["seed"])
        scores[k] = net(net.prepare(x)).exp().tolist()
    choices = select(records, scores, cfg)
    certificate = dict(
        fits=digest(a.reports / FITS),
        inputs=info,
        shortlist=spec["test"]["shortlist"],
        probabilities=scores,
        choices=choices,
        sha256=fingerprint(choices),
    )
    panel.source.write_once(a.choices or a.reports / CHOICES, certificate)
    print(certificate["sha256"], len(choices), "held-out requests", len(scores), "policies")


def check_inputs(a):
    for role in ("play", "test"):
        spec, weights, x, info, _, _ = collect(a, role)
        print(role, fingerprint(info), list(x.hidden.shape))
        if role != "play":
            continue
        cfg = spec["training"]
        with torch.no_grad():
            for kind in cfg["branches"]:
                model = cp.Policy(kind, cfg, weights, cfg["seeds"][0])
                start = model(model.prepare(x, fit=True))
                print(
                    kind,
                    len(start),
                    int((start.argmax(1) == 0).sum()),
                    sum(p.numel() for p in model.parameters()),
                    "parameters",
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("check", "train", "predict"))
    p.add_argument("--machines", type=Path, default=Path("artifacts/snapshots/v1/machines"))
    p.add_argument("--boundaries", type=Path, default=states.CACHE)
    p.add_argument("--states", type=Path, default=states.STATES)
    p.add_argument("--reports", type=Path, default=Path("reports"))
    p.add_argument("--archive", type=Path, default=pack.ARCHIVE)
    p.add_argument("--out", type=Path, default=ROOT)
    p.add_argument("--choices", type=Path)
    a = p.parse_args()
    if any(
        a.out.resolve().is_relative_to(d.resolve())
        for d in (a.machines, a.boundaries, a.states, a.reports, a.archive)
    ):
        p.error("Keep checkpoints separate from data and reports")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    {"train": train, "predict": predict, "check": check_inputs}[a.action](a)
