"""Supervise and play using only prompt states and fixed estimates from the contact scans."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cycle_trials as tables
import fit_turns as fit
import log_surface as log
import numpy as np
import torch
import turn_store as store
from safetensors.torch import load_file

from atompile.fetch import atomic_json, digest
from atompile.snapshot import Snapshot
from nanollm.gears import turn_arrays as ta

policy = fit.policy
METHODS = ("original", "log")
STAGES = {"train": "sft", "play": "league"}
FITS = "scan-fit.json"
CSV = "scan-choices.csv.gz"
STATES = Path("reports/full-states.json")


def settings():
    registered = log.protocol()
    if (
        registered["policy"] != fit.CONFIG
        or digest(store.POLICY) != fit.CONFIG
        or digest(STATES) != registered["prompts"]
        or tuple(registered["comparisons"]["method"]) != METHODS
    ):
        raise ValueError("Different policy, state records or comparison")
    return store.settings()


def inputs(folder, cache):
    """Only prompts and fixed final states, even for the two optimization roles."""
    manifest = json.loads(STATES.read_bytes())
    state, requests = {}, {}
    seen = set()
    for role in ta.ROLES:
        expected = manifest["roles"][role]
        frames = {}
        for name in ("prompts", "states"):
            want = expected[name]
            table = (
                ta.read(folder, role, name)
                if folder is not None
                else store.load(cache, role, name, want)
            )
            if len(table) != want["rows"] or any(
                v != want[k] for k, v in store.info(table, name).items()
            ):
                raise ValueError("Different cached inputs")
            frames[name] = table
        rows = frames["prompts"].to_pylist()
        ids = [q["id"] for q in rows]
        if seen.intersection(ids) or any(ta.fingerprint(q["prompt"]) != q["id"] for q in rows):
            raise ValueError("Repeated or inconsistent request")
        seen.update(ids)
        state[role] = policy.Inputs.read(frames["states"], ids)
        requests[role] = ([log.fe.encoding.parse(q["prompt"]) for q in rows], ids)
    return state, requests


def schedule(table, requests):
    games = {}
    records = {}
    for role in STAGES:
        ok, y = table.predict(requests[role][0])
        if y.shape != (ta.SIZES[role], ta.N, 4) or y[~ok].any():
            raise ValueError("Expected every action and its four estimated grades")
        games[role] = policy.Outcomes(y)
        records[role] = dict(
            passes=int(ok.sum()),
            complete=int(ok.all(-1).sum()),
            grades=int(ok.size),
            outcomes=ta.array_key(y),
            status=ta.array_key(ok),
        )
    return games, records


def models(root, training, scale, cfg, role):
    for seed in cfg["seeds"]:
        ref = training[str(seed)][role]
        path = root / f"{role}-{seed}.safetensors"
        if ref["file"] != path.name or digest(path) != ref["sha256"]:
            raise ValueError("Changed scan-trained weights")
        net = policy.initialize(cfg, seed, scale)
        net.load_state_dict(load_file(path), strict=True)
        if any(not torch.isfinite(z).all() for z in net.parameters()):
            raise ValueError("Invalid checkpoint")
        yield seed, net


def select(root, name, training, cfg, states, requests, table, decisions):
    for role, stage in STAGES.items():
        label = name + "." + stage
        nets = list(models(root, training, states["train"].scale(), cfg, role))
        for split, picks in decisions.items():
            forecasts = []
            for seed, net in nets:
                p = policy.forecast(net, states[split])[0].astype(np.float64)
                picks[label + "." + str(seed)] = policy.preferred(p)
                forecasts.append(p)
            picks[label] = policy.preferred(np.mean(forecasts, axis=0))
    for split, picks in decisions.items():
        picks[name + ".search"] = table.choose(requests[split][0])


def seal(decisions, requests):
    for split, cols in decisions.items():
        ids = requests[split][1]
        if len(cols) != 18 or any(
            x.shape != (len(ids),) or x.min() < 0 or x.max() >= ta.N for x in cols.values()
        ):
            raise ValueError("Incomplete evaluation choices")
        for i, key in enumerate(ids):
            yield dict(id=key, role=split, **{k: ta.CODES[v[i]] for k, v in cols.items()})


def budget(stats, cfg):
    totals = dict(updates=0, duels=0)
    if set(stats) != {str(s) for s in cfg["seeds"]}:
        raise ValueError("Changed seeds")
    for stages in stats.values():
        if set(stages) != set(STAGES):
            raise ValueError("Expected both stages")
        for role in STAGES:
            phase = "sft" if role == "train" else "rl"
            logbook = stages[role]["curve"]
            n = ta.SIZES[role]
            if len(logbook) != cfg[phase]["epochs"]:
                raise ValueError("Changed epoch count")
            for i, row in enumerate(logbook, 1):
                duels = 0 if role == "train" else n * cfg["rl"]["group"]
                if (
                    row["epoch"] != i
                    or row["updates"] * cfg["batch"] != n
                    or row.get("duels", 0) != duels
                    or not 0 <= row["train_delivery"] <= 1.01
                ):
                    raise ValueError("Different training budget")
                totals["duels"] += duels
                totals["updates"] += row["updates"]
    return totals


def run(root, folder, cache, verify):
    cfg = settings()
    states, requests = inputs(folder, cache)
    prev = json.loads((root / FITS).read_bytes()) if verify else None
    decisions = {"validation": {}, "test": {}}
    report = dict(
        plan=log.PIN,
        policy=fit.CONFIG,
        prompts=digest(STATES),
        torch=prev["torch"] if verify else str(torch.__version__),
        source={
            Path(q).name: digest(Path(q))
            for q in (
                __file__,
                fit.__file__,
                log.__file__,
                policy.__file__,
                ta.__file__,
                log.fe.__file__,
            )
        },
        scale=states["train"].scale(),
        runs={},
    )
    for name, source in zip(METHODS, (log.raw, log), strict=True):
        base = root / name
        table = source.read()
        games, summary = schedule(table, requests)
        if verify:
            trained = prev["runs"][name]["fits"]
        else:
            base.mkdir()
            trained = {
                str(seed): record
                for seed, record, _net in fit.train(
                    base, "full.league", cfg, {k: states[k] for k in STAGES}, games
                )
            }
        spend = budget(trained, cfg)
        select(base, name, trained, cfg, states, requests, table, decisions)
        report["runs"][name] = dict(
            estimates=digest(source.DEST if name == "original" else source.TABLE),
            labels=summary,
            fits=trained,
            **spend,
        )
    text = tables.csv_text(seal(decisions, requests))
    if verify and not (root / CSV).is_file():
        raise ValueError("Missing decisions")
    report["csv"] = tables.save(root / CSV, text)
    if not verify:
        atomic_json(root / FITS, report)
    if json.loads((root / FITS).read_bytes()) != report:
        raise ValueError("Changed training evidence")
    print(digest(root / FITS), report["csv"])


def main(a):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if (a.dataset is None) != (a.sha256 is None):
        raise ValueError("Supply the archive and manifest digest together")
    source = Snapshot(a.dataset, sha256=a.sha256) if a.dataset else None
    if a.verify:
        return run(a.out, source, a.cache, True)
    input_root = a.dataset if source else a.cache
    if a.out.exists() or a.out.is_symlink() or a.out.resolve().is_relative_to(input_root.resolve()):
        raise FileExistsError("Choose a new output directory outside the data")
    a.out.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=a.out.parent) as temp:
        out = Path(temp) / "model"
        out.mkdir()
        run(out, source, a.cache, False)
        out.rename(a.out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--dataset", type=Path)
    p.add_argument("--sha256")
    p.add_argument("--cache", type=Path, default=store.CACHE)
    p.add_argument("--verify", action="store_true")
    main(p.parse_args())
