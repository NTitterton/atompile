"""Verify paired metrics and the expanded GPT-OSS projection from prompt-state receipts."""

from __future__ import annotations

import argparse
import gzip
import json
from collections import Counter
from pathlib import Path

import placement_score as score
import placement_study as study
import torch
from safetensors.torch import load_file

from atompile.fetch import atomic_json, digest
from atompile.snapshot import Snapshot
from nanollm.gears.tournament import fingerprint
from nanollm.posttrain import adapter

OLD = Path("reports/placement.json")


def historical(old, cfg):
    weights = old["selection"]["selection"]
    z = 1.0 - weights["science"]
    if any(abs(weights[task] / z - w) > 1e-12 for task, w in cfg["selection"].items()):
        raise ValueError("Different task weights")
    return {
        name: float(sum(m["components"][t] * w for t, w in cfg["selection"].items()))
        for name, m in old["results"].items()
    }


def decisions(a, report, cfg, lock):
    path = a.run / "test-decisions.json.gz"
    if (
        digest(path) != report["decisions"]["sha256"]
        or digest(a.run / "selection.json") != report["selection"]
    ):
        raise ValueError("Changed test decisions or selection")
    test = json.loads(gzip.decompress(path.read_bytes()))
    base = test.pop("base")
    expected = [
        (arm, seed, stage)
        for arm in cfg["arms"]
        for seed in cfg["seeds"]
        for stage in study.SELECTIONS
    ]
    saved = {k: test[".".join(map(str, k))] for k in expected}
    if (
        len(test) != len(expected)
        or len(base) != 2432
        or lock["ranking"] != report["ranking"]
        or lock["context"] != report["context"]
        or report["cfg"] != cfg
        or report["decisions"]["decisions"] != (len(test) + 1) * len(base)
    ):
        raise ValueError("Unrecognized report")
    if (
        score.summarize(saved, cfg) != report["means"]
        or study.measure(base, cfg["selection"]) != report["base"]
        or fingerprint(report["totals"]) != fingerprint(score.total(report["runs"]))
    ):
        raise ValueError("Summary disagreement")
    return base, saved


def compare(actual, expected):
    if len(actual) != len(expected) or not actual:
        raise ValueError("Changed prediction count")
    changes = Counter(choices=0, top5=0, legal=0, decisions=len(expected))
    error = 0.0
    for a, b in zip(actual, expected, strict=True):
        if any(a[k] != b[k] for k in ("id", "group", "task", "solvable")):
            raise ValueError("Wrong test cases")
        changes.update(
            choices=int(a["code"] != b["code"]),
            top5=int(a["pass_top5"] != b["pass_top5"]),
            legal=int(a["legal_greedy"] != b["legal_greedy"]),
        )
        error = max(error, abs(a["legal_mass"] - b["legal_mass"]))
        if a["code"] == b["code"] and (
            a["passed"] != b["passed"] or abs(a["utility"] - b["utility"]) > 1e-9
        ):
            raise ValueError("Different simulator grades on a common proposal")
    return dict(**changes, max_mass_error=error)


def reconstructed(path, head, export, cfg):
    for f, h in export["files"].items():
        if f not in ("adapter_model.safetensors", "adapter_config.json") or digest(path / f) != h:
            raise ValueError("Changed expanded adapter")
    settings = json.loads((path / "adapter_config.json").read_bytes())
    info = study.states.metadata(cfg["base"])
    rank = cfg["sft"]["rank"]
    if (
        settings["r"] != rank
        or settings["lora_alpha"] != rank
        or settings["target_modules"] != ["lm_head"]
        or settings["base_model_name_or_path"] != info["model"]
        or settings["revision"] != info["revision"]
    ):
        raise ValueError("Unexpected PEFT settings")
    factors = load_file(path / "adapter_model.safetensors")
    a, b = [factors[f"base_model.model.lm_head.lora_{x}.weight"] for x in ("A", "B")]
    inactive = torch.ones(head.vocab, dtype=torch.bool)
    inactive[head.tokens] = False
    if len(factors) != 2 or b[inactive].count_nonzero():
        raise ValueError("Nonzero residual outside the action alphabet")
    model = adapter.SparseLoRA(head.base.shape[1], rank, head.softcap)
    model.load_state_dict(dict(A=a, B=b[head.tokens]))
    return model


def replay(a):
    cfg = json.loads(study.SETTINGS.read_bytes())
    lock, runs = score.selected(a.run, cfg)
    report = json.loads(a.report.read_bytes())
    base, saved = decisions(a, report, cfg, lock)
    data = Snapshot(a.machines, sha256=cfg["machines"])
    results, reference, _, compact, head, held = score.collect(
        a.run, cfg, lock, runs, data, a.states
    )
    if held.identity != report["heldout"] or score.total(compact) != report["totals"]:
        raise ValueError("Wrong test population or execution count")
    old = historical(json.loads(OLD.read_bytes()), cfg)
    if abs(old["pretrained"] - report["base"]["score"]) > 1e-12:
        raise ValueError("Unadapted scores differ")
    checks = {"base": compare(reference, base)}
    for k, rows in results.items():
        checks[".".join(map(str, k))] = compare(rows, saved[k])
    d = report["export"]
    arm = lock["ranking"]["winner"]
    if d["arm"] != arm or d["seed"] != lock["ranking"]["arms"][arm]["seed"]:
        raise ValueError("Export was not selected by validation")
    loaded = reconstructed(a.export, head, d, cfg)
    _, fresh = study.assess(loaded, held, cfg)
    winner = (d["arm"], d["seed"], "selected")
    if fresh != results[winner]:
        raise ValueError("Expanded and compact models differ")
    counts = Counter()
    for metrics in checks.values():
        counts.update({k: v for k, v in metrics.items() if k != "max_mass_error"})
    out = dict(
        source=digest(a.report),
        v1=old,
        exports=report["export"],
        checked=len(checks),
        totals=dict(counts),
        max_mass_error=max(v["max_mass_error"] for v in checks.values()),
        peft=compare(fresh, saved[winner]),
        disagreements={
            k: v for k, v in checks.items() if any(v[p] for p in ("choices", "legal", "top5"))
        },
    )
    print("Verified", out["totals"], out["max_mass_error"], out["peft"], flush=True)
    atomic_json(a.out, out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--machines", type=Path, default=Path("artifacts/snapshots/v1/machines"))
    p.add_argument("--run", type=Path, default=study.DEFAULT)
    p.add_argument("--states", type=Path, default=study.states.STATES)
    p.add_argument(
        "--boundaries",
        type=Path,
        default=study.states.CACHE,
        help="Only complete.json from each selected shard is required",
    )
    p.add_argument("--export", type=Path, default=Path("artifacts/experiments/placement-head"))
    p.add_argument("--report", type=Path, default=Path("reports/placement-study.json"))
    p.add_argument("--out", type=Path, default=Path("reports/placement-replay.json"))
    a = p.parse_args()
    if any(
        a.out.resolve().is_relative_to(p.resolve())
        for p in (a.machines, a.states, a.run, a.report, a.export, a.boundaries)
    ):
        p.error("Write the receipt separately")
    study.states.CACHE = a.boundaries
    torch.set_num_threads(1)
    replay(a)
