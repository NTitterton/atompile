"""Package the validation-selected 75-action policy and its compact experimental controls."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import export_turn_heads as controls
import numpy as np
import placement_states as states
import torch
import turn_choices as choice
import turn_learn as fit
import turn_store as store
from safetensors.torch import load_file

from atompile.fetch import atomic_json, digest
from nanollm.gears import turn_arrays as ta
from nanollm.gears import turn_head as cpu
from nanollm.gears.tournament import fingerprint
from nanollm.posttrain import adapter
from nanollm.posttrain import turn_policy as tp
from nanollm.posttrain.encode import ACTION_ID
from nanollm.posttrain.text import Encoding

VERSION = "full-turns-output-v1"
FILE = "turn-export.json"
CARD = Path("cards/full-head.md")
TARGET = Path("artifacts/experiments/full-head")
panel = fit.panel


def narrow(head):
    """Use original single-token vocabulary IDs on just these legal outputs."""
    ids = torch.tensor([ACTION_ID[t] for t in ta.CODES])
    return adapter.Readout(head.base[ids], head.tokens[ids], head.vocab, head.softcap)


def projection(cfg):
    location = states.FOLDER
    if digest(location / "readout.safetensors") != cfg["readout"]:
        raise ValueError("Unexpected source projection")
    head = narrow(adapter.Readout.load(location))
    if head.base.shape != (ta.N, ta.WIDTH) or head.softcap != 0:
        raise ValueError("Unexpected projection width or soft cap")
    return head


def recover(folder, net, head):
    """Independently read the two matrices and inspect the entire non-action vocabulary."""
    spec = states.metadata("gpt-oss")
    config = panel.read(folder / "adapter_config.json")
    rank = len(net.A)
    expected = dict(
        base_model_name_or_path=spec["model"],
        revision=spec["revision"],
        peft_type="LORA",
        task_type="CAUSAL_LM",
        r=rank,
        lora_alpha=rank,
        lora_dropout=0.0,
        bias="none",
        inference_mode=True,
        fan_in_fan_out=False,
        target_modules=["lm_head"],
    )
    if config != expected:
        raise ValueError("Unexpected exported PEFT configuration")
    raw = load_file(folder / "adapter_model.safetensors")
    factors = net.matrices()
    if len(raw) != 2 or any(
        v.dtype != torch.float32 or not torch.isfinite(v).all() for v in raw.values()
    ):
        raise ValueError("Wrong adapter tensors")
    a, b = [raw[f"base_model.model.lm_head.lora_{k}.weight"] for k in ("A", "B")]
    if (
        not torch.equal(a, factors["A"])
        or b.shape != (head.vocab, rank)
        or head.tokens.unique().numel() != ta.N
        or not torch.equal(b[head.tokens], factors["B"])
    ):
        raise ValueError("Export differs from selected member")
    rest = torch.ones(head.vocab, dtype=torch.bool)
    rest[head.tokens] = False
    if b[rest].count_nonzero():
        raise ValueError("Changed vocabulary outside the menu")
    model = adapter.SparseLoRA(head.base.shape[1], rank, head.softcap, outputs=ta.N)
    model.load_state_dict(dict(A=a, B=b[head.tokens]), strict=True)
    return model


@torch.no_grad()
def compare(before, after, states):
    actual = states.logits(after)
    ref = states.logits(before)
    if not torch.allclose(actual, ref, atol=2e-3, rtol=0):
        raise ValueError("Scaled residual changed during export")
    p = tp.preferred(ref.softmax(-1).numpy())
    q = tp.preferred(actual.softmax(-1).numpy())
    return (
        p,
        q,
        dict(
            requests=len(p),
            changed=int(np.count_nonzero(q != p)),
            max_absolute_logit_difference=float(torch.max(torch.abs(actual - ref))),
            before=fingerprint([ta.CODES[i] for i in p]),
            after=fingerprint([ta.CODES[i] for i in q]),
        ),
    )


def winner(cfg, doc):
    candidates = [f"full.league.{seed}" for seed in cfg["seeds"]]
    expected = max(candidates, key=lambda k: doc["validation_scores"][k]["mean"])
    if doc["selected"] != expected or doc["protocol"] != digest(store.POLICY):
        raise ValueError("Incorrect validation choice")
    return expected


def selection(a):
    cfg = store.settings()
    records = fit.verify(a, "full")
    path = a.reports / choice.CHOICES
    doc = panel.read(path)
    name = winner(cfg, doc)
    if (
        doc["fits"] != digest(a.reports / fit.FITS["full"])
        or doc["validation"] != digest(a.reports / "full-validation.json")
        or doc["script"] != digest(Path(choice.__file__))
    ):
        raise ValueError("Different analysis")
    model = fit.restore(a.out, records[name], cfg)
    head = projection(cfg)
    return (
        model,
        head,
        doc,
        dict(
            name=name,
            criterion=cfg["selection"]["export"],
            decisions=digest(path),
            fits=doc["fits"],
            validation=doc["validation"],
            settings=doc["protocol"],
            candidates={
                f"full.league.{s}": doc["validation_scores"][f"full.league.{s}"]
                for s in cfg["seeds"]
            },
            supervised=records[name.replace(".league.", ".sft.")],
            trained=records[name],
        ),
    )


def replay(a, model, head, folder, doc):
    rebuilt = recover(folder, model, head)
    codec = Encoding("gpt-oss")
    meta = fit.receipts(a, "full")["states"]
    audit = {}
    name = doc["selected"]
    for role in ta.ROLES:
        entry = meta[role]
        if entry["tokens"] != head.tokens.tolist():
            raise ValueError("Different placement tokens")
        rows = store.load(a.cache, role, "prompts", entry["prompts"]).to_pylist()
        h = tp.Inputs.read(
            store.load(a.cache, role, "states", entry["states"]), [r["id"] for r in rows]
        )
        original, saved, check = compare(model, rebuilt, h)
        audit[role] = check
        if role == "validation":
            if check["before"] != doc["validation_scores"][name]["order"]:
                raise ValueError("Original validation decisions changed")
            row = rows[0]
            sample = dict(
                id=row["id"],
                prompt=row["prompt"],
                rendered=codec.render(row["prompt"]),
                input_ids=codec.prompt(row["prompt"]),
                menu=list(ta.CODES),
                allowed_token_ids=head.tokens.tolist(),
                reference=ta.CODES[saved[0]],
            )
        if role == "test" and any(
            t["id"] != r["id"] or t["choices"][name] != ta.CODES[i]
            for r, t, i in zip(rows, doc["requests"], original, strict=True)
        ):
            raise ValueError("Original test decisions changed")
    return sample, dict(
        roles=audit,
        rows=ta.N,
        frozen=head.vocab - ta.N,
        vocab=head.vocab,
        readout=store.settings()["readout"],
        states=digest(a.reports / "full-states.json"),
        script=digest(Path(__file__)),
    )


def comparison_files():
    if set(cpu.GROUPS) != set(cpu.WEIGHTS):
        raise ValueError("All three training comparisons must be available")
    return {"controls/" + cpu.source(k).name: v for k, v in cpu.WEIGHTS.items()}


def save_controls(folder):
    files = comparison_files()
    (folder / "controls").mkdir()
    for group, pin in cpu.WEIGHTS.items():
        controls.process(group, True)
        path = cpu.source(group)
        target = folder / "controls" / path.name
        shutil.copyfile(path, target)
        if digest(target) != pin:
            raise ValueError("Changed compact adapter")
    return files


def compare_selected(folder, report):
    """Rebuild the entire PEFT export from just the compact public controls."""
    policy, seed = report["name"].rsplit(".", 1)
    if policy != "full.league":
        raise ValueError("Invalid candidate")
    with TemporaryDirectory() as tmp:
        target = Path(tmp) / "rebuilt"
        cpu.expand(target, policy, int(seed), controls=folder / "controls")
        if set(report["files"]) != {"adapter_config.json", "adapter_model.safetensors"} or any(
            digest(target / k) != v for k, v in report["files"].items()
        ):
            raise ValueError("PEFT and compact checkpoint differ")


def package(a, folder, model, head, doc, decision):
    sample, checks = replay(a, model, head, folder, doc)
    atomic_json(folder / "example.json", sample)
    atomic_json(folder / "selection.json", decision)
    atomic_json(folder / "replay.json", checks)
    shutil.copyfile(CARD, folder / "README.md")
    shutil.copyfile(store.POLICY, folder / "settings.json")
    files = {k: digest(folder / k) for k in ("adapter_model.safetensors", "adapter_config.json")}
    report = dict(
        version=VERSION,
        files=files,
        controls=save_controls(folder),
        name=decision["name"],
        training=decision["fits"],
        selection=digest(folder / "selection.json"),
        example=digest(folder / "example.json"),
        replay=digest(folder / "replay.json"),
        card=digest(CARD),
        config=digest(store.POLICY),
        script=digest(Path(__file__)),
    )
    atomic_json(folder / "report.json", report)
    data = {
        p.relative_to(folder).as_posix(): dict(bytes=p.stat().st_size, sha256=digest(p))
        for p in sorted(folder.rglob("*"))
        if p.is_file()
    }
    atomic_json(folder / "manifest.json", dict(experiment=VERSION, files=data))
    return dict(**report, sha256=digest(folder / "manifest.json"))


def verify(a, folder, report, model, head, doc, decision):
    manifest = panel.read(folder / "manifest.json")
    if (
        manifest["experiment"] != VERSION
        or report["sha256"] != digest(folder / "manifest.json")
        or panel.read(folder / "report.json") != {k: v for k, v in report.items() if k != "sha256"}
        or report["version"] != VERSION
        or report["script"] != digest(Path(__file__))
        or report["name"] != decision["name"]
        or report["training"] != decision["fits"]
        or report["config"] != digest(store.POLICY)
        or report["card"] != digest(CARD)
        or report["controls"] != comparison_files()
        or panel.read(folder / "selection.json") != decision
    ):
        raise ValueError("Changed adapter metadata")
    linked = {
        "selection.json": "selection",
        "example.json": "example",
        "replay.json": "replay",
        "settings.json": "config",
        "README.md": "card",
    }
    refs = {
        **report["files"],
        **report["controls"],
        **{k: report[v] for k, v in linked.items()},
        "report.json": digest(folder / "report.json"),
    }
    paths = list(folder.rglob("*"))
    files = {p.relative_to(folder).as_posix() for p in paths if p.is_file()}
    if (
        set(manifest["files"]) != set(refs)
        or files != set(refs) | {"manifest.json"}
        or any(p.is_symlink() or (not p.is_file() and p != folder / "controls") for p in paths)
    ):
        raise ValueError("Different package files")
    for k, v in refs.items():
        p = folder / k
        if (
            p.is_symlink()
            or not p.is_file()
            or digest(p) != v
            or manifest["files"][k] != dict(sha256=v, bytes=p.stat().st_size)
        ):
            raise ValueError("Changed exported file")
    sample, checks = replay(a, model, head, folder, doc)
    compare_selected(folder, report)
    old = panel.read(folder / "replay.json")
    for stage in (old, checks):
        for entry in stage["roles"].values():
            if not 0 <= entry.pop("max_absolute_logit_difference") <= 2e-3:
                raise ValueError("Inconsistent precision")
    if checks != old or panel.read(folder / "example.json") != sample:
        raise ValueError("Different exported behavior")


def run(a):
    fit.prepare()
    model, head, doc, decision = selection(a)
    target = a.export
    proof = a.reports / FILE
    if not a.verify and not target.exists():
        if proof.exists():
            raise FileExistsError("Use a separate report location for a new export")
        target.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=target.parent) as tmp:
            folder = Path(tmp) / "output"
            model.export(folder, "gpt-oss", head)
            report = package(a, folder, model, head, doc, decision)
            verify(a, folder, report, model, head, doc, decision)
            folder.rename(target)
        panel.source.write_once(proof, report)
    report = panel.read(proof)
    verify(a, target, report, model, head, doc, decision)
    print(report["name"], report["sha256"], panel.read(target / "replay.json")["roles"]["test"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    fit.options(p)
    p.add_argument("--export", type=Path, default=TARGET)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    if any(
        args.export.resolve().is_relative_to(path.resolve())
        for path in (args.reports, args.out, args.cache)
    ):
        p.error("Choose a separate output folder")
    run(args)
