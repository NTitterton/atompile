"""Continue the selected assembly policy using measured joint-program rewards."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors.torch import load_file

from atompile.fetch import digest
from nanollm.gears.tournament import fingerprint
from nanollm.posttrain import boundaries, holdout, progress, runner
from nanollm.synthesis import final, questions, select, space, teachers
from nanollm.synthesis import fit as previous

from . import physical, policy

ROLES = questions.ROLES[:-1]


def signature():
    sources = [Path(__file__), Path(policy.__file__), Path(physical.__file__)]
    return fingerprint(dict(parent=select.code(), files={p.name: digest(p) for p in sources}))


def lineage(plan, base, prior, domain):
    """Validate the initial model and reuse the exact prompts and cached prefix states."""
    parent = select.verify(base, prior)
    if parent["model"] != plan.name or plan.name != "gpt-oss":
        raise ValueError("Assembly parent and decoder do not match")
    origin = final.checkpoint(base, parent["alternatives"][parent["recommended"]])
    rows = previous.read_sets(base, prior, domain, ROLES)
    datasets = plan.open(previous.files(base, ROLES))
    if [ds.signature for ds in datasets] != [
        physical.read(base / "sft/recipe.json")["inputs"][role][0] for role in ROLES
    ]:
        raise ValueError("Changed assembly prefix cache")
    return parent, origin, rows, datasets


def tables(cfg, prior, domain, root):
    keys, values = {}, {}
    archive = physical.nominations(cfg, prior)
    for role in physical.ROLES:
        data, values[role] = physical.evaluate(root, cfg, prior, domain, role, archive)
        keys[role] = digest(root / role / "frozen.json")
        if role == "screen":
            archive = data["archive"]
    p = physical.Phase.open(root, "validation", cfg, prior, archive, create=False)
    blocks = [p.read(r, i)["block"] for i, r in enumerate(physical.requests(cfg, prior, p.role))]
    return keys, archive, values, blocks


def check_validation(folder, curve, blocks):
    for item in curve:
        rows = physical.read(folder / f"validation-{item['epoch']}.json")
        if len(rows) != len(blocks) or any(
            r != policy.selection(b, r["library_index"]) for r, b in zip(rows, blocks, strict=True)
        ):
            raise ValueError("Validation result disagrees with the original measurements")


@dataclass
class Training:
    root: Path
    cfg: dict
    parent: dict
    origin: Path
    keys: dict
    archive: dict
    datasets: list
    groups: dict
    benchmark: policy.Validation

    @classmethod
    def open(cls, plan, root, base, *, device="cpu"):
        cfg, prior = physical.read(physical.PLAN), physical.read(physical.PREVIOUS)
        domain = space.Domain()
        parent, origin, rows, datasets = lineage(plan, base, prior, domain)
        keys, archive, values, blocks = tables(cfg, prior, domain, root)
        groups = {
            role: policy.LibraryBatch(ds, rows[role], domain, device, archive, values[role])
            for role, ds in zip(ROLES, datasets, strict=True)
        }
        benchmark = policy.Validation(groups["validation"], blocks)
        return cls(root, cfg, parent, origin, keys, archive, datasets, groups, benchmark)

    def recipe(self, phase):
        return dict(
            settings=self.cfg,
            phase=phase,
            base=self.parent,
            origin=digest(self.origin if phase == "sft" else self.root / "sft/best.safetensors"),
            inputs={role: g.info for role, g in self.groups.items()},
            tables=self.keys,
            archive=fingerprint(self.archive),
            code=signature(),
            parity=digest(self.root / "training-parity.json"),
        )

    def curve(self, phase):
        curve = select.stage(self.root, phase, self.recipe(phase))
        check_validation(self.root / phase, curve, self.benchmark.blocks)
        return curve

    def lock(self, *, create=False):
        path = self.root / "locked.json"
        if not create and not path.is_file():
            raise ValueError("Choose the program policy before testing")
        curves = {phase: self.curve(phase) for phase in ("sft", "rl")}
        folder = self.root / "rl"
        counts = policy.check_contests(
            folder, self.cfg, self.groups["play"].rewards.tolist(), digest(folder / "recipe.json")
        )
        if (
            counts["duels"] != physical.read(folder / "result.json")["duels"]
            or curves["rl"][0]["validation"]
            != physical.read(self.root / "sft/result.json")["best"]["validation"]
        ):
            raise ValueError("Incomplete contests or inconsistent league initialization")
        chosen, choices = holdout.choose(curves["sft"], curves["rl"])
        lock = dict(
            model=self.parent["model"],
            revision=self.parent["revision"],
            settings=fingerprint(self.cfg),
            origin=digest(self.origin),
            tables=self.keys,
            archive=fingerprint(self.archive),
            contests=counts,
            alternatives=choices,
            recommended=chosen,
            training={k: digest(self.root / k / "result.json") for k in curves},
        )
        if create:
            teachers.persist(path, lock)
        if physical.read(path) != lock:
            raise ValueError("Changed library selection")
        return lock

    def fit(self, plan):
        root = self.root
        if (root / "locked.json").exists():
            raise ValueError("The library policy is already locked")
        decoder = plan.decoder(plan.load(), [self.datasets[0]])
        checks = boundaries.parity(decoder, self.datasets, all_batches=True)
        teachers.persist(root / "training-parity.json", checks)
        print("Prefix replay", len(checks), max(x["relative_error"] for x in checks), flush=True)
        for phase in ("sft", "rl"):
            folder = root / phase
            key = progress.initialize(folder, self.recipe(phase))
            if not (folder / "result.json").is_file():
                decoder.restore(
                    load_file(self.origin if phase == "sft" else root / "sft/best.safetensors")
                )
                engine = policy.Engine(
                    decoder,
                    self.cfg,
                    phase,
                    self.groups["supervision"],
                    self.groups["play"],
                    None,
                    folder,
                    key,
                )
                runner.optimize(
                    engine, self.groups["validation"], self.benchmark, folder, key, save_every=8
                )
                del engine
                torch.cuda.empty_cache()
            self.curve(phase)
        return self.lock(create=True)
