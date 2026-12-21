"""Save the two locked distributions over legal codes before reranking any edits."""

import argparse
from dataclasses import asdict
from pathlib import Path

import torch
from safetensors.torch import load_file

from atompile.fetch import digest
from nanollm.gears.tournament import fingerprint
from nanollm.posttrain import boundaries
from nanollm.posttrain.continuation import Plan, options
from nanollm.synthesis import final, fit, policy, select, space, teachers


@torch.no_grad()
def collect(plan, cfg, root, dest):
    choice = select.verify(root, cfg)
    recipe = root / "test/recipe.json"
    original = teachers.load(recipe)
    if choice != original["choice"] or original["simulation"] != teachers.provenance(cfg):
        raise ValueError("Unexpected assembly selection or simulator")
    domain = space.Domain()
    questions = fit.read_sets(root, cfg, domain, ["test"])["test"]
    datasets = plan.open(fit.files(root, ["test"]))
    group = policy.Batch(datasets[0], questions, domain, "cuda")
    if original["requests"] != digest(root / "questions/test.json") or (
        original["caches"] != group.info
    ):
        raise ValueError("Changed prompt or feature cache")
    decoder = plan.decoder(plan.load(), datasets)
    checks = boundaries.parity(decoder, datasets, all_batches=True)
    if max(x["relative_error"] for x in checks) != 0.0:
        raise ValueError("Inexact prefix replay")
    menus = {r.window.pair: [list(m) for m in domain.choices(r.window.pair)] for r in group.request}
    rows = [dict(request=asdict(r)) for r in group.request]
    for name in ("supervised", "self_play"):
        decoder.restore(load_file(final.checkpoint(root, choice["alternatives"][name])))
        scores = group.snapshot(decoder, 1.0).cpu().numpy()
        for r, values in zip(rows, scores, strict=True):
            codes = menus[r["request"]["window"]["pair"]]
            r[name] = [a[m].tolist() for a, m in zip(values, codes, strict=True)]
    teachers.persist(
        dest,
        dict(
            version="assembly-edit-exposure-v1",
            selection=digest(root / "locked.json"),
            evaluation=digest(recipe),
            code=digest(Path(__file__)),
            replay=checks,
            menus=menus,
            values=rows,
            sha256=fingerprint(dict(menus=menus, values=rows)),
        ),
    )
    print(len(rows), "paired distributions", digest(dest))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    options(p)
    p.add_argument("--root", type=Path, default=Path("runs/synthesis"))
    p.add_argument("--assembly-config", type=Path, default=Path("configs/synthesis.json"))
    p.add_argument("--dest", type=Path, default=Path("runs/edit-exposure/scores.json"))
    args = p.parse_args()
    collect(Plan.make(args), teachers.load(args.assembly_config), args.root, args.dest)
