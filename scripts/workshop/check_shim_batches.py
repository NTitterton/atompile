"""Measure how changing the prompt batch affects the released Shims choices.

The GPU pass needs no game labels. The CPU pass uses the fixed actions from
all four paths and the same public games, including failures and ties.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from atompile import guide, shim_game, tables
from atompile import shim_results as pairs
from atompile.fetch import digest
from atompile.snapshot import Snapshot

SHAPES = {"published": (8, 16), "last": (8, 1), "prefix": (1, 16), "single": (1, 1)}
CHOICES = Path("reports/shims-choices.json")
REPORT = Path("reports/shim-batches.json")
SCORES = Path("reports/shim-batch-scores.json")
ROLES = {"base": ("base", None), **{f"{s}-{k}": (k, s) for s in pairs.SEEDS for k in pairs.ROLES}}


def checksum(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def values(x, k, n):
    role = ROLES[k][0]
    width = 14 if role == "base" else 8 if role == "tester" else 6
    v = np.asarray(x[k], np.float32)
    if v.shape != (n, width) or not np.isfinite(v).all():
        raise ValueError("Different logit format")
    v = v - np.asarray(x["base"], np.float32)[:, 6:] if role == "tester" else v[:, :6]
    return v.astype(np.float64)


def summarize(raw, choices, reference):
    """Report top-choice changes after applying the tester's base subtraction."""
    if set(choices) != set(raw) or set(choices) != set(ROLES):
        raise ValueError("Incomplete scores")
    result = {}
    n = len(raw["base"])
    for k, (role, _) in ROLES.items():
        token = "01234567" if role == "tester" else shim_game.CODES
        old = values(reference["logits"], k, n)
        new = values(raw, k, n)
        a, b = old.argmax(1), new.argmax(1)
        if a.tolist() != reference["choices"][k] or b.tolist() != choices[k]:
            raise ValueError("Logits and actions disagree")
        order = np.sort(old, axis=1)
        margin = order[:, -1] - order[:, -2]
        changed = np.flatnonzero(a != b)
        deviation = np.abs(old - new).max(1)
        result[k] = dict(
            actions="".join(token[i] for i in b),
            changed=changed.tolist(),
            max_previous_margin=float(margin[changed].max()) if len(changed) else None,
            median_max_change=float(np.median(deviation)),
            max_change=float(deviation.max()),
        )
    return dict(raw_sha256=checksum(raw), policies=result)


def score_widths(net, codec, states, check, weights):
    """Use each weight set for both final-block batch sizes before replacing it."""
    import torch

    from nanollm.workshop import shim_fit as fit

    torch.manual_seed(pairs.SEEDS[0])
    player = fit.Player(net, codec)
    many, one = {}, {}
    for name, (role, seed) in ROLES.items():
        check(force=True)
        if seed is not None:
            player.use(weights(seed, role))
        section = (
            slice(None)
            if role == "base"
            else slice(6, None)
            if role == "tester"
            else slice(None, 6)
        )
        z, _ = fit.score(net, player, states, check)
        many[name] = z[:, section].contiguous().cpu()
        rows = []
        for i in range(len(states)):
            check()
            hidden, lengths = states.take(slice(i, i + 1))
            rows.append(player(hidden, lengths)[:, section])
        one[name] = torch.cat(rows).contiguous().cpu()
        print("last block", name, len(states), flush=True)
    return many, one


def generate(folder, checkpoints, guard):
    import torch
    from safetensors.torch import save

    from nanollm.posttrain import backbone
    from nanollm.workshop import blocks, cache
    from nanollm.workshop import shim_audit as audit
    from nanollm.workshop import shim_fit as fit
    from nanollm.workshop import shim_package as package
    from nanollm.workshop import shim_prefix as prefix

    receipt = package.verify(folder)
    ref = fit.read(folder / "choices.json")
    run = ref["run"]
    cfg = run["prefix"]
    codec, tokens, plan = prefix.inputs("test", checkpoints)
    if (
        cfg["plan"] != plan
        or cfg["torch"] != str(torch.__version__)
        or cfg["cuda"] != torch.version.cuda
        or run["source"] != fit.source()
        or prefix.MICRO != 8
        or fit.shims.settings()["fit"]["batch"] != 16
        or len(tokens.ids) != pairs.SIZES["test"]
        or digest(folder / "choices.json") != digest(CHOICES)
    ):
        raise ValueError("Use the original inputs, batch settings and numerical stack")

    def weights(seed, role):
        return fit.fit.reader(package.weights(folder, seed, role))

    out = dict(
        model=receipt["sha256"],
        decisions=digest(CHOICES),
        script=digest(Path(__file__)),
        prompts=plan["tokens"]["inputs"],
        activations={},
        paths={},
    )
    with torch.no_grad(), blocks.Guard(mib=fit.CAP_MIB, reserve=fit.RESERVE, local=guard) as check:
        net = blocks.Weights(backbone.checkpoint("gpt-oss", checkpoints))
        for width in (8, 1):
            print("prefix width", width, flush=True)
            hidden = cache.prefill(net, tokens.ids, check, batch=width)
            prefix.validate(hidden, len(tokens.ids))
            fingerprint = hashlib.sha256(save({"hidden": hidden.contiguous()})).hexdigest()
            if width == 8 and fingerprint != cfg["sha256"]:
                raise ValueError("Changed published prefix")
            out["activations"][str(width)] = fingerprint
            group = fit.States(hidden.cuda(), tokens.lengths.cuda())
            many, one = score_widths(net, codec, group, check, weights)
            for label, (first, last) in SHAPES.items():
                if width != first:
                    continue
                raw, actions = audit.decisions(many if last == 16 else one, len(group))
                if label == "published" and (
                    raw != ref["scores"]["logits"] or actions != ref["scores"]["choices"]
                ):
                    raise ValueError("Changed recorded scores")
                out["paths"][label] = summarize(raw, actions, ref["scores"])
                if label == "single":
                    out["first"] = {k: v[0] for k, v in raw.items()}
            del group, hidden
    return out


def validate_routes(record, baseline, n):
    """Check the action strings used in the CPU calculation against the frozen decisions."""
    paths = record["paths"]
    if set(paths) != set(SHAPES) or paths["published"]["raw_sha256"] != checksum(
        baseline["logits"]
    ):
        raise ValueError("Incomplete or different reference")
    decoded = {}
    for label, path in paths.items():
        scores = path["policies"]
        if set(scores) != set(ROLES):
            raise ValueError("Incomplete players")
        moves = decoded[label] = {}
        for key, (role, _) in ROLES.items():
            item = scores[key]
            legal = "01234567" if role == "tester" else shim_game.CODES
            if (
                not isinstance(item["actions"], str)
                or len(item["actions"]) != n
                or any(x not in legal for x in item["actions"])
            ):
                raise ValueError("Unexpected action")
            new = moves[key] = np.array([legal.index(x) for x in item["actions"]])
            old = baseline["choices"][key]
            changed = np.flatnonzero(new != old).tolist()
            if changed != item["changed"] or label == "published" and changed:
                raise ValueError("Different change list")
    return decoded


def measure(games, paths):
    """Descriptive comparison on exactly the same physical simulations for every path."""
    n = len(games)
    joint = np.array([row["score"] for row, _ in games])
    passed = np.array([row["passed"] for row, _ in games], bool)
    physical = np.array([row["candidate"] for row, _ in games])
    ref = paths["published"]
    for name, key in ROLES.items():
        if not np.array_equal(ref[name], [a[key]["action"] for _, a in games]):
            raise ValueError("Deployment differs from public tables")
    indices = np.arange(n)
    draws = pairs.bootstrap(n, 2731506)
    summary = {}

    def stack(acts, role):
        if role == "base":
            return acts["base"][None, :]
        return np.stack([acts[f"{s}-{role}"] for s in pairs.SEEDS])

    for label, decisions in paths.items():
        by_role = {}
        scores = {}
        tests = stack(decisions, "tester")
        for role in ("base", *pairs.ROLES):
            a = stack(decisions, role)
            orig = stack(ref, role)
            changed = a != orig
            info = by_role[role] = dict(
                changes=changed.sum(1).tolist(), sites=int(np.any(changed, axis=0).sum())
            )
            if role == "tester":
                info.update(frequencies=np.bincount(a.ravel(), minlength=8).tolist())
                continue
            both = passed[indices, a]
            score = joint[indices, a]
            per_site = scores[role] = score.mean(0)
            info.update(
                physical_changes=(physical[indices, a] != physical[indices, orig]).sum(1).tolist(),
                score=float(per_site.mean()),
                complete=both.all(2).sum(1).tolist(),
                lost=(passed[indices, orig].all(2) & ~both.all(2)).sum(1).tolist(),
                gained=(~passed[indices, orig].all(2) & both.all(2)).sum(1).tolist(),
                shift=pairs.interval((score - joint[indices, orig]).mean(0), draws),
                challenged=float(passed[indices, a, tests].mean()),
            )
        summary[label] = dict(
            policies=by_role, primary=pairs.interval(scores["league"] - scores["supervised"], draws)
        )
    return summary


def grade(archive, root, download):
    record = json.loads(archive.read_bytes())
    info = json.loads(CHOICES.read_bytes())
    expected = json.loads(Path("reports/experiments.json").read_bytes())["snapshots"][
        "shim-players"
    ]["sha256"]
    if (
        record["decisions"] != digest(CHOICES)
        or record["script"] != digest(Path(__file__))
        or record["model"] != expected
        or record["activations"]["8"] != info["run"]["prefix"]["sha256"]
        or record["prompts"] != info["run"]["prefix"]["plan"]["tokens"]["inputs"]
    ):
        raise ValueError("Wrong decisions, script, player bundle or inputs")
    paths = validate_routes(record, info["scores"], pairs.SIZES["test"])
    if download:
        tables.obtain("shims", tables=pairs.TEST, out=root, limit_mb=10)
    db = Snapshot(root / "shims", sha256=guide.read()["editions"]["shims"]["manifest"])
    data = pairs.read(db)["test"]
    summary = measure(data, paths)
    original = json.loads(Path("reports/shims.json").read_bytes())["primary"]
    if not np.allclose(
        [summary["published"]["primary"][k] for k in original],
        list(original.values()),
        rtol=0,
        atol=1e-15,
    ):
        raise ValueError("The reference comparison did not reproduce")
    return dict(runs=digest(archive), data=db.sha256, panels=summary)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_subparsers(dest="mode", required=True)
    gpu = mode.add_parser("predict", help="Rebuild both prefixes and cross with both final batches")
    gpu.add_argument("--folder", type=Path, default=Path("artifacts/experiments/shim-players"))
    gpu.add_argument("--checkpoints", type=Path)
    gpu.add_argument("--guard-service", action="store_true")
    cpu = mode.add_parser("score", help="Read only the two public tables and saved decisions")
    cpu.add_argument("--root", type=Path, default=tables.DEFAULT)
    cpu.add_argument("--download", action="store_true")
    cpu.add_argument("--predictions", type=Path, default=REPORT)
    for cmd, out in ((gpu, REPORT), (cpu, SCORES)):
        cmd.add_argument("--out", type=Path, default=out)
        cmd.add_argument("--verify", action="store_true")
    args = p.parse_args()
    if args.verify and not args.out.is_file():
        p.error("Missing saved report")
    if not args.verify and (args.out.exists() or args.out.is_symlink()):
        p.error("Use a new path or --verify")
    if args.mode == "predict":
        from nanollm.posttrain import backbone

        record = generate(args.folder, args.checkpoints or backbone.CHECKPOINTS, args.guard_service)
    else:
        record = grade(args.predictions, args.root, args.download)
    if args.verify:
        if json.loads(args.out.read_bytes()) != record:
            raise ValueError("Different batch results")
    else:
        with args.out.open("x", encoding="utf-8") as dst:
            json.dump(record, dst, indent=2, allow_nan=False)
            dst.write("\n")
    print(args.out, digest(args.out))


if __name__ == "__main__":
    main()
