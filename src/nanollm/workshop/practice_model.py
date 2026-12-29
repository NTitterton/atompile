"""Run all 27 single-layer designers and frozen GPT-OSS on identical text.

Only the UTF-8 prompts are encoded. Compute the prefix once per request.
Load one designer at a time and score only six fixed vocabulary positions.
"""

from __future__ import annotations

from pathlib import Path

import torch

from atompile import practice_scores as api
from atompile.fetch import digest
from nanollm.posttrain import backbone

from . import blocks, cache
from . import practice_briefs as b
from . import rebuild_package as repairs
from . import sector_package as sectors
from . import sector_prefix as token
from . import shim_fit as fit
from . import shim_package as mounts

PACKAGES = dict(shims=mounts, rebuild=repairs, sectors=sectors)
SHIMS = "ea39ee8cc8cbf2edd6bdaca160625976801647085544325a2fca78ef7b547b43"
SECTORS = "45312ba2e0afb58a03e8ab9f45c0047a570bba70dd5fa7b1160cae2debaaa93a"


def inputs(ck):
    records = api.questions()
    codec, sha = token.common.encoder(ck)
    tensors = token.tokenize([q["prompt"] for q in records], codec)
    stats = tensors.description
    if stats["tokens"] != 217962 or stats["longest"] != 380 or stats["rows"] != 672:
        raise ValueError("Different registered practice tokens")
    plan = dict(
        mode="practice",
        packet=api.s.RECEIPT,
        revision=codec.revision,
        tokenizer=sha,
        tokens=stats,
        microbatch=1,
        final_batch=1,
        alphabet=api.s.LETTERS,
    )
    return records, codec, tensors, plan


def weights(root, rb):
    pins = dict(shims=SHIMS, rebuild=rb, sectors=SECTORS)
    if tuple(PACKAGES) != api.FAMILIES or tuple(token.common.seeds()) != api.SEEDS:
        raise ValueError("Unexpected practice roster")
    files = {}
    for k, p in PACKAGES.items():
        where = root / p.NAME
        model = p.verify(where, pins[k])
        expected = b.report(p.NAME + "-export")
        if model != expected["model"]:
            raise ValueError("Unexpected adapter archive")
        history = fit.read(where / "training.json")
        hashes = mounts.adapter_hashes(history)
        for seed in api.SEEDS:
            for role in api.ROLES:
                key = fit.name(seed, role)
                path = mounts.weights(where, seed, role)
                if digest(path) != hashes[key]:
                    raise ValueError("Changed weight after validation")
                files[k + "." + key] = path
    signatures = {name: digest(f) for name, f in files.items()}
    if tuple(files) != api.POLICIES[1:] or len(set(signatures.values())) != 27:
        raise ValueError("Missing or duplicate policy")
    return files, dict(models=pins, weights=signatures)


def source():
    modules = (api, api.s, b, fit, fit.fit, mounts, repairs, sectors, token.common, blocks, cache)
    return {
        **token.source(),
        **{k.__name__: digest(Path(k.__file__)) for k in modules},
        __name__: digest(Path(__file__)),
    }


def execute(player, states, check, load):
    out = {}
    for key in api.POLICIES:
        check(force=True)
        if key != "base":
            player.use(load(key))
        pieces = []
        for i in range(len(states)):
            check()
            y = player(*states.take(slice(i, i + 1)))
            if y.shape != (1, 14) or y.dtype != torch.float32:
                raise ValueError("Wrong final projection")
            pieces.append(y[0, :6])
        scores = torch.stack(pieces).contiguous().cpu()
        if not torch.isfinite(scores).all():
            raise ValueError("Nonfinite logits")
        out[key] = scores.tolist()
        print("scored", key, len(pieces), flush=True)
    return out


@torch.no_grad()
def predict(ck, codec, tensors, plan, paths, guard):
    with blocks.Guard(mib=fit.CAP_MIB, reserve=fit.RESERVE, local=guard) as check:
        net = blocks.Weights(backbone.checkpoint("gpt-oss", ck))
        states, rec = token.common.features(net, tensors, plan, check)
        torch.manual_seed(api.SEEDS[0])
        player = fit.Player(net, codec)
        player.eval()
        scores = execute(player, states, check, lambda k: fit.fit.reader(paths[k]))
        stamp = {k: rec[k] for k in ("torch", "cuda", "sha256")}
    return scores, stamp


def matched(records, scores):
    """Compare old scores only after fresh prediction, never as model inputs.

    The earlier mounting study used a larger batch. Numerical changes are
    expected there. The other exact replays used one request throughout.
    """
    context = {q["id"]: q["data"].get("source") for q in b.recover(api.s.RECEIPT)}
    edit_order = {row["id"]: i for i, row in enumerate(b.sector.read(b.sector.MOVES)["test"])}
    reports = {
        key: b.report(name + "-choices")
        for key, name in (("mount", "shims"), ("repair", "rebuild"), ("exchange", "sector"))
    }
    checks = {}
    for event, family, view, k, exact in (
        ("mount", "shims", "original", "scores", False),
        ("repair", "rebuild", "original", "observed", True),
        ("exchange", "sectors", "original", "ordered", True),
        ("exchange", "sectors", "rotated", "relabelled", True),
    ):
        prev = reports[event][k]["logits"]
        found = bad = moved = 0
        maximum = 0.0
        for j, q in enumerate(records):
            if (q["event"], q["view"]) != (event, view):
                continue
            uid = context[q["id"]]
            i = edit_order[uid] if event == "exchange" else int(uid.split(".")[1])
            for player in api.POLICIES:
                if player != "base" and not player.startswith(family + "."):
                    continue
                value = prev[player.split(".")[-1]][i][:6]
                actual = scores[player][j]
                found += 1
                bad += int(value != actual)
                moved += int(api.choose(value) != api.choose(actual))
                maximum = max(maximum, max(abs(a - b) for a, b in zip(actual, value, strict=True)))
        if found != 480 or exact and bad:
            raise ValueError("Unexplained discrepancy on registered prompts")
        checks[event + "." + view] = dict(
            decisions=found,
            different_scores=bad,
            different_letters=moved,
            max_change=maximum,
            exact_required=exact,
        )
    return checks


def receipt(rows, data, plan, models, stamp):
    letters = api.validate_scores(data, rows)
    if (
        stamp["torch"] != str(torch.__version__)
        or stamp["cuda"] != torch.version.cuda
        or not isinstance(stamp["sha256"], str)
        or len(stamp["sha256"]) != 64
    ):
        raise ValueError("Different stack or prefix")
    return dict(
        version="practice-designers-1",
        packet=api.s.RECEIPT,
        **models,
        prefix=stamp,
        inputs=plan,
        source=source(),
        questions=len(rows),
        policies=len(letters),
        count=len(letters) * len(rows),
        logits=6 * len(letters) * len(rows),
        history=api.sha(api.encode(data)),
        decisions=api.sha(api.encode(letters)),
        previous=matched(rows, data["scores"]),
    )
