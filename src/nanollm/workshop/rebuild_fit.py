"""Train three pairs of Rebuild players and lock their proposals before screening.

The Rebuild-specific data path ends at (prompt, 6 by 8 payoff table).
The optimizer, stopped gradients, vocabulary rows, LoRA shapes, seeds and
loss replay are shared with Shims. No Shims adapter initializes this fit.
"""

from __future__ import annotations

import hashlib
import time
from pathlib import Path

import numpy as np
import torch

from atompile import rebuild_game as game
from atompile.fetch import atomic_json, digest
from nanollm.gears.tournament import fingerprint
from nanollm.posttrain import backbone, text
from nanollm.posttrain.encode import save
from nanollm.rival import league

from . import blocks, cache, shims
from . import rebuild as r
from . import rebuild_inputs as inputs
from . import shim_audit as audit
from . import shim_fit as fit
from . import shim_prefix as prefix

MODES = ("observed", "swapped")


def seeds():
    return tuple(shims.settings()["fit"]["seeds"])


def source():
    modules = [r, shims, game, game.shim_game, game.drive_choices, inputs, audit, backbone, league]
    return {
        **fit.source(),
        **{m.__name__: digest(Path(m.__file__)) for m in modules},
        __name__: digest(Path(__file__)),
    }


def tokenize(observations, codec):
    """Round-trip each legal continuation at the actual assistant boundary."""
    if not 1 <= len(observations) <= len(game.SOURCES):
        raise ValueError("Expected a bounded request list")
    vocab = [codec.single(w) for w in prefix.WORDS]
    if len(set(vocab)) != len(prefix.WORDS):
        raise ValueError("Ambiguous Rebuild vocabulary")
    questions = [game.prompt(x, v) for x, v in observations]
    seqs = []
    for q in questions:
        seq = codec.prompt(q)
        rendered = codec.render(q)
        if not 0 < len(seq) <= prefix.WIDTH or any(
            codec.encode(rendered + w) != seq + [i]
            for w, i in zip(prefix.WORDS, vocab, strict=True)
        ):
            raise ValueError(f"Wrong Rebuild length or boundary at {len(seq)} tokens")
        seqs.append(seq)
    lengths = list(map(len, seqs))
    ids = torch.tensor([v + [codec.pad] * (prefix.WIDTH - len(v)) for v in seqs], dtype=torch.long)
    desc = dict(
        prompts=fingerprint(questions),
        inputs=hashlib.sha256(ids.numpy().tobytes()).hexdigest(),
        tokens=sum(lengths),
        longest=max(lengths),
        width=prefix.WIDTH,
        rows=len(seqs),
        vocabulary=vocab,
        unique=len(set(questions)),
        bytes=len(seqs) * prefix.WIDTH * prefix.DEPTH * 2,
    )
    if desc["bytes"] > prefix.LIMIT or desc["unique"] != len(seqs):
        raise ValueError("Oversized or duplicate Rebuild prompts")
    return prefix.Inputs(ids, torch.tensor(lengths, dtype=torch.long), desc)


def encoder(ck):
    codec = text.Encoding("gpt-oss", ck)
    tokenizer = digest(backbone.checkpoint("gpt-oss", ck, weights=False) / "tokenizer.json")
    if (
        "sha256:" + tokenizer != backbone.metadata("gpt-oss")["files"]["tokenizer.json"]["checksum"]
        or codec.revision != shims.settings()["revision"]
    ):
        raise ValueError("Unpinned tokenizer")
    return codec, tokenizer


def prepare(observations, ck, mode):
    if (
        mode not in ("train", *MODES)
        or len(observations) != game.STAGES["train" if mode == "train" else "screen"]
    ):
        raise ValueError("Missing Rebuild observation or wrong mode")
    actual = observations if mode != "swapped" else [(x, game.swap(v)) for x, v in observations]
    codec, tokenizer = encoder(ck)
    data = tokenize(actual, codec)
    stamp = dict(
        protocol=r.PIN,
        mode=mode,
        observations=fingerprint(actual),
        tokens=data.description,
        tokenizer=tokenizer,
        microbatch=1,
        final_batch=shims.settings()["fit"]["batch"] if mode == "train" else 1,
        revision=codec.revision,
    )
    return codec, data, stamp


def verdicts(rows):
    if len(rows) != len(game.SOURCES):
        raise ValueError("Expected all 1,408 training sites")
    bits = []
    for i, row in enumerate(rows):
        game.validate(row, "train", i)
        bits.append(game.outcomes(row))
    return np.stack(bits)


def raw_digest(hidden):
    """SHA-256 over raw contiguous BF16 bytes on the little-endian training host."""
    if not hidden.is_contiguous() or hidden.device.type != "cpu" or hidden.dtype != torch.bfloat16:
        raise ValueError("Expected contiguous CPU bfloat16 activations")
    return hashlib.sha256(memoryview(hidden.view(torch.uint8).numpy())).hexdigest()


@torch.no_grad()
def extract(net, tokens, plan, check):
    t = time.monotonic()
    if net.config.num_hidden_layers != 36 or net.config.hidden_size != prefix.DEPTH:
        raise ValueError("Unexpected GPT-OSS architecture")
    hidden = cache.prefill(net, tokens.ids, check, batch=plan["microbatch"])
    prefix.validate(hidden, len(tokens.ids))
    note = dict(
        plan=plan,
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        sha256=raw_digest(hidden),
        seconds=time.monotonic() - t,
        resources=blocks.stats(),
    )
    print("prefix", plan["mode"], note["sha256"], note["seconds"], flush=True)
    return hidden, note


def features(net, tokens, plan, check):
    hidden, note = extract(net, tokens, plan, check)
    return fit.States(hidden.cuda(), tokens.lengths.cuda()), note


def training_drafts(folder):
    """Only original draft E is needed to compute the frozen prefix."""
    old = list(game.shim_game.training(folder, sha256=r.settings()["manifest"]))
    drafts = []
    for site, i in zip(r.sites()["train"], r.SOURCE_IDS, strict=True):
        item = old[i]
        obs = inputs.observation(site, dict(passed=item["passed"][4]))
        if (
            item["id"] != f"train.{i:04d}"
            or item["installation"] != obs[0]
            or item["machines"][4] != game.menu(obs[0])[0]
        ):
            raise ValueError("Mismatched training draft")
        drafts.append(obs)
    return drafts


def read_cache(folder, plan):
    if plan["mode"] != "train":
        raise ValueError("Only training states may be loaded")
    doc, hidden = prefix.read(folder, plan)
    note = doc["run"]
    if (
        doc["source"] != source()
        or note["plan"] != plan
        or note["torch"] != str(torch.__version__)
        or note["cuda"] != torch.version.cuda
        or note["sha256"] != raw_digest(hidden)
    ):
        raise ValueError("Different encoder, stack or prefix data")
    return hidden, note


def precompute(folder, original, ck, *, guard=False, reserve=10, verify=False):
    """Optional bounded cache. Requires no labels for candidate actions C through F."""
    _, tokens, plan = prepare(training_drafts(original), ck, "train")
    if verify:
        return read_cache(folder, plan)[1]
    folder.mkdir(mode=0o700, parents=True, exist_ok=False)
    cache.budget(folder, reserve, plan["tokens"]["bytes"] + 1_000_000)
    with blocks.Guard(mib=fit.CAP_MIB, reserve=fit.RESERVE, local=guard) as check:
        net = blocks.Weights(backbone.checkpoint("gpt-oss", ck))
        hidden, note = extract(net, tokens, plan, check)
    dest = folder / "prefix.safetensors"
    save({"hidden": hidden}, dest)
    atomic_json(
        folder / "prefix.json", dict(plan=plan, run=note, source=source(), sha256=digest(dest))
    )
    return note


def train(root, rows, ck, *, reserve=10, guard=False, precomputed=None):
    """Only training games enter this function. Save after each complete seed."""
    folder = root / "models"
    codec, tokens, plan = prepare(inputs.observations(rows), ck, "train")
    bits = verdicts(rows)
    binding = inputs.binding()
    frozen = dict(**binding, source=source(), games=fingerprint(rows), prefix_plan=plan)
    with league.lock(folder, verify=False):
        final = folder / "fit.json"
        if final.exists():
            raise FileExistsError("Already trained. Verify the saved models instead.")
        cache.budget(folder, reserve, 38_000_000)
        league.ensure(folder / "plan.json", frozen, verify=False)
        with blocks.Guard(mib=fit.CAP_MIB, reserve=fit.RESERVE, local=guard) as check:
            net = blocks.Weights(backbone.checkpoint("gpt-oss", ck))
            if precomputed is None:
                states, info = features(net, tokens, plan, check)
            else:
                hidden, info = read_cache(precomputed, plan)
                states = fit.States(hidden.cuda(), tokens.lengths.cuda())
                del hidden
            t = time.monotonic()
            torch.manual_seed(seeds()[0])
            base = fit.Player(net, codec)
            ref, _ = fit.score(net, base, states, check)
            save({"base": ref}, folder / "base.safetensors")
            results = {}
            for seed in seeds():
                check(force=True)
                results[str(seed)] = fit.fitting_seed(
                    folder,
                    net,
                    codec,
                    states,
                    bits,
                    seed,
                    check,
                    base,
                    training=binding["training"],
                    activations=info["sha256"],
                )
            meta = dict(
                **frozen,
                prefix=info,
                base=digest(folder / "base.safetensors"),
                seeds=results,
                parameters=fit.PARAMETERS,
                resources=blocks.stats(),
                seconds=time.monotonic() - t,
            )
        atomic_json(final, meta)


def audit_fit(folder, rows, ck):
    """Reconstruct the entire training objective on CPU, from the public tables if needed."""
    _, tokens, plan = prepare(inputs.observations(rows), ck, "train")
    bits = verdicts(rows)
    run = fit.read(folder / "fit.json")
    expected = dict(**inputs.binding(), source=source(), games=fingerprint(rows), prefix_plan=plan)
    if (
        any(run[k] != v for k, v in expected.items())
        or run["prefix"]["plan"] != plan
        or set(run["seeds"]) != set(map(str, seeds()))
        or run["base"] != digest(folder / "base.safetensors")
        or run["parameters"] != fit.PARAMETERS
    ):
        raise ValueError("Different training examples, model or revision")
    base = fit.fit.reader(folder / "base.safetensors")
    if set(base) != {"base"}:
        raise ValueError("Unexpected frozen model scores")
    original = audit.values(base["base"], (len(rows), 14))
    checks = {}
    summary = {"base": audit.describe(bits, original[:, :6])}
    saved = set()
    for seed in seeds():
        sub = folder / str(seed)
        rec = run["seeds"][str(seed)]
        audit.validate_files(
            sub, rec, seed, training=run["training"], activations=run["prefix"]["sha256"]
        )
        logits = fit.fit.reader(sub / "scores.safetensors")
        if set(logits) != set(fit.POLICIES):
            raise ValueError("Missing fitted players")
        scores = {
            k: audit.values(v, (len(bits), 8 if k == "tester" else 6)) for k, v in logits.items()
        }
        checks[str(seed)] = audit.check_trace(
            bits,
            seed,
            rec["history"],
            fit.fit.reader(sub / "trace.safetensors"),
            scores["supervised"],
            tokens.lengths.numpy(),
        )
        for role in fit.POLICIES:
            saved.add(rec["files"][role + ".safetensors"])
            if role == "tester":
                q = np.exp(audit.logp(audit.tester(scores[role], original)))
                summary[fit.name(seed, role)] = dict(
                    frequency=np.bincount(q.argmax(1), minlength=8).tolist(),
                    mean_peak=float(q.max(1).mean()),
                )
            else:
                summary[fit.name(seed, role)] = audit.describe(bits, scores[role])
    if len(saved) != len(seeds()) * len(fit.POLICIES):
        raise ValueError("Expected different fitted adapters")
    u = audit.units(bits)
    draft = np.array([q["score"][0] for q in rows])
    return dict(
        **inputs.binding(),
        run=run,
        checks=checks,
        training_metrics=summary,
        rows=len(rows),
        informative=int((u.min(1) != u.max(1)).sum()),
        scores=(u.mean(0) / 16).tolist(),
        draft=float(draft.mean()),
        retries=int((draft < 1).sum()),
        oracle=float(u.max(1).mean() / 16),
    )


@torch.no_grad()
def one_at_a_time(net, codec, states, check, weights):
    """The leading dimension is one for every query, including the frozen base."""
    torch.manual_seed(seeds()[0])
    player = fit.Player(net, codec)
    out = {}
    names = [("base", None, "base")] + [
        (fit.name(s, k), s, k) for s in seeds() for k in fit.POLICIES
    ]
    for name, seed, role in names:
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
        rows = []
        for i in range(len(states)):
            check()
            args = states.take(slice(i, i + 1))
            rows.append(player(*args)[:, section])
        out[name] = torch.cat(rows).contiguous().cpu()
        print("single", name, len(states), flush=True)
    return out


def factors(folder, training):
    def read(seed, role):
        key = role + ".safetensors"
        path = folder / str(seed) / key
        if digest(path) != training["seeds"][str(seed)]["files"][key]:
            raise ValueError("Different adapter")
        return fit.fit.reader(path)

    return read


def predict(root, observations, ck, *, reserve=10, guard=False):
    """One actual and one deliberately scrambled request per installation."""
    models = root / "models"
    folder = root / "predict"
    training = fit.read(models / "fit.json")
    if (
        training != fit.read(r.FIT)["run"]
        or training["source"] != source()
        or any(training[k] != v for k, v in inputs.binding().items())
    ):
        raise ValueError("Training differs from the published fit")
    frozen = dict(**inputs.proposed(), observations=fingerprint(observations), source=source())
    with league.lock(folder, verify=False):
        cache.budget(root, reserve, 4_000_000)
        league.ensure(folder / "plan.json", frozen, verify=False)
        with blocks.Guard(mib=fit.CAP_MIB, reserve=fit.RESERVE, local=guard) as check:
            net = blocks.Weights(backbone.checkpoint("gpt-oss", ck))
            for mode in MODES:
                meta = folder / (mode + ".json")
                if meta.exists():
                    continue
                codec, tokens, plan = prepare(observations, ck, mode)
                states, info = features(net, tokens, plan, check)
                start = time.monotonic()
                scores = one_at_a_time(net, codec, states, check, factors(models, training))
                audit.decisions(scores, len(observations))
                file = folder / (mode + ".safetensors")
                save(scores, file)
                atomic_json(
                    meta,
                    dict(
                        **frozen,
                        prefix=info,
                        scores=digest(file),
                        resources=blocks.stats(),
                        seconds=time.monotonic() - start,
                    ),
                )
                del states, scores


def proposal(folder, rows, observations, ck):
    """Publicly commit all proposed answers, including those a full draft would skip."""
    frozen = dict(**inputs.proposed(), observations=fingerprint(observations), source=source())
    trained = fit.read(r.FIT)["run"]
    if trained["games"] != fingerprint(rows) or trained["source"] != source():
        raise ValueError("Wrong training outcomes")
    output = {**frozen, "controls": game.Rules(rows).controls(observations)}
    for mode in MODES:
        _, tokens, plan = prepare(observations, ck, mode)
        meta = fit.read(folder / (mode + ".json"))
        path = folder / (mode + ".safetensors")
        if (
            any(meta[k] != v for k, v in frozen.items())
            or meta["scores"] != digest(path)
            or meta["prefix"]["plan"] != plan
        ):
            raise ValueError("Unmatched checkpoint, prompts or prediction file")
        logits, choices = audit.decisions(fit.fit.reader(path), len(tokens.ids))
        output[mode] = dict(logits=logits, choices=choices, run=meta)
    same = [i for i, (_, v) in enumerate(observations) if v == game.swap(v)]
    if any(
        output["observed"]["logits"][k][i] != output["swapped"]["logits"][k][i]
        for k in output["observed"]["logits"]
        for i in same
    ):
        raise ValueError("Identical prompts produced different scores across direction checks")
    output["unchanged_feedback"] = same
    return output
