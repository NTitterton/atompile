"""Small, sealed continuation of the selected placement model on measured steady motors."""

from __future__ import annotations

import math
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from atompile.fetch import atomic_json, digest
from nanollm.posttrain import backbone, boundaries, decoder, inference
from nanollm.posttrain.adapter import Readout
from nanollm.posttrain.encode import ACTION_ID, ACTIONS, signature
from nanollm.posttrain.learn import gradient_loss
from nanollm.posttrain.optimize import optimizer_for
from nanollm.posttrain.text import Encoding

from . import commission as study
from . import commission_choices as choices

PARENT = Path("artifacts/models/nanollm")
MANIFEST = "e3b40785c29e65909241a225ed9808554865e799dfc52304eb0e91a6c7063016"


def source():
    path = PARENT / "designer.json"
    if digest(path) != MANIFEST:
        raise ValueError("The selected placement parent changed")
    info = study.read(path)
    if any(digest(PARENT / k) != v for k, v in info["files"].items()):
        raise ValueError("Changed placement factors")
    return info


def gather(info, data, codec):
    """Cache exact input and parity target on the host. Use only teaching rows for scaling."""
    t = time.monotonic()
    model = backbone.load(info["model"])
    device = model.projection.weight.device
    cfg = decoder.LoRAConfig(**info["attention"])
    tokens = torch.tensor([codec.single(k) for k in ACTIONS])
    if tokens.tolist() != info["token_ids"]:
        raise ValueError("Unexpected vocabulary")
    readout = Readout(
        model.projection.weight.detach().index_select(0, tokens.to(device)).cpu(),
        tokens,
        model.projection.out_features,
        model.softcap,
    )
    batches = {}
    records = {}
    for role in study.ROLES:
        seqs = [(i, codec.prompt(s)) for i, s in enumerate(data.prompts[role])]
        if not seqs or min(len(s) for _, s in seqs) < 1 or max(len(s) for _, s in seqs) > 512:
            raise ValueError("Unexpected prompt length")
        batches[role] = []
        for j in range(0, len(seqs), 16):
            ids, x, lengths = boundaries.padded(seqs[j : j + 16], codec.pad, device)
            entry = decoder.capture(model, cfg.depth, x, lengths)
            batches[role].append((ids, {k: v.cpu() for k, v in entry.items()}))
        records[role] = dict(
            rows=len(seqs), tokens=sum(len(s) for _, s in seqs), encoded=study.fingerprint(seqs)
        )
        print("cached", role, records[role], flush=True)
    ref = torch.cat([b["reference"] for _, b in batches["supervision"]])
    scale = 1 / float(ref.float().square().mean().sqrt())
    policy = boundaries.compact(model, cfg, readout, scale)
    difference = []
    with torch.no_grad():
        for group in batches.values():
            for _, b in group:
                pred = policy.hidden({k: v.to(device) for k, v in b.items()}).float()
                reference = b["reference"].to(device).float()
                difference.append(
                    float((pred - reference).norm() / reference.norm().clamp_min(1e-6))
                )
    if not all(0 <= x < 0.01 for x in difference):
        raise ValueError("Decoder parity failed")
    policy.restore(inference.read_factors(PARENT, model, policy))
    return (
        policy,
        batches,
        dict(
            roles=records,
            scale=scale,
            comparison=difference,
            seconds=time.monotonic() - t,
            parameters=sum(x.numel() for x in policy.trained()),
            model=signature(info["model"]),
        ),
    )


def distribution(scores, outside, index):
    """Legal log probabilities and negative log mass under the complete vocabulary."""
    z = scores.index_select(1, index).float()
    total = torch.logaddexp(scores.float().logsumexp(-1), outside.float())
    return z.log_softmax(-1), total - z.logsumexp(-1)


@torch.no_grad()
def duels(logp, earlier, u, group):
    """Independent partners per match, with a fair current/historical coin."""
    n, m = logp.shape
    if not earlier or group < 2 or u.shape != logp.shape or not torch.isfinite(u).all():
        raise ValueError("Bad game")
    device = logp.device
    a = torch.multinomial(logp.exp(), group, replacement=True)
    j = torch.randint(len(earlier), (n, group), device=device)
    j = torch.where(torch.rand(n, group, device=device) < 0.5, -1, j)
    opponents = torch.stack([*earlier, logp], dim=1)[torch.arange(n, device=device)[:, None], j]
    b = torch.multinomial(opponents.reshape(-1, m).exp(), 1).view(n, group)
    margin = u.gather(1, a) - u.gather(1, b)
    reward = 0.5 * (margin.sign() + torch.tanh(3 * margin))
    return a, b, j, reward


def teach(logp, nll, utility, weight):
    """Maximum utility, with deterministic code ordering and no labels on all-tie rows."""
    hi, y = utility.max(1)
    use = hi > utility.min(1).values
    if not use.any():
        return None, 0
    loss = -logp.gather(1, y[:, None]).flatten() + weight * nll
    return loss[use].mean(), int(use.sum())


class Trainer:
    def __init__(self, root, policy, batches, data, p):
        self.root = root
        self.policy = policy
        self.device = policy.projection.weight.device
        self.batches = batches
        self.data = data
        self.schedule = p
        self.index = torch.tensor([ACTION_ID[x] for x in study.CODES], device=self.device)
        self.rng = np.random.default_rng(p["seed"])
        self.scores = {
            r: torch.tensor(x, dtype=torch.float64, device=self.device)
            for r, x in data.rewards.items()
        }
        self.rows = []
        self.games = []
        self.past = []

    def apply(self, b):
        scores, other = self.policy(
            {k: v.to(self.device) for k, v in b.items() if k != "reference"}
        )
        return distribution(scores, other, self.index)

    @torch.no_grad()
    def evaluate(self, role):
        logps = []
        masses = []
        order = []
        for ix, b in self.batches[role]:
            logp, nll = self.apply(b)
            order.extend(ix)
            logps.append(logp)
            masses.append((-nll).exp())
        full = torch.cat(logps)
        mass = torch.cat(masses)
        if (
            order != list(range(len(self.data.prompts[role])))
            or not torch.isfinite(full).all()
            or not torch.isfinite(mass).all()
        ):
            raise ValueError("Incomplete predictions")
        ids = full.argmax(1).tolist()
        return full, [study.CODES[i] for i in ids], float(mass.mean())

    def path(self, name):
        return self.root / "weights" / (name + ".safetensors")

    def load(self, name):
        self.policy.restore(load_file(self.path(name)))

    def record(self, name, training):
        _, pred, mass = self.evaluate("validation")
        idx = [study.CODES.index(c) for c in pred]
        utility = float(self.data.rewards["validation"][np.arange(len(idx)), idx].mean())
        self.policy.checkpoint(self.path(name))
        self.rows.append(
            dict(
                name=name,
                utility=utility,
                predictions=pred,
                legal_mass=mass,
                checkpoint=digest(self.path(name)),
                training=training,
            )
        )
        print("validation", name, utility, "mass", mass, training, flush=True)

    def play(self, ids, epoch, opt, logp, nll, utility):
        prior = [r[ids] for r in self.past]
        a, b, j, reward = duels(logp, prior, utility, opt["group"])
        loss, kl, entropy = gradient_loss(
            logp, a, reward.float(), prior[0], opt["kl"], opt["entropy"]
        )
        for i, key in enumerate(ids):
            self.games.append(
                dict(
                    epoch=epoch,
                    window=key,
                    left=a[i].tolist(),
                    right=b[i].tolist(),
                    opponent=j[i].tolist(),
                    reward=reward[i].tolist(),
                )
            )
        return loss + opt["format"] * nll.mean(), float(kl), float(entropy)

    def loop(self, phase):
        game = phase == "rl"
        role = "play" if game else "supervision"
        opt = self.schedule[phase]
        if game:
            if opt["temperature"] != 1:
                raise ValueError("Expected unit temperature")
            best = max(self.rows, key=lambda h: h["utility"])["name"]
            self.load(best)
            self.past = [self.evaluate(role)[0]]
        optimizer = optimizer_for(self.policy, dict(opt, decay=0.01))
        for epoch in range(1, opt["epochs"] + 1):
            t = time.monotonic()
            losses = []
            divergence = []
            entropies = []
            used = 0
            tokens = 0
            blocks = self.batches[role]
            for i in self.rng.permutation(len(blocks)):
                ids, b = blocks[i]
                if len(ids) != opt["batch"]:
                    raise ValueError("Unexpected batch")
                optimizer.zero_grad(set_to_none=True)
                logp, nll = self.apply(b)
                utility = self.scores[role][ids]
                if game:
                    loss, kl, entropy = self.play(ids, epoch, opt, logp, nll, utility)
                    divergence.append(kl)
                    entropies.append(entropy)
                    used += len(ids)
                else:
                    loss, num = teach(logp, nll, utility, opt["format"])
                    if loss is None:
                        continue
                    used += num
                tokens += int(b["lengths"].sum())
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.policy.trained(), 1.0, error_if_nonfinite=True)
                optimizer.step()
                losses.append(float(loss.detach()))
            if not losses or not all(math.isfinite(x) for x in losses):
                raise ValueError("Invalid update")
            if game:
                self.past.append(self.evaluate(role)[0])
            self.record(
                f"{phase}-{epoch}",
                dict(
                    seconds=time.monotonic() - t,
                    loss=float(np.mean(losses)),
                    updates=len(losses),
                    used=used,
                    tokens=tokens,
                    duels=used * opt["group"] if game else 0,
                    kl=float(np.mean(divergence)) if game else None,
                    entropy=float(np.mean(entropies)) if game else None,
                ),
            )

    def train(self):
        self.record("parent", {})
        self.loop("sft")
        self.loop("rl")
        return choices.rank_epochs(self.rows, self.data.rewards["validation"])

    def predict(self, chosen):
        unique = {}
        for name in dict.fromkeys(chosen.values()):
            self.load(name)
            unique[name] = self.evaluate("test")[1]
        return {k: unique[x] for k, x in chosen.items()}


def export(model, trainer, info, codec, chosen, receipt):
    """Export the selected PEFT module and an independently replayable first example."""
    trainer.load(chosen["recommended"])
    model.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=model.parent) as tmp:
        out = Path(tmp) / "model"
        trainer.policy.export(out)
        paths = {k: digest(out / k) for k in ("adapter_config.json", "adapter_model.safetensors")}
        design = {
            k: info[k] for k in ("model", "revision", "attention", "token_ids", "prompt_template")
        }
        design.update(
            files=paths,
            choice=dict(
                format="commission-v1",
                parent=MANIFEST,
                model=info["model"],
                revision=info["revision"],
                source=info["choice"]["alternatives"][info["choice"]["recommended"]]["sha256"],
                recommended=chosen["recommended"],
                alternatives={
                    h["name"]: dict(sha256=h["checkpoint"], validation=h["utility"])
                    for h in study.read(trainer.root / "fit.json")["history"]
                },
                policies=chosen,
                plan=study.LOCK,
                fit=receipt,
            ),
        )
        atomic_json(out / "designer.json", design)
        text = trainer.data.prompts["test"][0]
        atomic_json(
            out / "example.json",
            dict(
                prompt=text,
                input_ids=codec.prompt(text),
                fields=["adjustment"],
                menus=[list(study.CODES)],
                allowed_token_ids=[[codec.single(c) for c in study.CODES]],
            ),
        )
        if model.exists():
            if {x.name: digest(x) for x in out.iterdir()} != {
                x.name: digest(x) for x in model.iterdir()
            }:
                raise ValueError("Different export already exists")
        else:
            out.rename(model)


def fit(root=study.ROOT, model=choices.MODEL):
    spec = study.settings()
    path = root / "recipe.json"
    stamp = digest(path)
    if study.read(path) != spec:
        raise ValueError("Training sources changed")
    if (root / "sealed.json").exists():
        return choices.locked(root, spec, stamp, model=model)
    if any(p.name[4:8] != "read" for p in (root / "trials/test").glob("*.json")):
        raise ValueError("The long test has already been measured")
    data = choices.inputs(root, spec, stamp)
    info = source()
    seed = spec["plan"]["seed"]
    torch.manual_seed(seed)
    torch.cuda.set_per_process_memory_fraction(0.8)
    codec = Encoding(info["model"])
    policy, batches, meta = gather(info, data, codec)
    print("boundary", meta, flush=True)
    runner = Trainer(root, policy, batches, data, spec["plan"])
    if (root / "fit.json").exists():
        old = study.read(root / "fit.json")
        if (
            old["recipe"] != stamp
            or old["inputs"] != data.receipt()
            or old["duels"] != digest(root / "duels.json")
            or old["parent"] != MANIFEST
            or old["source"] != digest(Path(__file__))
        ):
            raise ValueError("Existing run is incompatible")
        selected = choices.rank_epochs(old["history"], data.rewards["validation"])
        if selected != old["choice"] or any(
            digest(runner.path(h["name"])) != h["checkpoint"] for h in old["history"]
        ):
            raise ValueError("Changed validation or checkpoints")
    else:
        selected = runner.train()
        atomic_json(root / "duels.json", runner.games)
        atomic_json(
            root / "fit.json",
            dict(
                source=digest(Path(__file__)),
                recipe=stamp,
                inputs=data.receipt(),
                parent=MANIFEST,
                cache=meta,
                history=runner.rows,
                duels=digest(root / "duels.json"),
                choice=selected,
                peak_gpu_bytes=torch.cuda.max_memory_allocated(),
            ),
        )
    receipt = digest(root / "fit.json")
    predictions = runner.predict(selected)
    export(model, runner, info, codec, selected, receipt)
    sealed = dict(
        recipe=stamp,
        inputs=data.receipt(),
        choice=selected,
        predictions=predictions,
        fit=receipt,
        designer=digest(model / "designer.json"),
    )
    choices.check_predictions(sealed, data, study.read(root / "fit.json"))
    atomic_json(root / "sealed.json", sealed)
    print("selected", selected, flush=True)
    return choices.locked(root, spec, stamp, model=model)
