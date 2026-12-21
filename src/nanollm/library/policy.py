"""A constrained distribution over whole programs, scored by the five assembly fields."""

from __future__ import annotations

import math

import numpy as np
import torch

from nanollm.posttrain.arena import duel
from nanollm.posttrain.learn import gradient_loss
from nanollm.posttrain.optimize import schedule
from nanollm.posttrain.validity import invalid_nll
from nanollm.synthesis import engine, matches, policy, teachers

from . import physical


def joint(fields, entries):
    """Condition the product distribution on a finite set of complete programs."""
    return policy.likelihood(fields, entries).log_softmax(-1)


def boards(observations, library):
    return [physical.programs(x.request.window, library) for x in observations]


class LibraryBatch(policy.Batch):
    """Use the exact upstream inputs. Derive learning targets from new trials only."""

    def __init__(self, ds, obs, domain, device, archive, values):
        super().__init__(ds, obs, domain, device)
        if set(self.request) != set(values) or len(values) != len(self.request):
            raise ValueError("A library score is missing or repeated")
        self.field_mask = self.allowed
        self.programs = torch.tensor(boards(obs, archive), device=device, dtype=torch.long)
        if not self.field_mask.gather(2, self.programs.transpose(1, 2)).all():
            raise ValueError("Invalid library action")
        self.rewards = torch.as_tensor(
            [values[r] for r in self.request], device=device, dtype=torch.float64
        )
        if self.rewards.shape != self.programs.shape[:2] or not torch.isfinite(self.rewards).all():
            raise ValueError("Expected one score per request and entry")
        self.allowed = torch.ones_like(self.rewards, dtype=torch.bool)
        self.target = self.rewards.argmax(-1) if self.role == "supervision" else None

    def distribution(self, ids, logits):
        return joint(
            policy.log_policy(logits, self.fields, self.field_mask[ids]), self.programs[ids]
        )

    @torch.no_grad()
    def snapshot(self, decoder, temperature):
        if temperature != 1:
            raise ValueError("Unexpected library temperature")
        logits, _ = self.predict(decoder)
        return self.distribution(slice(None), logits)


def play_values(utilities, left, right):
    if (
        left.ndim != 2
        or right.shape != left.shape
        or len(utilities) != len(left)
        or left.shape[1] < 2
        or utilities.ndim != 2
    ):
        raise ValueError("Unpaired programs")
    return utilities.gather(1, left), utilities.gather(1, right)


class Engine(engine.Engine):
    """Keep the upstream optimizer and restart protocol. The action is now one library entry."""

    @torch.no_grad()
    def sample(self, ids, logp):
        if not self.league:
            raise ValueError("Missing initial opponent")
        n = self.cfg["rivals"]
        left = torch.multinomial(logp.exp(), n, replacement=True)
        histories = torch.stack([p[ids] for p in self.league], dim=1)
        opponent = torch.randint(len(self.league), (len(ids),), device=ids.device)
        old = histories[torch.arange(len(ids), device=ids.device), opponent]
        mask = torch.rand(len(ids), device=ids.device) < 0.5
        rival = torch.where(mask[:, None], logp, old)
        right = torch.multinomial(rival.exp(), n, replacement=True)
        owners = opponent.masked_fill(mask, -1)
        a, b = play_values(self.play.rewards[ids], left, right)
        payoff = duel(a.cpu().numpy(), b.cpu().numpy())[0]
        return (
            left,
            right,
            owners,
            a,
            b,
            torch.as_tensor(payoff, device=ids.device, dtype=logp.dtype),
        )

    def advance(self, step, index):
        epoch, batches = step
        torch.manual_seed(self.seed + index)
        rate = schedule(index, self.total, 0.05)
        for group, name in zip(self.optimizer.param_groups, ("lr", "head_lr"), strict=True):
            group["lr"] = self.cfg[name] * rate
        total = sum(len(b) for b in batches)
        tokens = sum(b.source.tokens for b in batches)
        self.optimizer.zero_grad(set_to_none=True)
        records = []
        stats = {}
        for b in batches:
            ids = b.ids
            logits, z = self.decoder(b.source.read(self.pool.device))
            logp = self.pool.distribution(ids, logits)
            regularizer = invalid_nll(logits, z, self.pool.flat[ids]).mean()
            if self.phase == "sft":
                labels = self.train.target[ids]
                loss = torch.nn.functional.nll_loss(logp, labels)
                values = dict(
                    ce=loss.detach(), accuracy=(logp.detach().argmax(-1) == labels).float().mean()
                )
            else:
                left, right, owners, a, opp, reward = self.sample(ids, logp)
                loss, kl, entropy = gradient_loss(
                    logp, left, reward, self.league[0][ids], self.cfg["kl"], self.cfg["entropy"]
                )
                records.append(
                    dict(
                        requests=ids.tolist(),
                        opponent=owners.tolist(),
                        left=left.tolist(),
                        right=right.tolist(),
                        reward=reward.tolist(),
                    )
                )
                values = dict(
                    kl=kl,
                    entropy=entropy,
                    utility=a.mean(),
                    opponent=opp.mean(),
                    payoff=reward.mean(),
                    win=(reward > 0).float().mean(),
                    tie=(reward == 0).float().mean(),
                )
            cost = loss + self.cfg["format"] * regularizer
            weight = len(b) / total
            (weight * cost).backward()
            values.update(loss=cost.detach(), format_nll=regularizer.detach())
            for k, v in values.items():
                stats[k] = stats.get(k, 0.0) + float(v) * weight
        if not all(math.isfinite(v) for v in stats.values()):
            raise ValueError("Nonfinite program training metrics")
        norm = torch.nn.utils.clip_grad_norm_(self.decoder.trained(), 1.0, error_if_nonfinite=True)
        if records:
            teachers.persist(
                self.folder / "matches" / f"step-{index:04d}.json",
                dict(recipe=self.identity, index=index, epoch=epoch, batches=records),
            )
        self.optimizer.step()
        return dict(
            **stats,
            rows=total,
            tokens=tokens,
            duels=self.cfg["rivals"] * total if records else 0,
            attention_lr=self.optimizer.param_groups[0]["lr"],
            head_lr=self.optimizer.param_groups[1]["lr"],
            grad_norm=float(norm),
        )


def selection(block, j):
    if type(j) is not int or not 0 <= j < len(block["programs"]):
        raise ValueError("Invalid entry")
    obs = block["physical"][j]
    return dict(
        index=block["index"],
        request=block["request"],
        conditions=block["conditions"],
        library_index=j,
        attempts=[
            dict(program=block["programs"][j], outcomes=obs, utility=physical.space.robustness(obs))
        ],
    )


class Validation:
    def __init__(self, pool, blocks):
        # Physics is indexed in mesh order. Cached prompts have a deterministic shuffle.
        keyed = {physical.space.Request.read(b["request"]): b for b in blocks}
        if (
            set(keyed) != set(pool.request)
            or len(keyed) != len(blocks)
            or [b["index"] for b in blocks] != list(range(len(blocks)))
        ):
            raise ValueError("Unexpected physical request index")
        blocks = [keyed[r] for r in pool.request]
        if (
            pool.role != "validation"
            or len(blocks) != len(pool)
            or any(
                b["request"] != pool.request[i].record()
                or b["programs"] != pool.programs[i].tolist()
                for i, b in enumerate(blocks)
            )
        ):
            raise ValueError("Validation library mismatch")
        self.blocks = blocks
        self.pool = pool

    def summarize(self, logits, z, *, predictions):
        if not predictions or not torch.isfinite(logits).all() or not torch.isfinite(z).all():
            raise ValueError("Invalid library logits")
        best = self.pool.distribution(slice(None), logits).argmax(-1).tolist()
        rows = [selection(b, i) for b, i in zip(self.blocks, best, strict=True)]
        return matches.summary(rows), rows


def check_contests(folder, cfg, values, version):
    """Reproduce each payoff from two chosen indices and the reserved play tables."""
    counts = cfg["rl"]
    covered = set()
    hashes = {}
    duels = 0
    inputs = np.asarray(values, dtype=float)
    steps = physical.read(folder / "result.json")["updates"]
    for index in range(steps):
        path = folder / "matches" / f"step-{index:04d}.json"
        row = physical.read(path)
        epoch = row["epoch"]
        if (
            row["recipe"] != version
            or row["index"] != index
            or not 0 <= epoch < counts["epochs"]
            or not row["batches"]
        ):
            raise ValueError("Changed match identity")
        hashes[path.name] = physical.digest(path)
        for block in row["batches"]:
            requests = block["requests"]
            for i, k in zip(requests, block["opponent"], strict=True):
                if (
                    type(i) is not int
                    or not 0 <= i < len(values)
                    or (epoch, i) in covered
                    or type(k) is not int
                    or not -1 <= k <= epoch
                ):
                    raise ValueError("Repeated request or unknown opponent")
                covered.add((epoch, i))
            left, right = (np.asarray(block[k]) for k in ("left", "right"))
            if any(
                m.shape != (len(requests), counts["rivals"])
                or m.dtype.kind not in "iu"
                or m.min() < 0
                or m.max() >= inputs.shape[1]
                for m in (left, right)
            ):
                raise ValueError("Choice outside the library")
            i = np.asarray(requests)[:, None]
            expected = duel(inputs[i, left], inputs[i, right])[0].astype("float32")
            if expected.tolist() != block["reward"]:
                raise ValueError("Changed game outcome")
            duels += int(left.size)
    if (
        len(covered) != counts["epochs"] * len(values)
        or len(list((folder / "matches").glob("step-*.json"))) != steps
    ):
        raise ValueError("Incomplete league")
    return dict(
        duels=duels, updates=steps, measurements=inputs.size, records=physical.fingerprint(hashes)
    )
