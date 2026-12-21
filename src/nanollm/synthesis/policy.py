"""A product of five discrete choices read from one autoregressive model state."""

from __future__ import annotations

import torch

from nanollm.posttrain.encode import ACTION_ID, ACTIONS
from nanollm.posttrain.mix import Mix
from nanollm.posttrain.validity import invalid_nll

WIDTH = 61


def slots(device):
    return torch.tensor(
        [[ACTION_ID[f"{i}{v:02d}"] for v in range(WIDTH)] for i in range(5)], device=device
    )


def log_policy(logits, fields, allowed):
    if logits.shape != (len(allowed), len(ACTIONS)) or allowed.shape[1:] != (5, WIDTH):
        raise ValueError("Mismatched assembly readout")
    return logits[:, fields].float().masked_fill(~allowed, -1.0e30).log_softmax(-1)


def likelihood(logp, designs):
    """Sum conditional field log probabilities on complete programs, one or many per prompt."""
    if designs.ndim != 3 or designs.shape[0] != len(logp) or designs.shape[-1] != 5:
        raise ValueError("Expected [batch, programs, 5] integer designs")
    return logp.gather(2, designs.transpose(1, 2)).sum(1)


def kl_entropy(logp, reference):
    if reference.requires_grad or reference.shape != logp.shape:
        raise ValueError("KL needs a matching frozen policy")
    p = logp.exp()
    return (p * (logp - reference)).sum((1, 2)), -(p * logp).sum((1, 2))


@torch.no_grad()
def draw(logp, k):
    if logp.ndim != 3 or logp.shape[1] != 5 or k < 1:
        raise ValueError("Malformed distribution")
    ids = torch.multinomial(logp.exp().flatten(0, 1), k, replacement=True)
    return ids.reshape(len(logp), 5, k).transpose(1, 2)


def league_loss(logp, moves, reward, reference, cfg):
    count = moves.shape[1]
    if count < 2 or reward.requires_grad or reward.shape != moves.shape[:2]:
        raise ValueError("Missing independent matches")
    advantage = (reward - reward.mean(1, keepdim=True)) * (count / (count - 1))
    loss = -(advantage * likelihood(logp, moves)).mean(1)
    kl, entropy = kl_entropy(logp, reference)
    return loss + cfg["kl"] * kl - cfg["entropy"] * entropy, kl.detach(), entropy.detach()


class Batch(Mix):
    """The staging file stores the stock reference code. Only actual five-field labels train."""

    def __init__(self, ds, observations, domain, device):
        super().__init__([ds], device)
        if any(a != b.cache_input(domain) for a, b in zip(self.rows, observations, strict=True)):
            raise ValueError("Input ordering changed")
        roles = {b.role for b in observations}
        if len(roles) != 1:
            raise ValueError("Mixed partition")
        self.role = roles.pop()
        self.request = [b.request for b in observations]
        self.flat = self.allowed
        self.fields = slots(device)
        self.allowed = self.flat[:, self.fields]
        if not self.allowed.any(2).all() or self.allowed.sum() != self.flat.sum():
            raise ValueError("Missing or conflicting token groups")
        self.target = None
        if self.role == "supervision":
            self.target = torch.tensor([b.program for b in observations], device=device)
            if not self.allowed.gather(2, self.target.unsqueeze(-1)).all():
                raise ValueError("Invalid supervisor program")

    def policies(self, ids, scores, other):
        policy = log_policy(scores, self.fields, self.allowed[ids])
        format_cost = invalid_nll(scores, other, self.flat[ids])
        return policy, format_cost

    @torch.no_grad()
    def snapshot(self, decoder, temperature):
        if temperature != 1:
            raise ValueError("Unexpected assembly temperature")
        logits, _ = self.predict(decoder)
        return log_policy(logits, self.fields, self.allowed)
