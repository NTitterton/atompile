"""Use the exact rollout activations for the six policy gradients."""

from __future__ import annotations

import torch

from nanollm.rival.policy import advantages

from . import generate, head, study, supervised


def compact(tape, draws):
    """Merge identical prompt states. Restore all generated positions bit for bit."""
    tape.validate()
    n = len(tape.lengths)
    if type(draws) is not int or draws < 1 or n % draws:
        raise ValueError("Incomplete rollout group")
    pos = tape.lengths[:, None] + torch.arange(head.N_FIELDS - 1)[None, :]
    rows = torch.arange(n)[:, None]
    result = dict(
        prompt=tape.hidden[::draws].clone(),
        counts=tape.lengths[::draws].clone(),
        tokens=tape.hidden[rows, pos],
        choices=tape.choices,
        probabilities=tape.probabilities,
    )
    replay = expand(result, draws)
    if not torch.equal(replay.hidden, tape.hidden) or not torch.equal(replay.lengths, tape.lengths):
        raise ValueError("Actions were not sampled on the same parent")
    return result


def expand(data, draws):
    if set(data) != {"prompt", "counts", "tokens", "choices", "probabilities"}:
        raise ValueError("Wrong on-policy arrays")
    lengths = data["counts"].repeat_interleave(draws)
    hidden = data["prompt"].repeat_interleave(draws, dim=0)
    pos = lengths[:, None] + torch.arange(head.N_FIELDS - 1)[None, :]
    if (
        data["tokens"].shape != (*pos.shape, hidden.shape[-1])
        or pos.max() >= hidden.shape[1]
        or lengths.min() < 1
    ):
        raise ValueError("Wrong on-policy extension")
    hidden[torch.arange(len(lengths))[:, None], pos] = data["tokens"]
    return generate.Tape(hidden, lengths, data["choices"], data["probabilities"]).validate()


def pack_optimizer(editor, opt):
    out = {}
    for name, p in editor.named_parameters():
        if not p.requires_grad:
            continue
        fields = opt.state[p]
        if set(fields) != {"step", "exp_avg", "exp_avg_sq"}:
            raise ValueError("Incomplete optimizer")
        for k, v in fields.items():
            out[f"{name}/{k}"] = v.detach().cpu()
    return out


def unpack_optimizer(editor, opt, data, step):
    by_key = dict(data)
    for name, p in editor.named_parameters():
        if not p.requires_grad:
            continue
        for k in ("step", "exp_avg", "exp_avg_sq"):
            value = by_key.pop(f"{name}/{k}")
            if (
                not torch.isfinite(value).all()
                or value.dtype != torch.float32
                or (
                    value.numel() != 1 or float(value) != step
                    if k == "step"
                    else value.shape != p.shape
                )
            ):
                raise ValueError("Corrupt optimizer")
            opt.state[p][k] = value.clone() if k == "step" else value.to(p.device, copy=True)
    if by_key:
        raise ValueError("Unexpected optimizer state")


def component(logp, anchor, chosen, advantage, diagnosis, legal, cfg):
    """A baseline from the other three independently sampled proposals.

    Compute regularizers only over the legal field. Avoid differentiating
    an expression such as zero times minus infinity at a masked token.
    """
    actions = logp.gather(1, chosen[:, None]).squeeze(1)
    allowed = logp[:, legal]
    p = allowed.exp()
    gain = -(actions * advantage).sum()
    kl = (p * (allowed - anchor[:, legal])).sum()
    entropy = -(p * allowed).sum()
    supervised = (
        -logp.gather(1, diagnosis[:, None]).sum() if diagnosis is not None else gain.new_zeros(())
    )
    cost = gain + cfg["anchor"] * kl - cfg["entropy"] * entropy + cfg["diagnosis"] * supervised
    return cost, torch.stack((gain, kl, entropy, supervised)).detach()


def gradients(editor, tape, cfg, advantage, diagnoses, prior, check):
    n = len(tape.lengths)
    device = editor.tokens.device
    diagnostics = torch.tensor(diagnoses, dtype=torch.long, device=device).repeat_interleave(
        cfg["children"]
    )
    if advantage.shape != (n,) or diagnostics.shape != (n,):
        raise ValueError("Actions and simulator outcomes do not align")
    stats = torch.zeros(4, dtype=torch.float64)
    difference = 0.0
    chosen_difference = 0.0
    for field in range(head.N_FIELDS):
        for group in supervised.chunks(list(range(n)), study.settings()["supervise"]["microbatch"]):
            check()
            x, lengths = generate.device_batch(tape.hidden, tape.lengths, group, editor)
            logp = generate.scores(editor, x, lengths, field, cfg["temperature"])
            previous = tape.probabilities[group, field]
            now = logp.detach().cpu()
            selected = tape.choices[group, field]
            target = selected[:, None]
            difference = max(difference, float((now.exp() - previous).abs().max()))
            chosen_difference = max(
                chosen_difference,
                float((now.gather(1, target) - previous.gather(1, target).log()).abs().max()),
            )
            if difference > 1e-5 or chosen_difference > 2e-4:
                raise ValueError("Sampling and learning policy probabilities disagree")
            cost, report = component(
                logp,
                prior[group, field].to(device),
                selected.to(device),
                advantage[group].to(device),
                diagnostics[group] if field == 0 else None,
                editor.legal[field],
                cfg,
            )
            if not torch.isfinite(cost):
                raise ValueError("Invalid policy loss")
            (cost / n).backward()
            stats += report.cpu().double() / n
    detail = dict(zip(("policy", "kl", "entropy", "diagnosis_nll"), stats.tolist(), strict=True))
    return dict(
        **detail,
        largest_probability_difference=difference,
        largest_action_log_difference=chosen_difference,
    )


@torch.no_grad()
def reference(editor, tape, cfg, check):
    result = torch.empty_like(tape.probabilities)
    batch = study.settings()["supervise"]["microbatch"]
    for field in range(head.N_FIELDS):
        for group in supervised.chunks(list(range(len(tape.lengths))), batch):
            check()
            x, lengths = generate.device_batch(tape.hidden, tape.lengths, group, editor)
            result[group, field] = generate.scores(
                editor, x, lengths, field, cfg["temperature"]
            ).cpu()
    return result


def learn(editor, tape, anchor, current, opt_state, step, rewards, diagnoses, check):
    """One update from one entirely new set of repairs and simulator outcomes."""
    tape.validate()
    cfg = study.settings()["league"]
    if (
        rewards.ndim != 2
        or rewards.shape[1] != cfg["children"]
        or not torch.isfinite(rewards).all()
        or (opt_state is None) != (step == 0)
    ):
        raise ValueError("Invalid policy update")
    editor.restore(anchor)
    baseline = reference(editor, tape, cfg, check)
    editor.restore(current)
    opt = supervised.optimize_for(editor, cfg)
    if step:
        unpack_optimizer(editor, opt, opt_state, step)
    adv = advantages(rewards).flatten().float().cpu()
    opt.zero_grad(set_to_none=True)
    metrics = gradients(editor, tape, cfg, adv, diagnoses, baseline, check)
    norm = torch.nn.utils.clip_grad_norm_(editor.trained(), cfg["clip"], error_if_nonfinite=True)
    opt.step()
    if not all(torch.isfinite(p).all() for p in editor.trained()):
        raise ValueError("Nonfinite adapter update")
    # On CPU detach().cpu() alone can alias a later restore on this module.
    updated = {key: value.clone() for key, value in editor.weights().items()}
    return dict(**metrics, norm=float(norm)), updated, pack_optimizer(editor, opt)
