"""Recompute every objective and readout derivative on the CPU from the recorded scores."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from atompile.fetch import digest
from nanollm.rival import league

from . import drive_package
from . import sign_fit as run

a, p = run.cpu, run.p
read = run.fit.fit.reader
METRIC_TOL = 2.0e-10
GRAD_TOL = 2.0e-9


def array(t, shape, dtype=np.float32):
    x = t.numpy()
    if x.dtype != dtype or x.shape != shape or not np.isfinite(x).all():
        raise ValueError("Malformed or nonfinite trace tensor")
    return x


def scores(path, key):
    doc = read(path)
    if set(doc) != {key}:
        raise ValueError("Expected just the action scores")
    return array(doc[key], (p.TRAIN, a.COLS))


def adapters(home):
    expected = drive_package.shapes()
    for role in run.ROLES:
        values = read(home / (role + ".safetensors"))
        if (
            values.keys() != expected.keys()
            or sum(t.numel() for t in values.values()) != run.fit.PARAMETERS
            or any(not np.any(array(t, expected[k])) for k, t in values.items())
        ):
            raise ValueError("Different or unused GPT-OSS projections")


def order(seed, epoch, phase):
    return p.order(seed, epoch, "teach" if phase == "supervised" else "game")


def load_epoch(data, raw, seed, phase, e, summary):
    n = p.TRAIN
    steps = n // p.GROUP
    q = {k: data[f"{e}.{k}"] for k in ("gradients", "norms", "metrics", "order")}
    rows = array(q["order"], (steps, p.GROUP), np.int64)
    if rows.tolist() != order(seed, e, phase):
        raise ValueError("Different training sequence")
    g = array(q["gradients"], (n, a.COLS))
    v = array(q["metrics"], (n, len(a.LOSS)), np.float64)
    norms = array(q["norms"], (steps, 2))
    if (norms < 0).any() or not np.all(norms.any(0)) or run.summary(e, q) != summary:
        raise ValueError("Bad parameter norms or epoch summary")
    values = array(raw[f"{e}.raw"], (n, a.COLS * 2))
    return rows.reshape(-1), g, v, values[:, : a.COLS], values[:, a.COLS :]


def verify_epoch(values, bank, phase, cfg, anchors, *, block=64):
    """Score groups in wider CPU batches, then rescale to optimizer minibatches."""
    idx, grad, metrics, z, neutral = values
    n = len(idx)
    if not (
        0 < block <= p.TRAIN
        and block % p.GROUP == 0
        and n % p.GROUP == 0
        and grad.shape == z.shape == neutral.shape == (n, a.COLS)
        and metrics.shape == (n, len(a.LOSS))
    ):
        raise ValueError("Unaligned epoch data")
    delta = error = 0.0
    for offset in range(0, n, block):
        sl = slice(offset, offset + block)
        key = idx[sl]
        ref = None if anchors is None else tuple(x[key] for x in anchors)
        expected, derivative = a.replay(bank, key, z[sl], neutral[sl], cfg, phase, anchors=ref)
        derivative *= len(key) / p.GROUP
        delta = max(delta, float(np.abs(expected - metrics[sl]).max()))
        error = max(error, float(np.abs(derivative - grad[sl]).max()))
    if delta > METRIC_TOL or error > GRAD_TOL:
        raise ValueError(f"Independent loss or derivative mismatch: {delta}, {error}")
    return delta, error


def inspect_phase(bank, root, readouts, job, seed, phase, record, cfg, anchors):
    home = run.folder(root, seed, phase)
    path = run.folder(readouts, seed, phase).with_suffix(".safetensors")
    if home.is_symlink() or record != run.complete(home, path, job, seed, phase):
        raise ValueError("Different checkpoint or training receipt")
    adapters(home)
    trace = read(home / "history.safetensors")
    raw = read(path)
    pre = phase == "supervised"
    rounds = cfg["supervised_epochs" if pre else "game_epochs"]
    if len(trace) != 4 * rounds or len(raw) != rounds or len(record["history"]) != rounds:
        raise ValueError("Missing or unexpected epoch")
    errors = []
    for e in range(rounds):
        args = load_epoch(trace, raw, seed, phase, e, record["history"][e])
        if pre and e == 0 and not np.array_equal(args[3][: p.GROUP], args[4][: p.GROUP]):
            raise ValueError("First scores differ from the base model")
        errors.append(verify_epoch(args, bank, phase, cfg, anchors))
    note = dict(
        steps=rounds * p.TRAIN // p.GROUP,
        rows=rounds * p.TRAIN,
        error=max(x[0] for x in errors),
        gradient_error=max(x[1] for x in errors),
    )
    print(seed, phase, note, flush=True)
    return note, scores(home / "result.safetensors", "pair")


def consistency(root, readouts, seed, cfg):
    """Both branches must use identical batches, base scores and starting readouts."""
    paths = [run.folder(readouts, seed, f).with_suffix(".safetensors") for f in p.STAGES[1:]]
    left, right = map(read, paths)
    for e in range(cfg["game_epochs"]):
        a1, a2 = left[f"{e}.raw"].numpy(), right[f"{e}.raw"].numpy()
        if not np.array_equal(a1[:, a.COLS :], a2[:, a.COLS :]) or (
            not e and not np.array_equal(a1[: p.GROUP], a2[: p.GROUP])
        ):
            raise ValueError("The fixed and self-play branches did not start equally")
    return digest(run.folder(root, seed, "supervised") / "result.safetensors")


def audit(root, readouts, plan, doc, bank, codec):
    trace = run.fit.read(root / "fit.json")
    notes = trace["parts"]
    if (
        run.fit.read(root / "plan.json") != plan
        or set(notes) != set(doc["groups"]["train"])
        or any(notes[k]["plan"] != entry for k, entry in doc["groups"]["train"].items())
        or set(trace["seeds"]) != {str(s) for s in p.SEEDS}
    ):
        raise ValueError("Changed training plan")
    for i, _, entry in run.enc.chunks(codec, plan["tokenizer"], bank, "train"):
        if doc["groups"]["train"][str(i)] != entry:
            raise ValueError("Reconstructed training prompts differ")
    bank = a.lessons(bank)
    base = root / "base.safetensors"
    job = run.prior.binding(digest(root / "plan.json"), notes, digest(base))
    if trace["job"] != job:
        raise ValueError("Mismatched activations or baseline")
    neutral = scores(base, "base")
    if not np.array_equal(*np.split(neutral, 2, axis=1)):
        raise ValueError("Unshared base readout")
    cfg = plan["optimizer"]
    log = {}
    keys = set()
    for seed in p.SEEDS:
        records = trace["seeds"][str(seed)]
        if set(records) != set(p.STAGES):
            raise ValueError("Missing phase")
        output = {}
        anchors = None
        for phase in p.STAGES:
            entry = records[phase]
            checked, final = inspect_phase(
                bank, root, readouts, job, seed, phase, entry, cfg, anchors
            )
            keys.update(entry["adapters"].values())
            output[phase] = checked
            if phase == "supervised":
                anchors = final, neutral
        output["reference"] = consistency(root, readouts, seed, cfg)
        log[str(seed)] = output
    if len(keys) != len(p.SEEDS) * len(p.STAGES) * len(run.ROLES):
        raise ValueError("Expected distinct adapters")
    stages = [s[f] for s in log.values() for f in p.STAGES]
    return dict(
        version="sign-fit-1",
        plan=plan,
        run=trace,
        audit=digest(Path(__file__)),
        checks=log,
        steps=sum(x["steps"] for x in stages),
        rows=sum(x["rows"] for x in stages),
        adapters=len(keys),
        error=max(x["error"] for x in stages),
        gradient_error=max(x["gradient_error"] for x in stages),
    )


def checked(root, readouts, tokens, ck):
    args = run.manifest(tokens, ck)
    with league.lock(root, verify=True), league.lock(readouts, verify=True):
        if (
            root.is_symlink()
            or readouts.is_symlink()
            or any(f.is_symlink() for parent in (root, readouts) for f in parent.iterdir())
        ):
            raise ValueError("Unexpected training link")
        return audit(root, readouts, *args)
