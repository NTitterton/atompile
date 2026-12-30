"""What changes when the designer gets the wrong launch report?"""

from __future__ import annotations

import numpy as np

from . import launch_results as grade

c, g = grade.c, grade.g
MODES = ("next", "opposite", "ones")
MODAL = 31
N = g.NEW
K = g.ACTIONS
ARMS = {**{k: [k] for k in c.SINGLE}, **grade.GROUPS}


def masks(rows, mode):
    """The low byte is the first opening. Moving eight openings swaps the 64-bit halves."""
    if (
        mode not in MODES
        or len(rows) != c.N
        or any(not isinstance(r, g.screen.Outcome) for r in rows)
    ):
        raise ValueError("Need the original 144 observations and a known intervention")
    bits = [t.passed for t in rows]
    if mode == "next":
        return bits[1:N] + bits[:1] + bits[N:]
    if mode == "ones":
        return [g.screen.ALL] * N + bits[N:]
    return [(x >> 64) | ((x << 64) & g.screen.ALL) for x in bits[:N]] + bits[N:]


def texts(panel, starting, mode):
    words = c.batch(panel)
    cases = [starting[i] for i in range(g.TRAIN, g.TOTAL)]
    if any(len(q) != 1 for q in cases):
        raise ValueError("No alternative readings during prediction")
    rows = [q[0] for q in cases]
    displayed = masks(rows, mode)
    output = []
    for word, value in zip(words, displayed, strict=True):
        # Synthetic reports exist only in memory. Pass flags are the only exposed field.
        output.append(g.prompt(word, g.screen.Outcome(value, 0, "0" * 64)))
    return output, dict(
        prompts=g.stamp(output),
        drafts=g.stamp(words),
        reports=g.stamp(displayed),
        rows_changed=sum(new != r.passed for r, new in zip(rows[:N], displayed[:N], strict=True)),
        bits_changed=sum(
            (new ^ r.passed).bit_count() for r, new in zip(rows[:N], displayed[:N], strict=True)
        ),
    )


def confirmed(original, changed):
    """Require all 10,752 logits on the last 16 examples to survive unchanged."""
    if any(set(b) != set(c.PLAYERS) for b in (original, changed)):
        raise ValueError("Missing designers or testers")
    for name in c.PLAYERS:
        x, y = [c.raw.values(name, d[name], c.N) for d in (original, changed)]
        if not np.array_equal(x[N:], y[N:]):
            raise ValueError(f"Changed familiar scores for {name}")


def training(starting):
    gains = np.zeros(K, dtype=np.int64)
    for i in range(g.TRAIN):
        delta = g.changes(starting[i]).sum(axis=1)
        gains += np.maximum(0, delta)
    return dict(action=int(gains.argmax()), gains=gains.tolist())


def changes(actions, reference):
    if len(actions) != c.N or len(reference) != c.N:
        raise ValueError("Expected the submitted decisions")
    return sum(x != y for x, y in zip(actions[:N], reference[:N], strict=True))


def submission(panel, doc, data, reference, original):
    confirmed(original, data)
    chosen, _ = c.propose(panel, doc, data)
    moves = chosen["moves"]
    if moves["table"] != reference["moves"]["table"]:
        raise ValueError("The training-only table never reads the feedback")
    return dict(
        picks=chosen,
        changed={
            field: {k: changes(line, reference[field][k]) for k, line in chosen[field].items()}
            for field in ("moves", "conditions")
        },
    )


def outcomes(starting, answers):
    if set(answers) != set(range(g.TRAIN, g.TOTAL)):
        raise ValueError("Expected the complete launch panel")
    out = []
    for i in range(g.TRAIN, g.TRAIN + N):
        if len(answers[i]) != K or len(starting[i]) != 1:
            raise ValueError("Expected the parent and 48 trial results")
        out.append(g.changes([starting[i][0], *answers[i]]).sum(axis=1))
    return np.array(out, dtype=np.int64)


def reassigned(delta, index):
    """Return per-draft numerators of permutation expectations, denominator = draft count."""
    n = len(delta)
    if (
        not n
        or delta.shape != (n, K)
        or index.shape != (n,)
        or delta.dtype.kind != "i"
        or index.dtype.kind != "i"
        or np.any((index < 0) | (index >= K))
        or np.any((delta < -128) | (delta > 128))
    ):
        raise ValueError("Need one legal edit per draft and a complete outcomes matrix")
    freq = np.bincount(index, minlength=K)
    return np.maximum(0, delta) @ freq, delta @ freq


def summary(raw, gain, denom):
    if raw.shape != gain.shape or raw.ndim != 1 or len(raw) != N or denom <= 0:
        raise ValueError("Expected one comparison per new draft")
    return dict(
        gain_units=int(gain.sum()),
        raw_units=int(raw.sum()),
        denominator=N * denom,
        mean=float(gain.sum() / (N * denom)),
        mean_raw=float(raw.sum() / (N * denom)),
    )


def pair(a, b, denom):
    d = a - b
    return dict(
        drafts=N,
        better=int((d > 0).sum()),
        same=int((d == 0).sum()),
        worse=int((d < 0).sum()),
        difference=int(d.sum()),
        denominator=N * denom,
        mean=float(d.sum() / (N * denom)),
    )


def read(delta, names, decisions):
    indices = []
    for k in names:
        z = decisions[k]
        if len(z) != c.N or any(type(m) is not int or m < 0 or m >= K for m in z):
            raise ValueError("Illegal or missing decision")
        indices.append(z[:N])
    idx = np.asarray(indices, dtype=np.int64)
    select = delta[np.arange(N), idx]
    return idx, select.sum(axis=0), np.maximum(0, select).sum(axis=0)


def contrast(delta, names, original, alternatives, fixed):
    """Group seeds before comparing. Each contrast is real feedback minus the control."""
    index, raw, gain = read(delta, names, original)
    m = len(names)
    reassigned_pairs = [reassigned(delta, ix) for ix in index]
    perm_gain, perm_raw = np.sum(reassigned_pairs, axis=0)
    peers = {
        "mixture": dict(
            scores=summary(perm_raw, perm_gain, N * m),
            pair=pair(N * gain, perm_gain, N * m),
            raw_pair=pair(N * raw, perm_raw, N * m),
        )
    }
    for k, idx in fixed.items():
        z = delta[:, idx]
        peers[k] = dict(
            scores=summary(z, np.maximum(z, 0), 1),
            pair=pair(gain, m * np.maximum(z, 0), m),
            raw_pair=pair(raw, m * z, m),
            index=idx,
            changes=int((index != idx).sum()),
        )
    for k, decisions in alternatives.items():
        action, r, t = read(delta, names, decisions)
        peers[k] = dict(
            scores=summary(r, t, m),
            pair=pair(gain, t, m),
            raw_pair=pair(raw, r, m),
            changes=int((action != index).sum()),
        )
    return dict(policies=names, decisions=N * m, original=summary(raw, gain, m), controls=peers)


def compare(delta, first, interventions, train, results):
    if (
        delta.shape != (N, K)
        or set(interventions) != set(MODES)
        or np.argmax(np.bincount(first["ensemble"][:N], minlength=K)) != MODAL
        or train["action"] != int(np.argmax(train["gains"]))
        or len(train["gains"]) != K
    ):
        raise ValueError("Changed decision set or constant control")
    fixed = {"modal": MODAL, "training": train["action"]}
    table = {}
    for name, names in ARMS.items():
        item = contrast(delta, names, first, interventions, fixed)
        q = results["seeds" if name in grade.GROUPS else "methods"][name]
        if (
            q["attempts"] != item["decisions"]
            or q["gain"] != item["original"]["gain_units"]
            or q["raw"] != item["original"]["raw_units"]
        ):
            raise ValueError("The original scores must reproduce")
        table[name] = item
    return table
