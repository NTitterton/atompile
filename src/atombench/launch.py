"""Recreate the one-shot launch test with the Python standard library."""

from __future__ import annotations

import gzip
import re

from atompile.practice import parse

from . import files, transfer

NAME = "launch"
ANSWERS = transfer.ANSWERS
N = 128
WIDTH = 48
STARTS = 128
PACKET = "9e971311db6f73af353668d46aad9e20264c197402efef89528109020ca292f9"
PLAN = "1431bf8f44e3cd6158a7782db53b1a26d694f75f56ef6172764fc9d7adce1421"
CONDITIONS = tuple(
    f"{drive} {state} {sign}"
    for drive in ("speed", "torque")
    for state in ("moving", "rest")
    for sign in ("+", "-")
)
TYPES = tuple(sum(1 << i for i in range(k, STARTS, len(CONDITIONS))) for k in range(8))


def edits(word):
    if type(word) is not str or not re.fullmatch("[0123]{16}", word):
        raise ValueError("Expected sixteen cut digits")
    return [word[:i] + d + word[i + 1 :] for i, a in enumerate(word) for d in "0123" if a != d]


def _mask(word, record):
    if not isinstance(record, list) or len(record) != 2 or record[0] != word:
        raise ValueError("Pairing mismatch or action order changed")
    response = record[1]
    if (
        not isinstance(response, list)
        or len(response) != 3
        or any(
            type(x) is not str or not re.fullmatch(f"[0-9a-f]{{{k}}}", x)
            for x, k in zip(response, (32, 32, 64), strict=True)
        )
    ):
        raise ValueError("Malformed launch outcome")
    hits, reserve = (int(x, 16) for x in response[:2])
    if reserve & ~hits:
        raise ValueError("Safety margin on a failed start")
    return hits, reserve


def _blocks(data, report, start, per_block):
    if files.digest(data) != report["archive"]:
        raise ValueError("Unexpected simulation archive")
    body = gzip.decompress(data)
    if files.digest(body) != report["payload"]:
        raise ValueError("Unexpected simulation archive")
    groups = parse(body)
    if len(groups) != start + 18 or any(len(g) != per_block for g in groups[start:]):
        raise ValueError("Unexpected simulation count")
    # Never include the 16 repeated drawings, even in a denominator.
    return [r for batch in groups[start : start + 16] for r in batch]


def instruction(word, mask, *, training=False):
    if type(mask) is not int or not 0 <= mask < (1 << STARTS):
        raise ValueError("Expected exactly one binary decision per start")
    readings = [
        f"{i} {name}: " + "".join(str((mask >> (i + 8 * j)) & 1) for j in range(16))
        for i, name in enumerate(CONDITIONS)
    ]
    option = (
        "Increase total passes. A tester challenges one condition. Score a replacement digit at each tooth and a condition at T."
        if training
        else "Pick one edit to maximize total passes. Number the 48 edits from 0, in order by tooth and then by new digit (0 to 3), skipping the current digit. "
        'Reply once with a JSON object containing "move", an integer from 0 to 47.'
    )
    return "\n".join(
        [
            "Repair one H16 follower tooth driven by S8. Brake 925 pN nm. Keep the change only for more passing starts.",
            "Equal mass omitted rows: 0 lower+, 1 lower-, 2 upper+, 3 upper-.",
            "Current cuts by tooth 0 to 15: " + " ".join(word),
            "Starts by condition and opening 0 to 15 (1 passes, 0 fails):",
            *readings,
            option,
        ]
    )


def inventory(plan, report, raw):
    """Recover the inputs without accessing any measurements of proposed moves."""
    words = plan["test"]
    if (
        len(words) != N
        or len(set(words)) != N
        or set(words).intersection(plan["train"] + plan["example"])
    ):
        raise ValueError("Unexpected new drawing identities")
    rows = _blocks(raw, report, 64, 8)
    starts = []
    for i, (word, row) in enumerate(zip(words, rows, strict=True)):
        edits(word)
        mask, _ = _mask(word, row)
        starts.append((f"launch.{i:03d}", word, mask))
    original = [instruction(w, m, training=True) for _, w, m in starts]
    if files.digest(files.encode(original)) != report["prompts"]["test"]:
        raise ValueError("Original launch observations differ")
    return starts


def prepare(starts):
    return [{"id": k, "prompt": instruction(w, m)} for k, w, m in starts]


def normalize(response, q):
    return transfer.normalize(response, q, WIDTH)


def measurements(starts, report, raw):
    rows = _blocks(raw, report, 0, WIDTH * 8)
    if len(starts) != N:
        raise ValueError("Expected all 128 unfamiliar starts")
    return [
        [_mask(v, rows[i * WIDTH + j]) for j, v in enumerate(edits(word))]
        for i, (_, word, _) in enumerate(starts)
    ]


def breakdown(before, after):
    if any(type(v) is not int or not 0 <= v < (1 << STARTS) for v in (before, after)):
        raise ValueError("Illegal opening mask")
    raw = after.bit_count() - before.bit_count()
    return dict(
        initial=before.bit_count(),
        proposal=after.bit_count(),
        change=raw,
        gain=max(0, raw),
        added=(after & ~before).bit_count(),
        lost=(before & ~after).bit_count(),
        by_type=[(after & t).bit_count() - (before & t).bit_count() for t in TYPES],
    )


def best(before, row):
    """Hindsight control. Break ties as in the original evaluator."""

    def criterion(i):
        after, reserve = row[i]
        delta = breakdown(before, after)
        return delta["change"], min(delta["by_type"]), reserve.bit_count(), -i

    return max(range(WIDTH), key=criterion)


def evaluate(starts, matrix, moves):
    if not starts or len(matrix) != len(starts) or len(moves) != len(starts):
        raise ValueError("Need one decision per drawing")
    chosen = []
    positive_optima = solved = possible = improvable = initial = 0
    for (_, _, before), options, action in zip(starts, matrix, moves, strict=True):
        if (
            len(options) != WIDTH
            or action is not None
            and (type(action) is not int or not 0 <= action < WIDTH)
        ):
            raise ValueError("One legal tooth change or a missing choice")
        initial += before.bit_count()
        potential = max(0, max(x.bit_count() for x, _ in options) - before.bit_count())
        improvable += potential > 0
        possible += potential
        if action is None:
            # Count the draft in the denominator, with no credit and no proposed change.
            solved += before.bit_count() == STARTS
            continue
        d = breakdown(before, options[action][0])
        chosen.append(d)
        positive_optima += d["gain"] == potential > 0
        solved += d["initial"] + d["gain"] == STARTS
    n = len(starts)
    keep = [e for e in chosen if e["gain"]]
    gain = sum(e["gain"] for e in keep)
    raw = sum(e["change"] for e in chosen)
    return dict(
        requests=n,
        valid=len(chosen),
        attempts=n,
        initial=initial,
        improvable=improvable,
        possible=possible,
        gain=gain,
        mean=gain / n,
        raw=raw,
        mean_raw=raw / n,
        better=len(keep),
        same=sum(e["change"] == 0 for e in chosen),
        worse=sum(e["change"] < 0 for e in chosen),
        fraction_of_available=gain / possible if possible else None,
        best_positive=positive_optima,
        accepted_losses=sum(e["lost"] for e in keep),
        accepted_new=sum(e["added"] for e in keep),
        accepted_losses_present=sum(e["lost"] > 0 for e in keep),
        accepted_by_type=[sum(e["by_type"][k] for e in keep) for k in range(8)],
        solved=solved,
    )
