"""Answer an AtomPile science exam using only the printed prompts and training counts.

Standard library only. Never open the answer key or access the source frames.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import re
from bisect import bisect
from fractions import Fraction
from pathlib import Path

# Elements always included in the generator's candidate pool, before removing the target.
COMMON = frozenset(["H", "B", "C", "N", "O", "F", "Si", "P", "S", "Cl", "Ge"])
METHODS = dict(
    species="menu precision",
    population="paired element votes",
    density="shorter printed distance",
    force="away from the nearest printed offset",
    shell="count radii",
    angle="angle from the first two vectors",
    energy="larger minimum printed separation",
    phonon="training majority",
)


def parts(text):
    body, options, end = text.rsplit("\n", 2)
    pairs = [item.split(" ", 1) for item in re.split(r"  (?=[A-F] )", options)]
    if (
        end != "Return one letter."
        or not 2 <= len(pairs) <= 6
        or any(len(p) != 2 or not p[1] for p in pairs)
    ):
        raise ValueError("Expected a science prompt and menu")
    letters, values = zip(*pairs, strict=True)
    if letters != tuple("ABCDEF"[: len(values)]) or len(set(values)) != len(values):
        raise ValueError("Unexpected menu order or duplicates")
    return body, letters, values


def centers(options):
    result = []
    for label in options:
        symbol, sep, _ = label.partition(" near ")
        if not sep or not symbol.isalpha():
            raise ValueError("No center element")
        result.append(symbol)
    return tuple(result)


def pairkey(elements):
    return " ".join(sorted(elements))


def xyz(line):
    vec = tuple(float(x) for x in line.split()[1:])
    if len(vec) != 3 or not all(map(math.isfinite, vec)):
        raise ValueError("Expected three visible offsets")
    return vec


def separation(lines):
    cart = [xyz(line) for line in lines.splitlines() if not line.startswith("Cell ")]
    if not 2 <= len(cart) <= 18:
        raise ValueError("Unexpected energy comparison size")
    return min(math.dist(x, y) for x, y in itertools.combinations(cart, 2))


def single(n, index):
    return [int(j == index) for j in range(n)]


def evidence(task, body, options, counts):
    """Return scores in menu order and an input-only grouping for diagnostics."""
    if task == "species":
        # Estimate P(correct | this element appears in the menu), with one success and one miss as prior.
        def precision(symbol):
            return Fraction(
                counts["correct"].get(symbol, 0) + 1, counts["offered"].get(symbol, 0) + 2
            )

        return [precision(s) for s in options], "common_menu" if set(
            options
        ) <= COMMON else "other_menu"
    if task == "population":
        a, b = centers(options)
        votes = counts["comparisons"].get(pairkey((a, b)), {})
        return [
            votes.get(a, 0),
            votes.get(b, 0),
        ], "same_element" if a == b else "different_elements"
    if task == "density":
        pairs = []
        scores = []
        for text in options:
            atoms, dist = text.split(" at ")
            pairs.append(pairkey(atoms.split("–")))
            scores.append(-float(dist.removesuffix(" Å")))
        return scores, "same_pair" if pairs[0] == pairs[1] else "different_pairs"
    if task == "energy":
        _, both = body.split("\nA\n")
        a, b = both.split("\nB\n")
        # No periodic images or element-dependent cutoffs. This is only a distance heuristic.
        return [separation(a), separation(b)], "cell" if a.startswith("Cell ") else "no_cell"
    if task == "phonon":
        return [counts["phonon"].get(opt, 0) for opt in options], "all"
    if task not in {"angle", "force", "shell"}:
        raise ValueError("Unknown science task")
    first, header, *lines = body.splitlines()
    if not header.startswith("Nearest offsets in Å") or not 2 <= len(lines) <= 8:
        raise ValueError("Missing visible neighbors")
    vectors = [xyz(line) for line in lines]
    if task == "force":
        # Keep the listed order in case two distances round to a tie.
        x, y, z = vectors[0]
        if tuple(options) != ("+x", "-x", "+y", "-y", "+z", "-z"):
            raise ValueError("Unsupported force menu")
        return [-x, x, -y, y, -z, z], "all"
    if task == "shell":
        threshold = float(first.split(" within ")[1].split(" Å")[0])
        count = sum(math.hypot(*v) < threshold for v in vectors)
        if tuple(options) != ("0", "1", "2", "3", "4", "5 or more"):
            raise ValueError("Unsupported neighbor menu")
        return single(len(options), min(5, count)), "all"
    u, v = vectors[:2]
    c = math.fsum(x * y for x, y in zip(u, v, strict=True)) / (math.hypot(*u) * math.hypot(*v))
    angle = math.degrees(math.acos(min(1, max(-1, c))))
    if tuple(options) != ("<75°", "75–100°", "100–115°", "115–140°", "140–165°", ">165°"):
        raise ValueError("Unsupported angle menu")
    return single(len(options), bisect([75, 100, 115, 140, 165], angle)), "all"


def choose(question, counts):
    """Take only the public fields of a science exam row. The first tied option wins."""
    if (
        set(question) != {"id", "section", "task", "prompt", "choices"}
        or question["section"] != "science"
    ):
        raise ValueError("Need public science questions only")
    (msg,) = question["prompt"]
    text = msg["content"]
    body, letters, options = parts(text)
    if (
        msg != {"role": "user", "content": text}
        or hashlib.sha256(text.encode("utf8")).hexdigest() != question["id"]
        or letters != tuple(question["choices"])
    ):
        raise ValueError("Invalid test prompt")
    scores, category = evidence(question["task"], body, options, counts)
    if len(scores) != len(options) or not all(map(math.isfinite, scores)):
        raise ValueError("Bad menu scores")
    top = max(scores)
    return tuple(k for k, v in zip(letters, scores, strict=True) if v == top), category


def answer(prompts, counts):
    done = set()
    for line in prompts:
        q = json.loads(line)
        tied, _ = choose(q, counts)
        if q["id"] in done:
            raise ValueError("Duplicate question")
        done.add(q["id"])
        yield {"id": q["id"], "answer": tied[0]}
    if not done:
        raise ValueError("Empty exam")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("prompts", type=Path)
    p.add_argument("responses", type=Path)
    p.add_argument("--counts", type=Path, default=Path("reports/science-priors.json"))
    args = p.parse_args()
    with args.prompts.open(encoding="utf8") as f:
        result = list(answer(f, json.loads(args.counts.read_bytes())["counts"]))
    with args.responses.open("x", encoding="utf8") as f:
        for row in result:
            print(json.dumps(row), file=f)
