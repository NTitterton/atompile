"""List the highest scoring rings of cuts, including both pairs across the seam.

The score of a drawing is an integer potential, with an undetermined additive
constant. Only differences in score have units of estimated launch gains.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass
from functools import cache
from itertools import product

from . import tooth_neighbors as prior

DIGITS = "0123"
TRIPLES = tuple(product(range(4), repeat=3))


def terms(rule):
    """Assign each main effect and its two outgoing pair terms to a triple."""
    if not isinstance(rule, prior.Prior) or rule.offsets not in ((), prior.LOCAL):
        raise ValueError("Use a single-site or nearest-two fit")
    w = rule.weights
    signs = prior.SIGNS
    parts = []
    for i in range(16):
        row = []
        for a, b, c in TRIPLES:
            x = signs[a]
            z = sum(w[3 * i + j] * x[j] for j in range(3))
            if rule.offsets:
                for q, y in enumerate((signs[b], signs[c])):
                    left = 48 + 9 * i + q * 144
                    z += sum(w[left + 3 * j + k] * x[j] * y[k] for j in range(3) for k in range(3))
            row.append(z)
        parts.append(tuple(row))
    return tuple(parts)


@dataclass(frozen=True)
class Ring:
    """Position-dependent energies for rings of 4 to 16 four-way sites."""

    parts: tuple[tuple[int, ...], ...]

    def __post_init__(self):
        if (
            type(self.parts) is not tuple
            or not 4 <= len(self.parts) <= 16
            or any(
                type(row) is not tuple or len(row) != 64 or any(type(x) is not int for x in row)
                for row in self.parts
            )
        ):
            raise ValueError("Need 64 integer scores per position")

    def score(self, word):
        """Evaluate a complete word including wraparound terms."""
        if type(word) is not str or len(word) != len(self.parts) or set(word) - set(DIGITS):
            raise ValueError("Expected one base-four cut per position")
        pad = word + word[:2]
        return sum(row[int(pad[i : i + 3], 4)] for i, row in enumerate(self.parts))

    def ranked(self):
        """Yield (score, word) in descending score then ascending word order.

        Keep the first two cuts for closing the ring. Once those and the final
        two cuts of a prefix are fixed, every continuation has the same effect
        on all prefixes of that length. Cache the best attainable continuation.
        The heap holds disjoint prefixes. Each key is the exact maximum score
        under that prefix. A tie between disjoint prefixes is lexicographic for
        all of their respective completions, including equal-score completions.
        """
        n = len(self.parts)

        @cache
        def finish(length, first, last):
            # last = 4*a+b. At the boundary score (a,b,x) and (b,x,y),
            # where first = 4*x+y. For length 2 no triple is counted yet.
            row = self.parts[length - 2]
            if length == n:
                return row[4 * last + first // 4] + self.parts[-1][16 * (last % 4) + first]
            return max(
                row[4 * last + k] + finish(length + 1, first, (4 * last + k) % 16) for k in range(4)
            )

        heap = []
        for first, (a, b) in enumerate(product(DIGITS, repeat=2)):
            heap.append((-finish(2, first, first), a + b, 0, first, first))
        heapq.heapify(heap)
        while heap:
            neg, word, spent, first, last = heapq.heappop(heap)
            length = len(word)
            if length == n:
                yield -neg, word
                continue
            row = self.parts[length - 2]
            for k, digit in enumerate(DIGITS):
                next_pair = (4 * last + k) % 16
                prefix = spent + row[4 * last + k]
                cap = prefix + finish(length + 1, first, next_pair)
                heapq.heappush(heap, (-cap, word + digit, prefix, first, next_pair))
