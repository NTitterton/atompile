"""Use a GPT-OSS prompt state and estimated motions to rank the legal actions."""

from __future__ import annotations

import numpy as np

from atompile import resources

from . import fast_command
from .fast_picker import SEEDS, FastPicker

POLICIES = {
    "motion.sft": "7fb10c09e98a4e68d435abeb377057b67cd842093d7f7c7479f312241157e3bb",
    "motion.league": "a26ba020710ebd25a6a58a1c6bdfd4766b2ecad3178c17167a1447c92143925a",
    "motion.direct": "937c630d156ffb41626fe504af2c553ee103b49d4f914195af791ba723a2faa6",
}


def path(policy):
    if policy not in POLICIES:
        raise ValueError("Expected a trained motion and language player")
    return resources.GEAR_LOOKUP.with_name(
        f"turn-full-fast_gpt-{policy.removeprefix('motion.')}.safetensors"
    )


def load(policy, seed=None):
    """Return the three-policy mean or reproduce one seed through the same arithmetic."""
    source = path(policy)
    if seed is not None and (type(seed) is not int or seed not in SEEDS):
        raise ValueError("Choose a trained motion policy seed")
    grid = fast_command.grid()
    model = FastPicker.open(source, variant="fast_gpt", sha256=POLICIES[policy], estimates=grid)
    if seed is None:
        return model
    i = SEEDS.index(seed)
    # Preserve the seed axis expected by the portable decision rule.
    weights = {k: np.repeat(t[i : i + 1], len(SEEDS), axis=0) for k, t in model._weights.items()}
    return FastPicker("fast_gpt", weights, grid)
