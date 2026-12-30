"""Verify the released Two Rims scalars in the original force-field order."""

from __future__ import annotations

import argparse

if __package__:
    from . import two_rims as run
else:
    import two_rims as run


def order(trials):
    # The canonical gzip payload sorts its keys. The pinned runner writes
    # the human-readable summary in the order used for collection.
    keys = run.t.score.FIELDS
    if set(keys) != set(trials):
        raise ValueError("Unexpected force models")
    return {key: trials[key] for key in keys}


def check(pin):
    inputs = run.prepare(pin)
    trials = order(run.m.reference.read(run.RAW))
    audit = run.read(run.AUDIT.parent, run.AUDIT.name)
    result = run.summary(pin, *inputs, trials, audit)
    run.m.save(run.RESULT, result, False)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--plan", required=True)
    check(cli.parse_args().plan)
