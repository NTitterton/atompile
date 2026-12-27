"""Check a user's repair record across Python versions without changing the study reader."""

from __future__ import annotations

from . import game, session


def _left(values):
    total = 0.0
    for value in values:
        total += value
    return total


def _compensated(values):
    """Recover the sum of four readings with Neumaier compensation."""
    total = error = 0.0
    for value in values:
        updated = total + value
        if abs(total) >= abs(value):
            error += (total - updated) + value
        else:
            error += (value - updated) + total
        total = updated
    return total + error


def _report(records, add):
    # Python's built-in sum changed in 3.12. Only these two fields depend on it.
    result = game.report(records)
    result["mean_credit"] = add(row["credit"] for row in records) / 4
    shaping = game.settings()["training"]["shaping"]
    result["training"] = result["grade"] + shaping * add(row["utility"] for row in records) / 4
    return result


def replay(data, info=None):
    """Require one exact summation rule throughout, including the optional refinement."""
    candidates = data["candidates"]
    if not 1 <= len(candidates) <= session.LIMIT + 1:
        raise ValueError("Wrong number of candidates")
    rows = list(candidates)
    if info is not None and info["refinement"] is not None:
        rows.append(info["refinement"])
    if not any(
        all(r["summary"] == _report(r["measurements"], add) for r in rows)
        for add in (_left, _compensated)
    ):
        raise ValueError("Changed measurement summary or mixed summation rules")
    # Work only on a fresh view. Replay the full protocol against the original measurements.
    local = [dict(r, summary=game.report(r["measurements"])) for r in candidates]
    history = session.Session.replay(dict(data, candidates=local))
    if info is None:
        return history

    from . import bench

    first = bench.brief(history.best[0], history.installation)
    if (
        info["protocol"] != game.PIN
        or info["selected"] != history.choice
        or info["summary"] != candidates[history.choice]["summary"]
        or any(info[k] != v for k, v in first.items())
    ):
        raise ValueError("Different retained machine")
    fine = info["refinement"]
    if fine is not None:

        def recheck(build, stress, mode):
            return game.check(build, stress, mode, fine["measurements"])

        if bench.check_winner(history, recheck) != dict(
            fine, summary=game.report(fine["measurements"])
        ):
            raise ValueError("Different fine runs")
    return history
