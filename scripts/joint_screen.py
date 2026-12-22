"""Check the frozen motion estimates at every proposed mounting, including rejects.

The grid summary needs no measured launch. The second pass uses all distinct
proposals on the reserved installations, without favoring a trained selector.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import joint_forecast as forecast
import joint_launch as lab
import joint_records as rec
import numpy as np

from atompile.fetch import digest
from nanollm.gears import joint
from nanollm.gears import joint_motion as jm
from nanollm.gears import joint_trials as trial

GRID = Path("reports/joint-screen.json")
AUDIT = Path("reports/joint-screen-test.json")


def fraction(x):
    return round(float(np.asarray(x, dtype=np.float64).mean()), 10)


def grades(ok, value):
    if ok.shape != value.shape or ok.dtype != np.bool_ or (value[~ok] != 0).any():
        raise ValueError("Uncredited passes and failed motions are distinct")
    trial.utility(value)


def overview(ok, value, moves):
    """Count opportunities within one menu without adding the intact choice twice."""
    grades(ok, value)
    if (
        ok.ndim != 4
        or moves.shape != ok.shape[:2]
        or moves.dtype.kind not in "iu"
        or ((moves < 0) | (moves >= ok.shape[2])).any()
    ):
        raise ValueError("Expected a single legal proposal per program")
    wins = ok.all(-1)
    i, j = np.indices(moves.shape)
    proposed = ok[i, j, moves]
    estimates = value[i, j, moves]
    complete = proposed.all(-1)
    if np.any(complete & ~wins.any(-1)):
        raise ValueError("Predicted pass outside grid")
    return dict(
        rows=len(ok),
        options=wins.size,
        all_pass=int(wins.sum()),
        by_condition=ok.sum(axis=(0, 1, 2)).tolist(),
        any_in_grid=int(wins.any(axis=(1, 2)).sum()),
        any_proposed=int(complete.any(axis=1).sum()),
        all_pass_proposed=int(complete.sum()),
        no_predicted_pass_among_proposals=int((~proposed.any(axis=(1, 2))).sum()),
        all_failed_estimates=int((~ok.any(axis=(1, 2, 3))).sum()),
        score_best_estimate=fraction(trial.utility(value).max(axis=(1, 2))),
        score_best_proposal=fraction(trial.utility(estimates).max(axis=1)),
    )


def groups():
    return {"intact": (0,), **joint.LIBRARIES, "all": tuple(range(joint.N))}


def predictions(bank, records, book):
    items = [jm.coordinate_inputs.parse(r["prompt"]) for r in records]
    moves = np.array([[jm.ta.CODES.index(code) for code in row["codes"]] for row in book])
    estimations = [bank.modified(m).predict(items) for m in range(joint.N)]
    ok, value = (np.stack(values, axis=1) for values in zip(*estimations, strict=True))
    i, j = np.indices(moves.shape)
    if not np.array_equal(bank.lookup(items, moves)[..., -1] * ok[i, j, moves], value[i, j, moves]):
        raise ValueError("Wrong mounting address")
    return ok, value, moves


def grid():
    bank = forecast.check_receipt(jm.TABLE, forecast.FORECAST)
    records, book = forecast.read(forecast.MOUNTS, forecast.FORECAST)
    ok, value, moves = predictions(bank, records, book)
    study = joint.settings()
    arms = groups()
    data = {}
    for split in ("train", "validation", "test"):
        idx = trial.indices(records, split, study)
        rows = ok[idx], value[idx], moves[idx]
        data[split] = {
            name: overview(*(v[:, list(ids)] for v in rows)) for name, ids in arms.items()
        }
        data[split]["programs"] = [overview(*(v[:, [m]] for v in rows)) for m in range(joint.N)]
    report = dict(
        mounts=digest(forecast.MOUNTS),
        forecasts=digest(forecast.FORECAST),
        protocol=joint.PIN,
        conditions=list(jm.ta.CASES),
        panels=data,
    )
    i, j = np.indices(moves.shape)
    return report, (ok[i, j, moves], value[i, j, moves])


def counts(predicted, observed):
    a, b = predicted, observed
    if a.shape != b.shape or a.dtype != np.bool_ or b.dtype != np.bool_:
        raise ValueError("Expected aligned pass flags")
    return dict(
        n=a.size,
        both=int((a & b).sum()),
        predicted_only=int((a & ~b).sum()),
        observed_only=int((~a & b).sum()),
        neither=int((~a & ~b).sum()),
    )


def contrast(predicted, observed):
    a, x = predicted
    b, y = observed
    grades(a, x)
    grades(b, y)
    if a.ndim != 3 or a.shape != b.shape:
        raise ValueError("Expected prompt, edit and stress dimensions")
    common = a & b
    good_a = a.all(-1)
    good_b = b.all(-1)

    def losses(u, v):
        return dict(
            predicted=fraction(u),
            observed=fraction(v),
            error=fraction(np.abs(u - v)),
            bias=fraction(u - v),
        )

    return dict(
        launches=counts(a, b),
        by_condition={name: counts(a[..., i], b[..., i]) for i, name in enumerate(jm.ta.CASES)},
        assemblies=counts(good_a, good_b),
        availability=counts(good_a.any(1), good_b.any(1)),
        correctly_identified=int((good_a & good_b).any(axis=1).sum()),
        score=losses(trial.utility(x), trial.utility(y)),
        credit=losses(x, y),
        common_delivery=losses(x[common], y[common]) if common.any() else None,
    )


def validate(predicted):
    panel, results = lab.read("test")
    ordered = [
        [results[i, m, c]["results"][key] for key in jm.ta.CASES]
        for i in panel.indices
        for m, c in enumerate(panel.proposals[i]["codes"])
    ]
    shape = (len(panel.indices), joint.N, 4)
    actual = tuple(
        np.array([[item[k] for item in row] for row in ordered], dtype=kind).reshape(shape)
        for k, kind in (("admissible", bool), ("credit", float))
    )

    def compare(ids):
        return contrast(
            [v[panel.indices][:, list(ids)] for v in predicted], [v[:, list(ids)] for v in actual]
        )

    return dict(
        grid=digest(GRID),
        test=digest(lab.report("test")),
        menus={k: compare(ids) for k, ids in groups().items()},
        programs=[compare((m,)) for m in range(joint.N)],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--test", action="store_true", help="Open measured results only after the design test"
    )
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    summary, picks = grid()
    rec.ensure(GRID, summary, not args.test and not args.verify)
    print(GRID, digest(GRID))
    if args.test:
        rec.ensure(AUDIT, validate(picks), not args.verify)
        print(AUDIT, digest(AUDIT))
