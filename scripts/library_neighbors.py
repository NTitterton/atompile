"""Train an eight-neighbor control and compare with the selected whole-program policy."""

import argparse
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from nanollm.library import analysis, arena, physical
from nanollm.library.neighbors import Nearest
from nanollm.synthesis import teachers


def evaluate(root, sha, config):
    training = arena.Arena.open(root, "train", sha=sha)
    control = Nearest(training, config)
    library = physical.read(physical.PLAN)
    prior = physical.read(physical.PREVIOUS)
    requests = physical.operating_tests(library, prior)
    # Compute all control actions from the requested windows before consulting test outcomes.
    test_inputs, path = arena.game_files(root, "test", sha)
    rows = pq.read_table(test_inputs[0]).to_pylist()
    obs = [arena.Observation.read(row) for row in rows]
    if [physical.fingerprint(r.record()) for r in requests] != [o.request_id for o in obs]:
        raise ValueError("Different operating windows")
    predictions = [control(o) for o in obs]
    test = arena.Arena.open(root, "test", sha=sha)
    chosen = {}
    for row in pq.read_table(path[0]).to_pylist():
        if "recommended" in row["chosen_by"]:
            key = row["request_id"]
            if key in chosen or not row["in_library"]:
                raise ValueError("Wrong policy panel")
            chosen[key] = row["candidate"]
    if len(chosen) != len(obs) or tuple(obs) != test.observations:
        raise ValueError("Missing model predictions")
    games = [test.step(o, chosen[o.request_id], j) for o, j in zip(obs, predictions, strict=True)]
    results = {}
    for key, allowed in (
        ("familiar", prior["training_pairs"]),
        ("reversed", prior["transfer_pairs"]),
    ):
        ids = [i for i, r in enumerate(requests) if r.window.pair in allowed]
        measures = np.array([games[i].utility for i in ids])
        y, x = measures.T
        samples = analysis.samples(library, [requests[i] for i in ids])
        results[key] = dict(
            requests=len(ids),
            recommended=float(y.mean()),
            neighbors=float(x.mean()),
            mean_payoff=float(np.mean([games[i].reward[0] for i in ids])),
            same_program=sum(games[i].moves[0] == games[i].moves[1] for i in ids),
            paired=analysis.contrast(y, x, samples, library["bootstrap"]["interval"]),
        )
    return dict(
        version=config["version"],
        settings=config,
        sha256=sha,
        results=results,
        decisions=[
            dict(
                request_id=r.request_id,
                model=g.moves[0],
                neighbors=g.moves[1],
                model_utility=g.utility[0],
                neighbors_utility=g.utility[1],
            )
            for r, g in zip(obs, games, strict=True)
        ],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, nargs="?", default=Path("artifacts/atompile/library"))
    p.add_argument("--sha256")
    p.add_argument("--report", type=Path, default=Path("reports/library-neighbors.json"))
    args = p.parse_args()
    config = physical.read(Path("configs/library-neighbors.json"))
    sha = args.sha256 or arena.sha256(args.root / "manifest.json")
    result = evaluate(args.root, sha, config)
    teachers.persist(args.report, result)
    print(result["results"])
