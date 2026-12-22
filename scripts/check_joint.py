"""Recover launch records from Parquet and check every program, reward and decision."""

from __future__ import annotations

import argparse
from pathlib import Path

import check_edited_fields as fields
import joint_fit as fit
import joint_launch as lab
import joint_package as pkg
import joint_records as rec
import joint_results as results
import numpy as np
import pyarrow as pa

from atompile.fetch import digest
from atompile.integrity import verify
from atompile.snapshot import Snapshot
from nanollm.gears import joint
from nanollm.gears import joint_archive as arc
from nanollm.gears import joint_game as board
from nanollm.gears import joint_trials as trial
from nanollm.gears.tournament import fingerprint

OUT = Path("reports/joint-dataset-audit.json")


def load(db, table, split):
    return pa.Table.from_batches(list(db.batches(table, split, batch_size=8192)))


def comparisons(root, db, panel, rows, features, sha):
    split = panel.stage
    expected = arc.game(panel, rows, features)
    game = board.Game.open(root, sha256=sha, split=split)
    if (
        not expected.requests.table().equals(game.requests.table())
        or not game.table().equals(expected.table())
        or not pkg.installations(panel).equals(load(db, "installations", split))
    ):
        raise ValueError("Wrong prompt, observation, return or hidden error")
    for menu, programs in joint.LIBRARIES.items():
        pay = game.matrices(menu)
        if not np.array_equal(pay.min(-1), trial.utility(game.credit[:, programs])):
            raise ValueError("Game and pure decision score disagree")
    if split != "test":
        return 0
    scores = rec.load(results.RESULT)["test"]["entries"]
    if not pkg.policies(panel, rows).equals(load(db, "choices", split)):
        raise ValueError("Different assembly policies")
    proof = rec.load(lab.FIT)
    fixed = rec.load(lab.LOCK)["rows"]
    count = 0
    for menu in joint.LIBRARIES:
        model = fit.load_model(menu, proof)
        actions = fit.choices(game.requests.inputs, model, proof["models"][menu]["fixed"])
        for role, v in actions.items():
            if v.tolist() != [r[menu][role] for r in fixed]:
                raise ValueError("Different locked program numbers")
            score = game.score(v, menu)
            ref = scores[f"{menu}.{role}"]
            for k, value in score.items():
                if type(value) is float:
                    if results.rounded(value) != ref["means"][k]:
                        raise ValueError("Different utility")
                elif value != ref[k]:
                    raise ValueError("Different score count")
            count += len(game)
    return count


def audit(root, sha):
    verified = verify(root, sha256=sha)
    db = Snapshot(root, sha256=sha)
    for k, src in pkg.FILES.items():
        if digest(root / "provenance" / k) != digest(src):
            raise ValueError(f"Different {k}")
    layout = root / "provenance/layout.json"
    rec.ensure(layout, pkg.descriptions())
    drawings = fields.drawings(db)
    data = fit.Designs.read()
    stages = {}
    decisions = 0
    for split in trial.STAGES:
        panel = lab.Panel.plan(split)
        raw = load(db, "launches", split)
        rows = arc.restore(panel, raw)
        proof = rec.load(lab.report(split))
        signature = fingerprint(list(rows.values()))
        if (
            signature != proof["readings"]
            or any(panel.source[k] != proof[k] for k in panel.source)
            or len(raw) != proof["launches"]
            or int(sum(raw["steps"].to_pylist())) != proof["steps"]
        ):
            raise ValueError("Could not recover the exact measured launch records")
        seen = set()
        for row in raw.to_pylist():
            m = row["program"]
            if row["status"] == "unseated" or m in seen:
                continue
            x, y = arc.pose(drawings, row)
            mesh = trial.geometry(m)
            pose = mesh.poses(
                0.0,
                row["clock"] + row["initial_phase_teeth"],
                row["span_angstrom"],
                row["axial_angstrom"],
            )
            a, b = mesh.place(pose)
            for part, original in ((x, a), (y, b)):
                if not np.array_equal(part.numbers, original.numbers) or not np.allclose(
                    part.xyz, original.xyz, atol=1e-10, rtol=0.0
                ):
                    raise ValueError("Reconstructed pose changed")
            seen.add(m)
        if split in board.SPLITS:
            decisions += comparisons(root, db, panel, rows, data.features, sha)
        stages[split] = dict(
            launches=len(raw),
            seated_programs=sorted(seen),
            readings=signature,
            requests=len(panel.indices),
            steps=proof["steps"],
        )
        print(split, len(raw), signature, flush=True)
    if decisions != 112 * 16:
        raise ValueError("Missing locked decisions")
    return dict(
        **verified,
        stages=stages,
        decisions=decisions,
        script=digest(Path(__file__)),
        layout=digest(layout),
        counts=db.counts,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--sha256", required=True)
    p.add_argument("--out", type=Path, default=OUT)
    a = p.parse_args()
    book = audit(a.root, a.sha256)
    rec.ensure(a.out, book, True)
    print(book["decisions"], digest(a.out))
