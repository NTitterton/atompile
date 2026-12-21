"""Audit policy predictions, paired composition intervals and exact contact moves."""

from __future__ import annotations

import json

import numpy as np

from atompile import contact, curriculum, direction, force_eval, steps
from atompile.fetch import digest
from nanollm import local_axes as axes

from . import metrics


def choices(file, answer, examples):
    if digest(file) != answer["predictions"]:
        raise ValueError("Modified policy responses")
    rows = contact.load(file)
    indices = []
    for row, ex in zip(rows, examples, strict=True):
        p = np.asarray(row["probability"])
        if (
            row["id"] != ex.id
            or p.shape != (6,)
            or not np.all(p >= 0)
            or not abs(p.sum() - 1) <= 1e-6
            or not 0 <= row["legal_mass"] <= 1 + 1e-8
            or axes.ACTIONS[int(p.argmax())] != row["choice"]
        ):
            raise ValueError("Prediction is invalid or attached to the wrong frame")
        indices.append(axes.ACTIONS.index(row["choice"]))
    idx = np.asarray(indices)
    summary = metrics.outcomes(metrics.Score(examples).values, idx)
    for key, v in summary.items():
        saved = answer["summary"][key]
        if saved != v and (type(v) is not float or not np.isclose(saved, v, atol=1e-9, rtol=0)):
            raise ValueError("Different measured policy score")
    return idx


def controls(train, examples, radial):
    return dict(
        away=np.ones(len(examples), dtype=int),
        training_mode=np.full(
            len(examples), np.bincount(metrics.Score(train).values.argmax(1), minlength=6).argmax()
        ),
        radial=radial.choose([ex.prompt for ex in examples]),
    )


def panels(rows, choices, include_subsets=True):
    data = metrics.Score(rows).values
    ch = np.array([json.loads(e.details).get("element") in ("C", "H") for e in rows])
    masks = {"all": np.ones(len(rows), dtype=bool)}
    if include_subsets:
        masks.update(hydrogen_carbon=ch, other=~ch)
    result = {}
    for group, mask in masks.items():
        if not np.any(mask):
            continue
        table = {k: metrics.outcomes(data[mask], idx[mask]) for k, idx in choices.items()}
        table["ideal"] = metrics.outcomes(data[mask], data[mask].argmax(1))
        result[group] = table
    return result


def paired(local, lab, moves, selection, cfg):
    if any(
        json.loads(a.details)["cartesian_id"] != b.id or a.group != b.group
        for a, b in zip(local, lab, strict=True)
    ):
        raise ValueError("Incomparable questions")
    vectors = {}
    for key, domain in (("local", local), ("cartesian", lab)):
        u = metrics.Score(domain).values
        for name, index in moves[key].items():
            vectors[f"{key}_{name}"] = u[np.arange(len(domain)), index]
    selected = "local_" + selection
    pairs = [
        (selected, "cartesian_placement"),
        (selected, "local_placement"),
        (selected, "local_away"),
        (selected, "local_radial"),
        ("local_self_play", "local_supervised"),
        ("local_placement", "cartesian_placement"),
    ]
    diffs = {f"{a}_minus_{b}": vectors[a] - vectors[b] for a, b in pairs}
    return metrics.intervals([e.group for e in local], diffs, cfg)


def energy_result(changes):
    return dict(
        trials=len(changes),
        lower=int((changes < 0).sum()),
        mean_mev=float(1000 * changes.mean()),
        median_mev=float(1000 * np.median(changes)),
        worst_mev=float(1000 * changes.max()),
    )


def driver(rows, frame, picks, samples, gradients):
    """Tie the reported decision to the exact atom, geometry and action vector."""
    records = {}
    for r in samples:
        if r["frame"] == frame:
            k = (r["fragment"], r["center"], r["step_angstrom"], r["answer"])
            if k in records:
                raise ValueError("Duplicate energy measurement")
            records[k] = r
    indices = np.arange(len(rows))
    results = {}
    for step in axes.STEPS:
        energy, basis = [], []
        for ex in rows:
            block = [records[ex.source, ex.source_rows[0], step, a] for a in axes.ACTIONS]
            moved = np.array([b["direction"] for b in block])
            expected = axes.SIGNED
            if frame == "local":
                expected = expected @ np.asarray(json.loads(ex.details)["local_to_file"])
            if {r["input_sha256"] for r in block} != {ex.object} or not np.allclose(
                moved, expected, rtol=0, atol=1e-10
            ):
                raise ValueError("Energy step does not match the model action")
            energy.append([r["change_ev"] for r in block])
            basis.append(moved)
        energy = np.asarray(energy)
        directions = np.asarray(basis)
        controls = {}
        for name, values in gradients.items():
            vector = np.asarray([values[e.source][e.source_rows[0]] for e in rows])
            controls[name] = np.einsum("ijk,ik->ij", directions, vector).argmax(1)
        labels = {**picks, **controls, "best_energy": energy.argmin(1)}
        summary = {k: energy_result(energy[indices, j]) for k, j in labels.items()}
        summary["stay"] = energy_result(np.zeros(len(rows)))
        summary["uniform_exact"] = dict(
            expected_lower=float((energy < 0).mean(axis=1).sum()),
            mean_mev=float(energy.mean() * 1000),
        )
        key = str(step)
        results[key] = dict(
            aggregate=summary,
            fragments={
                fragment: {
                    name: energy_result(
                        energy[indices, codes][[e.source == fragment for e in rows]]
                    )
                    for name, codes in labels.items()
                }
                for fragment in sorted({e.source for e in rows})
            },
        )
    return results


def energy_inputs(root, steps_dir):
    index = contact.load(root / "inputs/index.json")
    names = sorted(k for k in contact.keyset() if "-2-" in k)
    atoms = {
        method: {key: contact.read_one(root, index, key, method)[0] for key in names}
        for method in ("xtb", "airebo", contact.PBE)
    }
    steps.check_questions(steps_dir, list(atoms[contact.PBE].values()))
    sample, checks = steps.run(atoms["xtb"], steps_dir)
    g = {
        m: {k: np.asarray(v["force_ev_a"]) for k, v in cases.items()} for m, cases in atoms.items()
    }
    model = contact.load(root / "aimnet.json")
    g["aimnet2"] = {}
    for key in names:
        pred = force_eval.predictions(atoms[contact.PBE][key], model["fragments"][key])
        g["aimnet2"][key] = np.mean([v["force_ev_a"] for v in pred], axis=0)
    return sample, checks, g


def evaluate(args):
    info = direction.check(args.questions, test=not args.validation)
    train, valid = [
        list(curriculum.examples([direction.tab(args.questions, "local", role)]))
        for role in ("train", "validation")
    ]
    radial = metrics.Radial.fit(train)
    report = dict(
        version="local-force-v1",
        settings=info["settings"],
        development=digest(args.questions / "fit.json"),
        validation_controls=panels(valid, controls(train, valid, radial)),
    )
    samples, checks, fields = energy_inputs(args.electrons, args.diagnostic)
    report["diagnostic"] = checks
    if args.validation:
        return report
    folder = args.study / "test"
    test = contact.load(folder / "result.json")
    selection = contact.load(args.study / "locked.json")
    if (
        test["selection"] != selection
        or test["test"] != digest(args.questions / "test.json")
        or set(test["results"]) != {"local", "cartesian", "contacts_local", "contacts_file"}
    ):
        raise ValueError("Unverified test report")
    cases, picks = {}, {}
    for frame, preds in test["results"].items():
        native = frame.startswith("contacts_")
        path = (
            args.diagnostic / (frame + ".parquet")
            if native
            else direction.tab(args.questions, frame, "test")
        )
        if test["inputs"][frame][0]["recipe"]["input_sha256"] != digest(path):
            raise ValueError("Changed examples")
        rows = cases[frame] = list(curriculum.examples([path]))
        picks[frame] = {
            k: choices(folder / frame / (k + ".json"), v, rows) for k, v in preds.items()
        }
        if frame.endswith("local"):
            picks[frame].update(controls(train, rows, radial))
    report.update(
        test=test["test"],
        selection=selection,
        scores={
            name: panels(rows, picks[name], include_subsets=name == "local")
            for name, rows in cases.items()
        },
        paired_alignment=paired(
            cases["local"],
            cases["cartesian"],
            picks,
            selection["recommended"],
            info["settings"]["bootstrap"],
        ),
        energy={
            k: driver(cases["contacts_" + k], k, picks["contacts_" + k], samples, fields)
            for k in ("local", "file")
        },
        policy_results=digest(folder / "result.json"),
    )
    return report
