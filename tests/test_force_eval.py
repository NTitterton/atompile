import numpy as np
import pyarrow as pa
import pytest

from atompile import contact
from atompile import force_eval as evaluate


def specimen():
    geometry = dict(
        fragment="h15558-2-damped",
        center=[0, 1, 2],
        direction=[1, 0, 0],
        atom_numbers=[1, 6, 6],
        input_sha256="a" * 64,
    )
    samples = dict(
        input_sha256=geometry["input_sha256"],
        force_ev_a=[[[2.0, 0, 0], [-1.0, 0, 0], [-1.0, 0, 0]]] * 4,
        energy_ev=[[-2.0 * d / 1000 for d in evaluate.STEPS]] * 4,
        projected_ev_a=[[2.0] * len(evaluate.STEPS)] * 4,
        checks=dict(
            max_transform_energy_ev=0.0,
            max_transform_force_ev_a=0.0,
            max_net_force_ev_a=0.0,
            max_derivative_error_ev_a=0.0,
        ),
    )
    return geometry, samples


def test_force_predictions_sign_units_and_rejections():
    geom, samples = specimen()
    batch = pa.Table.from_pylist(evaluate.predictions(geom, samples), schema=evaluate.SCHEMA)
    assert batch.num_rows == 4
    row = batch.to_pylist()[0]
    assert row["relative_ev"][row["offsets_angstrom"].index(0.05)] == -0.1
    with pytest.raises(ValueError, match="geometry"):
        evaluate.predictions({**geom, "input_sha256": "b" * 64}, samples)
    with pytest.raises(ValueError, match="geometry"):
        evaluate.predictions({**geom, "direction": [-1, 0, 0]}, samples)
    samples["energy_ev"][0][evaluate.STEPS.index(2)] += 0.003
    with pytest.raises(ValueError, match="consistency"):
        evaluate.predictions(geom, samples)


def test_reference_scores_exclude_caps_and_retain_direction_ties():
    _, raw = specimen()
    frames, scans, ensemble = [], [], {}
    for key in sorted(k for k in contact.keyset() if "-2-" in k):
        geometry = dict(specimen()[0], fragment=key)
        ensemble[key] = evaluate.predictions(geometry, raw)
        # Error only on the third atom, an artificial boundary cap here.
        theta = [[2.0, 0, 0], [-1.0, 0, 0], [-25.0, 0, 0]]
        for method in contact.CORE:
            frames.append(
                dict(
                    **geometry,
                    method=method,
                    source_ids=[250, 310],
                    force_ev_a=theta,
                    projected_ev_a=2.0,
                )
            )
            for d in contact.OFFSETS:
                scans.append(
                    dict(
                        fragment=key,
                        method=method,
                        offset_angstrom=d / 1000,
                        relative_ev=-2 * d / 1000,
                        projected_ev_a=2.0,
                    )
                )
    report = evaluate.analyze(frames, scans, ensemble)
    net = report["shells"]["2"][evaluate.MODEL]
    assert net["native_force_ev_a"]["rmse"] == 0
    assert net["native_force_ev_a"]["direction_correct"] == 8
    assert net["displacement_energy_ev"] == dict(values=40, mae=0.0, rmse=0.0)
    assert net["projection_ev_a"]["values"] == 4
    assert net["displacement_force_ev_a"]["rmse"] == 0
    with pytest.raises(ValueError, match="Duplicate"):
        evaluate.analyze(frames + frames, scans, ensemble)
    r = np.array([[1.0, 0.0, 0.95], [0.0, 0.1, 0.0]])
    test = evaluate.sites(r, r)
    assert test["eligible"] == 1 and test["direction_correct"] == 2
    with pytest.raises(ValueError, match="Mismatched"):
        evaluate.errors(r[:1], r)
