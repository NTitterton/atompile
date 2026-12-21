import json
from dataclasses import replace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from atompile import bench, evidence, population, records, tasks


def sample():
    return dict(
        source="crystal",
        object="ice.parquet",
        source_row=10,
        n_atoms=4,
        atomic_numbers=[1, 6, 7, 8],
        positions_angstrom=[[0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 1, 0]],
        pbc=[True, True, False],
        cell_angstrom=[[4, 0, 0], [0, 4, 0], [0, 0, 8]],
        configuration="a/unperturbed",
        series="a",
        method="PBE",
        formula="CHNO",
        forces_ev_a=[[0.0, 0.0, 0.25]] * 4,
        energy_ev=-6.0,
        charges_e=[0.125, 0.25, -0.125, -0.25],
    )


def generate(row, task):
    rng = np.random.default_rng(111)
    for _ in range(400):
        ex = tasks.site_prompt(row, rng, task)
        if ex and json.loads(ex.details)["center"] == 0:
            return ex
    raise RuntimeError("No example")


@pytest.mark.parametrize("task", ["force", "shell", "angle", "species"])
def test_site_evidence_replays_order_and_geometry(task):
    row = sample()
    ex = generate(row, task)
    assert evidence.reproduce(ex, [row], None) < 2e-6
    info = json.loads(ex.details)
    packed = pa.Table.from_pylist(
        [dict(**ex.row(), frames=[row])], schema=evidence.SCHEMA
    ).to_pylist()[0]
    displayed = bench.item(packed)
    assert displayed["atoms"][0][0] == [0, "H", 0, 0, 0]
    assert [a[0] for a in displayed["atoms"][0][1:]] == info["neighbor_indices"]
    assert len(displayed["options"]) == len(ex.actions)
    assert np.allclose(
        np.linalg.norm(np.array(displayed["atoms"][0])[1:, 2:].astype(float), axis=1),
        displayed["radii"],
        atol=1e-6,
    )
    lines = ex.prompt.splitlines()
    lines[2], lines[3] = lines[3], lines[2]
    atoms = info["neighbor_indices"]
    atoms[0], atoms[1] = atoms[1], atoms[0]
    # The first pair is equidistant. Historical ordering and signed zero are accepted.
    rotated = replace(
        ex,
        details=json.dumps(info, sort_keys=True, separators=(",", ":")),
        prompt="\n".join(lines).replace(" 0.000", " -0.000"),
    )
    evidence.reproduce(rotated, [row], None)
    other = next(v for v in ex.actions if v != ex.answer)
    with pytest.raises(ValueError, match="Cannot reproduce"):
        evidence.reproduce(replace(ex, answer=other), [row], None)
    bad = ex.prompt.splitlines()
    bad[2] = bad[2].split()[0] + " 0.000 0.000 0.000"
    with pytest.raises(ValueError, match="Unmatched neighbor"):
        evidence.reproduce(replace(ex, prompt="\n".join(bad)), [row], None)
    info["basis"][0] = info["basis"][1]
    with pytest.raises(ValueError, match="Invalid basis"):
        evidence.reproduce(replace(ex, details=json.dumps(info)), [row], None)


def test_measurements_and_two_frame_examples(tmp_path):
    row = sample()
    rng = np.random.default_rng(71)
    info = dict(source="crystal", object="ice.parquet")
    modes = dict(
        **info, system="a", predicted_phonon_stable=True, formula="CHNO", min_frequency_thz=0.5
    )
    charges = dict(**info, source_row=10, mulliken_charges_e=[0.25, 0.5, -0.25, -0.5])
    rho = dict(
        **info,
        source_row=10,
        pairs=[[0, 1], [0, 2]],
        distances_angstrom=[1.0, 1.0],
        midpoint_density_e_a3=[0.5, 0.25],
    )
    extra = {
        **row,
        "energy_ev": -6.5,
        "source_row": 11,
        "positions_angstrom": [[0, 0, 0.1], *row["positions_angstrom"][1:]],
    }
    energy = tasks.energy_prompt(row, extra, rng)
    order = [row if n == 10 else extra for n in energy.source_rows]
    with pytest.raises(ValueError, match="provenance"):
        evidence.reproduce(energy, order[::-1], None)
    examples = [
        (tasks.mode_prompt(row, modes), [row], "phonons", modes),
        (population.contrast(row, charges, rng), [row], "population", charges),
        (tasks.charge_prompt(row, rho, rng), [row], "density", rho),
        (energy, order, None, None),
    ]
    entries = []
    for ex, frames, kind, side in examples:
        assert evidence.reproduce(ex, frames, side) == 0
        if side:
            with pytest.raises(ValueError, match="provenance"):
                evidence.reproduce(ex, frames, {**side, "object": "other"})
        entries.append(dict(**ex.row(), frames=frames, **({kind: side} if kind else {})))
    path = tmp_path / "evidence.parquet"
    pq.write_table(pa.Table.from_pylist(entries, schema=evidence.SCHEMA), path)
    packed = pq.ParquetFile(path).read().to_pylist()
    assert [evidence.check_row(r) for r in packed] == [0] * 4
    examples = [bench.item(r) for r in packed]
    assert len(examples[-1]["atoms"]) == len(examples[-1]["cells"]) == 2
    assert examples[-1]["rows"] == list(energy.source_rows)
    assert examples[2]["signals"]["pairs"]
    packed[2]["density"]["distances_angstrom"][0] = 3.25
    with pytest.raises(ValueError):
        bench.item(packed[2])
    packed[2]["density"]["distances_angstrom"][0] = 1.0
    packed[2]["density"]["midpoint_density_e_a3"].reverse()
    with pytest.raises(ValueError):
        evidence.check_row(packed[2])
    packed[0]["population"] = charges
    with pytest.raises(ValueError, match="supplemental"):
        evidence.check_row(packed[0])


def test_compare_displayed_predictions(tmp_path):
    keys = dict(id="one", task="density", answer="B")
    sample = dict(**keys, options=["first", "second"])
    prediction = dict(**keys, moves=["A", "B"], probabilities=[0.92, 0.08], legal_mass=1e-4)
    assert bench.join(sample, prediction) == ["A", 0.92, 0.0001]
    for changes in (
        {"id": "two"},
        {"task": "force"},
        {"answer": "A"},
        {"moves": ["D"]},
        {"legal_mass": float("nan")},
    ):
        with pytest.raises(ValueError):
            bench.join(sample, {**prediction, **changes})
    report = dict(count=1, selection=dict(recommended="supervised"), results={})
    for model in bench.POLICIES:
        path = tmp_path / (model + ".json")
        path.write_text(json.dumps([prediction]))
        report["results"][model] = dict(predictions_sha256=bench.digest(path))
    (tmp_path / "result.json").write_text(json.dumps(report))
    scores, _ = bench.policies(tmp_path)
    assert all(scores[model]["one"] == prediction for model in bench.POLICIES)
    path.write_text(json.dumps([]))
    with pytest.raises(ValueError, match="differs"):
        bench.policies(tmp_path)


def test_find_unique_source_row(tmp_path):
    data = [{**sample(), "source_row": i} for i in [30, 61, 10, 2, 4, 61]]
    p = tmp_path / "data.parquet"
    pq.write_table(pa.Table.from_pylist(data, schema=records.SCHEMA), p, row_group_size=2)
    assert set(evidence.fetch_rows(p, records.SCHEMA, "source_row", {4, 10})) == {4, 10}
    with pytest.raises(ValueError, match="missing"):
        evidence.fetch_rows(p, records.SCHEMA, "source_row", {31})
    with pytest.raises(ValueError, match="Nonunique"):
        evidence.fetch_rows(p, records.SCHEMA, "source_row", {61})


def test_build_and_portable_replay(tmp_path, monkeypatch):
    from types import SimpleNamespace

    frame = sample()
    task = generate(frame, "force")
    lock = "1" * 64
    shard = SimpleNamespace(token=lock, source=SimpleNamespace(id="crystal"))
    monkeypatch.setattr(evidence, "inputs", lambda *_: ({"key": [(shard, "trial", 0, task)]}, {}))
    data = tmp_path / "frames" / "crystal"
    data.mkdir(parents=True)
    pq.write_table(
        pa.Table.from_pylist([frame], schema=records.SCHEMA), data / (lock[:16] + ".parquet")
    )
    dest = tmp_path / "out"
    info = evidence.build(None, tmp_path, dest, splits=[task.split])
    assert not info["complete"] and info["objects"] == 1
    compact = evidence.verify(dest)["contents"][task.split]
    assert compact["questions"] == compact["unique_frames"] == 1 and compact["unique_atoms"] == 4
    with pytest.raises(ValueError, match="incomplete"):
        evidence.add_release(None, dest)
    part = dest / (task.split + ".parquet")
    part.write_bytes(part.read_bytes() + b"x")
    with pytest.raises(ValueError, match="changed"):
        evidence.verify(dest)


def test_phonon_ties_are_checked_against_real_images():
    row = sample()
    obs = dict(
        source="crystal",
        object="ice.parquet",
        system="a",
        predicted_phonon_stable=True,
        formula="CHNO",
        min_frequency_thz=0.5,
    )
    ex = tasks.mode_prompt(row, obs)
    question, rest = ex.prompt.split("of ")
    names, ending = rest.split(".\n", 1)
    neighbors = names.split(", ")
    neighbors[0], neighbors[1] = neighbors[1], neighbors[0]
    alt = replace(ex, prompt=question + "of " + ", ".join(neighbors) + ".\n" + ending)
    assert ex != alt and evidence.reproduce(alt, [row], obs) == 0
    with pytest.raises(ValueError, match="Wrong phonon"):
        evidence.reproduce(
            replace(alt, prompt=alt.prompt.replace(neighbors[0], "Fe 1.000", 1)), [row], obs
        )


def test_force_viewer_preserves_predictions_and_reprojects_the_aligned_vector():
    prompt = dict(
        id="prompt",
        task="force",
        source="ani2x",
        rows=[22],
        answer="A",
        options=["+x", "-x", "+y", "-y", "+z", "-z"],
        predictions=[["A", 0.99, 0.9]],
        signals=dict(
            center=0,
            basis=[[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]],
            target_force_ev_a=[1.0, 0.0, 0.0],
        ),
    )
    loc = dict(lock_id="source", source_row=22, frame_row=123, reference_row=456)
    label = dict(
        **loc,
        id="prompt",
        center=0,
        native_center=1,
        eligible=True,
        stored_target_ev_a=[1.0, 0.0, 0.0],
        reference_target_ev_a=[0.0, -1.0, 0.0],
        stored_answer="A",
        reference_answer="D",
        different_answer=True,
    )
    ref = dict(
        **loc, n_atoms=2, native_indices=[1, 0], forces_ev_a=[[0.0, 0.0, 1.0], [0.0, 0.0, -1.0]]
    )
    after = bench.reference_force(prompt, label, ref)
    assert prompt["answer"] == "A" and after["answer"] == "D"
    assert prompt["predictions"] == after["predictions"]
    assert after["original"]["answer"] == "A" and after["original"]["force"] == [1.0, 0.0, 0.0]
    assert after["signals"]["target_force_ev_a"] == [0.0, -1.0, 0.0]
    for change in (
        dict(source_row=23),
        dict(native_center=0),
        dict(eligible=False),
        dict(reference_answer="A"),
        dict(reference_target_ev_a=[0.0, 1.0, 0.0]),
        dict(different_answer=False),
    ):
        with pytest.raises(ValueError):
            bench.reference_force(prompt, dict(label, **change), ref)
    for change in (dict(native_indices=[0, 1]), dict(forces_ev_a=ref["forces_ev_a"][::-1])):
        with pytest.raises(ValueError):
            bench.reference_force(prompt, label, dict(ref, **change))
