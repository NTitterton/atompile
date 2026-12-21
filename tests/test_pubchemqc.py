import io
import json
from collections import Counter

import numpy as np
import pytest

from atompile.catalog import Catalog
from atompile.pubchemqc import (
    FIELDS,
    electronic_prompt,
    objects,
    observation,
    orbitals,
    read_pubchemqc,
)
from atompile.tasks import neighbors


def molecule(cid=22):
    return {
        "cid": cid,
        "state": "S0",
        "atomic-numbers": [6, 6, 8],
        "atom-count": 3,
        "number-of-atoms": 3,
        "coordinates": [0.0, 0, 0, 1.45, 0, 0, 2.0, 0.05, 0.98],
        "charge": 0.0,
        "multiplicity": 1,
        "mulliken-partial-charges": [0.17, 0.12, -0.29],
        "lowdin-partial-charges": [0.21, 0.11, -0.32],
        "total-energy": -19.5,
        "energy-alpha-homo": -6.0,
        "energy-alpha-lumo": 1.5,
        "energy-alpha-gap": 7.5,
        "homos": [1],
        "orbital-energies": [[-18, -6.0, 1.5, 9.4]],
        "frequencies": [58.2, 120.6, 380.4],
        "intensities": [0.0003, 0.0, 0.0012],
    }


def test_streamed_objects_require_complete_array():
    data = [molecule(i) | {"test": "β} , {☁"} for i in range(8)]
    for pretty in (None, 4):
        text = json.dumps(data, indent=pretty, ensure_ascii=False)
        for n in (1, 37, 3112):
            assert list(objects(io.StringIO(text), chunk=n)) == data
    for text in ("[{", "[{},]", "[{},{}][{}]", "[] trailing", "[{}, 2]", "{}", "[{bad}]"):
        with pytest.raises(ValueError):
            list(objects(io.StringIO(text), chunk=2))
    with pytest.raises(ValueError):
        list(objects(io.StringIO('[{"abc": 1000}]'), maximum=5))


def test_paired_selection_and_native_units(tmp_path):
    import pyarrow as pa

    path = tmp_path / "raw.json"
    path.write_text(json.dumps([molecule(k) for k in range(1, 190)]))
    reference = None
    for src in Catalog.load().select(["pubchemqc"], first=1):
        stats = Counter()
        extra = []
        batches = list(read_pubchemqc(src, path, stats, extra, every=8, batch_size=11))
        data = pa.Table.from_batches(batches)
        signals = pa.Table.from_pylist(extra, schema=FIELDS).to_pylist()
        assert stats["examined"] == 189
        assert len(signals) == len(data) == 189 - stats["sampled_out"]
        assert data["energy_ev"].null_count == len(data)
        assert signals[0]["energy_native"] == -19.5
        assert signals[0]["gap_native"] == [7.5]
        assert signals[0]["frequencies_cm1"][0] == pytest.approx(58.2)
        frame = data.to_pylist()[0]
        assert frame["charges_e"] == pytest.approx(molecule()["mulliken-partial-charges"])
        ex = electronic_prompt(frame, signals[0], np.random.default_rng(8))
        if src.source.id == "pcq-pm6":
            assert ex.task == "vibration" and ex.answer == "C"
        else:
            assert ex.task == "population"
            assert "Löwdin" in ex.prompt
        ids = [r["cid"] for r in signals]
        assert ids == [r + 1 for r in data["source_row"].to_pylist()]
        if reference is not None:
            assert reference == ids
        reference = ids


def test_bad_ladder_and_nonconserving_population():
    item = molecule()
    assert orbitals(item)["gap_native"] == [7.5]
    assert not orbitals(item | {"energy-alpha-gap": 9.0})
    assert not orbitals(item | {"homos": [-1]})
    assert not orbitals(item | {"homos": [3]})
    source = next(Catalog.load().select(["pcq-pm6"]))
    frame, signal = observation(
        source, 0, item | {"mulliken-partial-charges": [0, 0, 0.5], "frequencies": [0]}, Counter()
    )
    assert frame["charges_e"] is None
    assert signal["frequencies_cm1"] is None


def test_tie_order_independent_of_tiny_roundoff():
    def offsets(epsilon):
        row = dict(
            positions_angstrom=[[0.0] * 3, [0.0, 1 + epsilon, 0.0], [-1.0, 0.0, 0.0], [0, 0, 1]],
            pbc=[False] * 3,
        )
        ids, _, _ = neighbors(row, 0)
        return ids.tolist()

    assert offsets(1e-14) == offsets(-1e-14) == [2, 3, 1]


def test_method_comparison_rejects_misalignment():
    from atompile.methods import compare

    b3, pm6 = Catalog.load().select(["pubchemqc"], first=1)
    counts = Counter()

    def pair(shard):
        frame, extra = observation(shard, 0, molecule(), counts)
        return frame | extra

    first, second = pair(b3), pair(pm6)
    assert compare(first, second, b3.path, pm6.path, counts)["mulliken_mae_e"] == 0
    for key, value in (
        ("multiplicity", 3),
        ("atomic_numbers", [8, 6, 6]),
        ("positions_angstrom", np.asarray(second["positions_angstrom"]) + 0.002),
    ):
        assert compare(first, second | {key: value}, b3.path, pm6.path, counts) is None
    assert counts["different_positions"] == counts["different_states"] == 1
    assert counts["different_elements_or_order"] == counts["accepted"] == 1
    with pytest.raises(ValueError):
        compare(first, second | {"cid": 101}, b3.path, pm6.path, counts)
