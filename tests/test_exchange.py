"""Check the physics, element labels, edited bond graph, and deployed field ranking."""

import itertools
import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from atompile.fetch import digest
from nanollm.gears import panel, parts
from nanollm.synthesis import design, outcomes, space


def test_product_order_and_constrained_decoding():
    menu = [{0: -0.4, 1: -1.5}, {0: -0.2, 2: -0.4}, {1: -2.3, 2: -0.2}, {4: 0}, {3: -0.2, 4: -1.1}]
    expected = sorted(
        (-math.fsum(col[x] for col, x in zip(menu, program, strict=True)), program)
        for program in itertools.product(*menu)
    )
    records = design.best_products(menu, 7)
    # Compare the exact top-k ordering and bound the rounding in sequential
    # additions against an independently summed exhaustive reference.
    assert [tuple(r["program"]) for r in records] == [x for _, x in expected[:7]]
    for r, (cost, _) in zip(records, expected[:7], strict=True):
        assert abs(r["log_probability"] + cost) <= math.ulp(cost)
    legal = [(0, 1), (0, 2), (1, 2), (4,), (3, 4)]
    assert design.decode(["001", "102", "202", "304", "403"], legal) == [1, 2, 2, 4, 3]
    for bad in ("1", "021", "００１", "1.0", "100", "0-1", "010"):
        with pytest.raises(ValueError, match="token"):
            design.decode([bad, "102", "202", "304", "403"], legal)

    class Flat:
        class codec:
            single = staticmethod(int)

        @staticmethod
        def logits(prompt):
            return torch.zeros(1000)

    top, masses = design.predict(Flat(), "trial", legal, 4)
    assert top[0]["program"] == [0, 0, 1, 4, 3]
    assert np.isclose(np.exp(top[0]["log_probability"]), 1 / 16)
    assert np.allclose(masses, [0.002] * 3 + [0.001, 0.002])


def test_request_and_statistics():
    data = json.loads(Path("examples/briefs/assembly.json").read_bytes())
    assert design.validate(data).record() == data
    for key, x in (("pitch", 27.3), ("span", float("inf")), ("pair", "S8-P6"), ("load", "270")):
        with pytest.raises(ValueError):
            design.validate({**data, "window": {**data["window"], key: x}})
    draws = outcomes.resample(["A", "B", "B", "C"])
    assert (draws[:, 0] == 0).all() and (draws[:, -1] == 3).all()
    v = outcomes.paired([1, 1, 1, 2], [1, 0, 0, 1], draws)
    assert v["p05"] == v["p95"] == 0.75 and v["ties"] == 1
    y = dict(
        accurate=True,
        admissible=True,
        status="completed",
        delivery_fraction=0.25,
        load_work_ev=1,
        positive_work_ev=3,
        delta_energy_ev=-1,
    )
    z = dict(accurate=False, admissible=False, status="unseated")
    check = outcomes.work([y, z])
    assert check["unconditional_delivery"] == 0.125
    assert check["drawdown_ev"] == 1 and check["aggregate_delivery"] == 0.25
    with pytest.raises(ValueError):
        outcomes.work([{**y, "positive_work_ev": 4}])


@pytest.mark.skipif(
    not (
        parts.REFERENCE.exists()
        and parts.LIBRARY.exists()
        and parts.LIBRARY.with_name("_trajectory.so").exists()
    ),
    reason="Needs local CAD reference and native contacts",
)
def test_geometry_export_and_motion(tmp_path):
    data = json.loads(Path("examples/briefs/assembly.json").read_bytes())
    folder = tmp_path / "pair"
    result = design.design(
        data, folder, manual=["001", "102", "204", "303", "404"], pitches=1, dt=0.02
    )
    assert result["state"] == "loaded"
    assert result["driver"]["recipe"] == ["flank-"] and result["follower"]["recipe"] == ["flank+"]
    assert result["source"]["codes"] == space.program_codes([1, 2, 4, 3, 4])
    loaded, pair, mount, duty = panel.open_pair(folder)
    assert loaded == result and pair.ratio == 0.5 and mount.clock == 4
    assert duty.load == 900 and mount.span == 80.75
    cases = panel.conditions(json.loads(Path("configs/beam.json").read_bytes()), duty)
    assert cases["reverse"]["load_pn_nm"] == -900 and cases["overload"]["load_pn_nm"] == 1500
    for filename, key in result["files"].items():
        assert digest(folder / filename) == key
    motion = np.load(folder / "motion.npy", allow_pickle=False)
    assert motion.shape == (2501, 10)
    assert np.allclose(motion[0, 1:3], result["initial_pose_rad_rad_angstrom_angstrom"][:2])
    with np.load(folder / "geometry.npz", allow_pickle=False) as geometry:
        z = geometry["atomic_numbers"]
        xyz = geometry["positions_angstrom"]
        graph = geometry["bonds"]
        idx = geometry["source_index"]
        assert len(z) == 15584 and len(z) == len(idx)
        assert (z[idx == -1] == 1).all() and (idx == -1).sum() == sum(
            result[part]["hydrogen_caps"] for part in ("driver", "follower")
        )
        xyz_rows = (folder / "pair.xyz").read_text().splitlines()
        assert int(xyz_rows[0]) == len(z) == len(xyz_rows) - 2
        assert np.allclose(xyz, np.loadtxt(folder / "pair.xyz", skiprows=2, usecols=(1, 2, 3)))
        blocks = (folder / "pair.mol").read_text().splitlines()
        row = blocks.index("M  V30 BEGIN ATOM") + 1
        assert blocks[row + len(z)] == "M  V30 END ATOM"
        atoms = [a.split() for a in blocks[row : row + len(z)]]
        assert all(a[3] == ("C" if i == 6 else "H") for a, i in zip(atoms, z, strict=True))
        assert np.allclose([[float(t) for t in a[4:7]] for a in atoms], xyz)
        edge = blocks.index("M  V30 BEGIN BOND") + 1
        bonds = np.array([list(map(int, a.split()[-2:])) for a in blocks[edge : edge + len(graph)]])
        assert np.array_equal(bonds - 1, graph)
        assert blocks[edge + len(graph)] == "M  V30 END BOND"
    with pytest.raises(FileExistsError):
        design.design(data, folder, manual=result["source"]["codes"])
    (folder / "pair.xyz").write_text("Invalid")
    with pytest.raises(ValueError, match="Changed portable"):
        panel.open_pair(folder)
