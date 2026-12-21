"""The portable Fermi records audit the entropy correction and displacement direction."""

from copy import deepcopy

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from atompile import thermal as panel
from atompile.fetch import atomic_json, digest


def geometry(label):
    site, layer, state = label.split("-")
    n = {"1": 30, "2": 57, "3": 115}[layer]
    xy = np.zeros((n, 3))
    xy[0] = [1.65, 0, 0]
    return dict(
        split="diagnostic",
        method="airebo",
        fragment=label,
        shell=int(layer),
        contact=int(site[1:]),
        preparation=state,
        center=[0, 1, 2],
        positions_angstrom=xy.tolist(),
        atom_numbers=[1, 6, 6] + [1] * (n - 3),
        input_sha256="input-" + label,
        result_sha256="result",
        direction=[1.0, 0, 0],
        projected_ev_a=1.2,
    )


def observations(g, temp=300):
    p = dict(
        source=g["input_sha256"],
        version="thermal-rks-density-v3",
        max_steps=80,
        free_tolerance=1e-10,
        gradient_tolerance=3e-7,
        kb_ev_k=panel.KB,
        electronic_kelvin=temp,
        script="solver",
        settings=dict(
            model="RKS PBE-D3(BJ)",
            functional="pbe,pbe",
            basis="def2-svp",
            auxbasis="def2-universal-jfit",
            spin=0,
            charge=0,
            atm=False,
            grid_response=True,
            grid=1,
        ),
    )
    rows = {}
    for tag, delta in panel.STATES.items():
        free = -1234.0 - 0.625 * delta
        entropy = 1 + 50 * delta
        rows[tag] = dict(
            recipe=dict(protocol=p, offset=delta, site=0),
            ao=200,
            density="density",
            free_energy_ev=free,
            entropy_kb=entropy,
            energy_ev=free + temp * panel.KB * entropy,
            dispersion_ev=-0.1,
            errors={
                k: 0.0
                for k in ("energy_ha", "free_ha", "particle", "orbital", "occupation", "density")
            },
            gap_ev=0.2,
            frontier_occupation=[2.0, 1.4, 0.6, 0.0],
            inner_iterations=[[1, -3.0, 1e-9, 1e-9]],
        )
    f = np.zeros_like(g["positions_angstrom"])
    f[:2, 0] = [0.625, -0.625]
    rows["base"].update(forces_ev_a=f.tolist(), projected_force_ev_a=0.625, net_force_ev_a=0.0)
    return rows


@pytest.mark.parametrize(
    "issue", ["energy", "state", "gradient", "offset", "entropy", "trial", "iterations", "source"]
)
def test_inconsistent_records_are_rejected(issue):
    g = geometry(panel.CONTROL)
    records = observations(g)
    check = panel.entry(g, None, 300, records, {"base": "a"})
    assert check["central_ev_a"] == pytest.approx(0.625)
    assert check["internal_slope_ev_a"] < 0
    record = records["plus"]
    if issue == "energy":
        record["energy_ev"] += 0.02
        record["free_energy_ev"] += 0.02
    elif issue == "state":
        record["errors"]["density"] = 0.1
    elif issue == "gradient":
        records["base"]["forces_ev_a"][1][0] = 0.0
    elif issue == "offset":
        record["recipe"]["offset"] = -0.002
    elif issue == "entropy":
        record["entropy_kb"] *= 0.01
    elif issue == "trial":
        record["recipe"]["site"] = 2
    elif issue == "iterations":
        record["inner_iterations"][0][2] = 0.02
    elif issue == "source":
        g["input_sha256"] = "other"
    with pytest.raises(ValueError):
        panel.entry(g, None, 300, records, {"base": "a"})


def test_thermal_package_roundtrip(tmp_path):
    fixed = tmp_path / "contacts"
    fixed.mkdir()
    raw = tmp_path / "raw"
    out = tmp_path / "bundle"
    data = []
    for key, temp in panel.cases():
        g = geometry(key)
        if temp == 300:
            data.append(g)
            if g["shell"] != 3:
                data.append(dict(g, method=panel.contact.PBE))
        for n, row in observations(g, temp).items():
            atomic_json(raw / f"{key}-{temp}K" / (n + ".json"), row)
    path = fixed / "interface_forces.parquet"
    pq.write_table(pa.Table.from_pylist(data), path)
    atomic_json(
        fixed / "manifest.json", dict(files=dict(interface_forces=dict(sha256=digest(path))))
    )
    result = panel.build(raw, out, fixed)
    assert result["states"] == 39 and result["control_3000_minus_300_ev_a"] == 0
    assert len(result["cases"]) == 4 and result["max_error_ev_a"] < 1e-8
    checked = panel.validate(out, fixed)
    assert len(checked["files"]) == 39
    other = deepcopy(checked)
    other["report"]["states"] -= 1
    atomic_json(out / "manifest.json", other)
    with pytest.raises(ValueError, match="thermal comparison"):
        panel.validate(out, fixed)
    atomic_json(out / "manifest.json", checked)
    path = out / next(iter(checked["files"]))
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError, match="thermal comparison"):
        panel.validate(out, fixed)
