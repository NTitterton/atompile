# AtomPile Bevel Forces

What happens when two methods predict forces at exactly the same atomic positions? This collection pairs coordinates and AIREBO forces with **{{VECTORS}} neural force vectors** and the same number of predicted partial charges. The machine contains two hydrocarbon gears and their carbon nanotube bearings. Each of the 508 main geometries has 10,092 atoms. Read them directly here or join them to [Bevel Flex](https://huggingface.co/datasets/nicktitterton/atompile/tree/bevel-flex) by `state_id`.

**Keep the four predictions separate.** The neural model operates far beyond its [reported size range](https://github.com/isayevlab/aimnetcentral/blob/main/docs/models/aimnet2.md#limitations). Individual members can give widely different directions, forces and charges. Treat the data as an extrapolation study. None of these observations establishes experimental accuracy or convergence of the full machine in a second potential.

In 246 of 254 relaxed poses the AIREBO and ensemble output-side vectors pointed more than 90° apart. On 30 complete paired installations the selected design reduced the mean neural reaction by 0.359 nN. Excluding member 0 or member 2 reverses that result. [Compare the members and charge diagnostics](https://github.com/NTitterton/atompile/blob/main/docs/bevel-forces.md#does-the-force-difference-survive-a-change-of-model).

{{COUNTS}}

## Read a complete assembly

```python
from datasets import load_dataset
import numpy as np

def rows(config, split="test"):
    return iter(load_dataset("nicktitterton/atompile", config,
                             revision="bevel-forces", split=split, streaming=True))

s = next(rows("states"))
p = next(rows("predictions"))
assert s["state_id"] == p["state_id"]
assert s["array_sha256"] == p["source_sha256"]
xyz = np.asarray(s["positions_angstrom"]).reshape(-1, 3)
reference = np.asarray(s["forces_ev_a"]).reshape(-1, 3)
forces = np.asarray(p["forces_ev_a"], dtype="f4").reshape(4, -1, 3)
charge = np.asarray(p["charge_e"], dtype="f4").reshape(4, -1)
assert forces.shape == (4, len(xyz), 3)
print(s["state_id"], np.max(np.abs(charge), axis=1))
```

- `sites` and `bonds` give the zero-based site order, atomic numbers, pieces, fixed masks and drawing connectivity shared by every assembly. The force calculations include all sites.
- `states` has original coordinates in Å, forces in eV/Å and energy in eV from AIREBO. In the test split `rigid` denotes the starting coordinates and `anchors` the energy minimum found with marked sites held. Both are single configurations. The diagnostic split contains one additional cold control.
- `predictions` contains four AIMNet2 energies, site forces and charges on the warm test states. Reshape the arrays in C order, member first. `prediction_sha256` covers energy as little-endian float64, then forces and charges as little-endian float32. Different methods have distinct energy references.
- `diagnostics` gives the force summed over the output gear and its tube in nN, followed by norms, directions, disagreements and free-site residuals. The first six entries in model lists are AIREBO, the vector mean, then members 0–3. The four additional entries on output comparisons each leave one member out in that order. Member-only quantities such as `peak_abs_charge_e` use order 0–3. A negative cosine means an angle greater than 90 degrees. An undefined cosine is null.

## Read a diagnostic patch

The cold control supplied two fragments. We chose them after inspecting the predictions. One displacement opens a tooth contact and the other extends one internal carbon bond. Each has six boundary sizes with hydrogen caps. The 12 structures and all method checks are in the diagnostic split.

```python
pieces = {x["key"]: x for x in rows("fragments", "diagnostic")}
for measurement in rows("derivatives", "diagnostic"):
    patch = pieces[measurement["key"]]
    f = np.array(measurement["forces_ev_a"]).reshape(-1, 3)
    projected = f[patch["move"]].sum(axis=0) @ patch["axis"]
    assert abs(projected - measurement["analytic_ev_a"]) < 1e-8
    if not measurement["passed"]:
        print(measurement["key"], measurement["method"], measurement["member"])
```

The first `len(source)` fragment atoms follow original site indices in `source`. Remaining sites are caps in the order of `caps`, each a retained and a removed site index. The fragment graph `edges` and displaced indices `move` are local. To reproduce a translation, add `step_angstrom * axis` to the chosen coordinates. The signed force equals minus the energy derivative. Compare with `(minus_ev - plus_ev) / (2 * step_angstrom)`. A neural group with any failed member has `group_passed` false for all members. A single-method calculation uses member zero. The full numerical diagnostics, including the extra displacement sizes and counterpoise calculations, accompany the tables in `provenance`.

The force direction depends on the boundary. After a correction for basis sharing, PBE-D3(BJ) gives +0.0733 eV/Å for opening the 25-atom contact and −0.0515 eV/Å on the 108-atom contact. At 108 atoms AIREBO still favors opening (+0.3879). These are local derivatives at fixed positions. Two of 130 projected forces missed their numerical checks, one GFN2-xTB result and one AIMNet2 member. Keep the failures when [comparing the boundaries](https://github.com/NTitterton/atompile/blob/main/docs/bevel-forces.md#does-a-larger-fragment-settle-the-force-direction).

## Conditions and credit

Each of 32 original installations has two directions, two sources of peak angles and two builds. Pair the starting and relaxed states. Two starting geometries had close reactive contacts and were excluded, removing four states in total. Keep all geometries for one installation together. These are previously studied evaluation installations. Avoid treating the cold control, its fragments or other configurations of the same machine as independent holdouts. See the [comparison protocol](https://github.com/NTitterton/atompile/blob/main/docs/bevel-forces.md) for placement matching, charge precision, electrostatics and interpretation.

Tom Moore's [Diamond Machine Parts](https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3) supplies the drawing `90_deg_spur_gear_sing_sup.mmp` with SHA-256 `{{SOURCE}}`. Retain the MIT notice in `provenance/Diamond_Machine_Parts.LICENSE`. Credit Nick Titterton for the new data under CC BY 4.0. Cite Stuart, Tutein and Harrison for AIREBO, [Anstine, Zubatyuk and Isayev](https://doi.org/10.1039/D4SC08572H) for AIMNet2 and the [pinned checkpoint](https://huggingface.co/isayevlab/aimnet2-wb97m-d3/tree/9f251a1400101048e2a71f4d28e3c5116bde18eb). The electronic calculations used GFN2-xTB through tblite and PBE-D3(BJ) through PySCF and simple-dftd3. Retain their method and version information when reusing the results.
