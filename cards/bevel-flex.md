# AtomPile Bevel Flex

What happens to a gear tooth under load if its atoms can move? These data pair the hardest tooth contacts in a rigid simulation with zero-temperature energy minimizations of the same 10,092-site machine. Each structure contains two diamondoid gears and their carbon nanotube bearings. The collection supplies **{{VECTORS}} force vectors** in the original atom order.

{{COUNTS}}

## Read the arrays

```python
import numpy as np
from datasets import load_dataset

def rows(name):
    return load_dataset("nicktitterton/atompile", name, revision="bevel-flex",
                        split="test", streaming=True)

z = np.array([s["number"] for s in rows("sites")])
for item in rows("states"):
    if item["forces_ev_a"] is None:
        continue
    xyz = np.asarray(item["positions_angstrom"]).reshape(-1, 3)
    f = np.asarray(item["forces_ev_a"]).reshape(-1, 3)
    assert xyz.shape == f.shape == (len(z), 3)
    print(item["state_id"], item["energy_ev"], f.sum(axis=0))
    break
```

- `states` contains the starting coordinates once per installation, direction, peak source and installed design. Each eligible start has two successors, one per support. The `rigid` rows are starting geometries evaluated using the same force field as the relaxed rows. A rejected start has null force and energy and no successor. `pose_ps` identifies the instant in the source simulation. The relaxed structures are static. Their time label only links them to that instant.
- `contacts` links `from_state` and `to_state` to `state_id`. `excluded` is empty on eligible rows. Read the peak source, installed design, support choice, starting and settled force magnitudes, remaining constraint forces, rim motion, changes in close pairs and the full minimizer history. `energy_ev` and `force_norm_ev_a` here are lists in evaluation order. A trial step can be rejected by the line search. The returned state uses the lowest measured energy.
- `sites` gives zero-based indices, elements, membership, original drawing coordinates and fixed-site masks. `bonds` lists the original drawing's undirected edges. The AIREBO potential evaluates interactions directly from positions.

Each flattened array contains x, y, z in succession for every atom. Coordinates use Å and forces use eV/Å. Forces on constrained atoms are included. `array_sha256` hashes the contiguous little-endian float64 position bytes followed by force bytes when present.

## Interpretation and splitting

The study starts from the 32 held-out installations of the prescribed-speed Bevel experiment. Keep all rows in the **test** split when evaluating that game. The game and these data share the same machine. For a separate force-learning study, group all designs, directions, supports, peak sources and cold repeats by `case` before partitioning. The single cold failure was chosen after examining the results. Keep it separate from any estimate of typical performance.

For both signs of each installation, take the two angles at the maximum resultant tooth force on the pilot and again on the selected build. At each of these poses place the pilot (1280), the selected mounting (1858) and that mounting with its stationary drive tube reset to zero (1856). Hold the same shaft ends and either the marked sites of each tube (`anchors`) or all tube sites (`tubes`). Use LAMMPS AIREBO with free boundaries and the pinned hydrocarbon parameters. The static comparison measures force redistribution under these constraints. It cannot determine drive efficiency, heat dissipation, material lifetime or the largest force during a flexible trajectory.

## Source and license

The structure is Tom Moore's [Diamond Machine Parts](https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3), `90_deg_spur_gear_sing_sup.mmp`, SHA-256 `{{SOURCE}}`. Retain the MIT notice in `provenance/Diamond_Machine_Parts.LICENSE`. New measurements by Nick Titterton are available under CC BY 4.0. The source plans, original measurements and solver records are in `provenance`. Cite Stuart, Tutein and Harrison, *A reactive potential for hydrocarbons with intermolecular interactions*, J. Chem. Phys. 112, 6472–6486 (2000), for the AIREBO model.
