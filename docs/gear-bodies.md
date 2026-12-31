# Gear Bodies

[AtomPile tables](https://huggingface.co/datasets/nicktitterton/atompile/tree/gear-bodies) · [Exact downloads](../RELEASE.md#download-the-follow-up-experiments)

What happens to motion and stiffness if you carve material out from behind a gear's teeth? Start with a solid sixteen-tooth follower, cut the same rows off every tooth, then vary the interior. Every pair uses the same eight-tooth driver.

The twelve machines include the intact follower, the common tooth-edited reference, two [opening patterns](body-cuts.md), two picked by a [spring calculation](body-response.md) and six [site-by-site cuts](body-topology.md). The dataset also preserves intermediate and rejected proposals. All of it is **public practice data**. The two tasks are [driving a brake](five-loads.md) and [flexing and recovering](compliance.md). Each uses its own solver and success criteria.

## Find the right table

| Table | Rows | What one row describes |
| --- | ---: | --- |
| `rotors/geometry` | 13 | One finished rotor in local coordinates, its bonds and the changes from its parent. |
| `pairs/practice` | 12 | Driver and follower IDs, moving mass, dimensions and results of separate stiffness and recovery checks. |
| `proposals/practice` | 5,632 | One attempted edit with its parent, full deletion set, result and available estimates. |
| `twists/practice` | 55 | One of five fixed rotation angles per edited follower. |
| `cycles/practice` | 99 | One point along two signed loading and unloading cycles for the same follower. |
| `states/practice` | 99 | Coordinates and internal forces for every site at the corresponding cycle point. |
| `measurements/practice` | 7,680 | One rigid launch at one integration step. Keep failed starts and energy rejections. |
| `tasks/practice` | 2 | The rules, lineup and original scores for one task as JSON. |

The 2,929 proposals that reached a constructed drawing represent 2,814 distinct carbon cuts. For a split, group by `carbon_sha256` and keep relatives, repeated loads and whole trajectories together. A random row split leaks designs. A score or a measured response is an answer, so keep it out of a prediction prompt.

## Reconstruct a shape

Use a local copy of the archive. Set `ROOT` to the directory containing `manifest.json` and `DATA` to the expected SHA-256 of that manifest. The [portable reader](../src/atompile/gear_bodies.py) checks geometry against the stored parent, mass, moment and edges without loading a neural model.

```python
from pathlib import Path
import os
from atompile import gear_bodies as gb
from atompile.snapshot import Snapshot

db = Snapshot(Path(os.environ["ROOT"]), sha256=os.environ["DATA"])
lab = gb.Drawings.from_tables(db)
part = lab.variants["spring-varied"].part
print(part.atoms.xyz.shape, part.bonds.shape)

history = gb.rows(db, "proposals", "practice")
row = next(r for r in history if r["result"] == "eligible")
cut = lab.proposal(row)
print(row["id"], row["pair_mDa"] / 1000, "Da", len(cut.caps), "caps")
```

Bond endpoints and site indices start at zero. On a finished rotor, `retained` and `removed` refer to its immediate parent. Each new hydrogen lies 1.095 Å from the retained carbon along a broken bond. A proposal's `body_carbons` already includes all previous deletions, in the reference follower's numbering. Apply that list once to the reference.

## Read a loaded shape in ASE

Install the [ASE extra](../AGENTS.md#checks). The eleven edited followers each have nine successive states. Index 0 is relaxed with no applied torque. The four subsequent loads alternate with four releases. Use the same body and index when joining the state and its solver diagnostics. The shared `state_sha256` checks the atom order and exact values.

```python
state = lab.equilibrium(db, "fixed-240317", 1)
print(len(state), state.info)
print(state.get_potential_energy(), "eV")
forces = state.get_forces()
print(forces.shape, state.arrays["rim"].sum(), "rim sites")
```

This reads 10,062 atoms at the first applied load on that follower. Forces are in eV/Å and the stored potential energy excludes external work. The hub is held fixed and the clamped rim rotates as a unit. The supplied forces include internal reactions at those sites. A large force there is expected. The [original check](compliance.md#which-designs-passed-both-cycles) marked one follower unresolved when the solver ran out of travel. The subsequent wider-range check has its own record.

## Recover a launch and both scores

```python
trials = gb.rows(db, "measurements", "practice")
trial = next(r for r in trials if r["body"] == "spring-varied"
             and r["status"] == "completed" and r["drive"] == "torque")
pair = lab.launch(trial)
print(trial["start"], trial["load_pn_nm"], trial["within_budget_pass"])
print(pair["positions_angstrom"].shape, pair["velocities_angstrom_ps"].shape)
print(pair["bond_index"].shape)

services = gb.loads(db)
for motor, result in services.items():
    print(motor, result["budgets"]["90"]["required"])
grades, limits = gb.elastic(db)
print(limits["90"])
```

The launch is the seated **initial** assembly. A completed trajectory can still fail. Look at `admissible` for the mechanical checks and `within_budget_pass` for the additional 80 eV cap. Compare both integration steps for the same body, nominal load, starting tooth, drive and start. `required` is null if every eligible design misses at least one required start at every setting. A separate diagnostic assigns zero to a failure and averages across starts. A good average cannot qualify a design.

## Build and verify the tables

The [builder](../scripts/workshop/pack_bodies.py) needs the measured trajectories and the 99 stored equilibrium files from the [two-cycle study](compliance.md#reproduce-the-exercise). Use `STATES` for their directory. The two audits use only the package and the study files in the checkout.

```sh
export ROOT=artifacts/experiments/gear-bodies
python scripts/workshop/pack_bodies.py build --states "$STATES" --folder "$ROOT"
export DATA=$(python -c 'import json; print(json.load(open("reports/gear-bodies-dataset.json"))["sha256"])')
python scripts/workshop/pack_bodies.py audit --folder "$ROOT" --sha256 "$DATA"
python scripts/workshop/pack_bodies.py audit --folder "$ROOT" --sha256 "$DATA" --verify
```

Keep the [Diamond Machine Parts license](../third_party/Diamond_Machine_Parts.LICENSE) with the derived geometries. The archive retains provenance and reports for both studies. Neither test establishes that a flexible machine in motion could sustain the measured load.

## Change a single tooth

The [tooth recipe](tooth-recipe.md) reuses the stock S8 and H16 in this rotor table. Reconstruct a 16-digit drawing or any of its 48 single edits without downloading a separate set of coordinates for each wheel.
