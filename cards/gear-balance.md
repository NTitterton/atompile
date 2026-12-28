# AtomPile Gear Balance

Can a gearbox selected for efficient motion hold a load when only its shaft cores are constrained? And how many apparent failures are a matter of numerical convergence? This collection pairs a [fixed gear comparison](https://github.com/NTitterton/atompile/blob/main/docs/permanent.md#can-the-fixed-design-hold-torque-with-flexible-teeth) with a separate [solver sensitivity check](https://github.com/NTitterton/atompile/blob/main/docs/static-load.md#does-another-relaxation-resolve-the-borderline-cases). All results are simulations at zero temperature using the AIREBO potential in LAMMPS.

{{COUNTS}}

## What changed?

The original winner held both signs on 13 of 16 installations. The self-play mounting held six. Of those 16 installations, nine for the original and five for self-play passed all stationary checks and all three rigid motion panels. The restarts resolved eight of 11 signed positions in the fixed comparison. Holding both signs rose to 14 for the original and nine for self-play. In the separate earlier study, 23 of 38 numerical misses resolved. Use the [parent links and paired counts](https://github.com/NTitterton/atompile/blob/main/docs/static-load.md#restart-data-and-verified-lineage) to reproduce the two analyses without rerunning the optimizer.

## Read a second relaxation

```python
from datasets import load_dataset

rows = load_dataset("nicktitterton/atompile", "continuations", revision="gear-balance",
                    split="static_relaxed", streaming=True)
changes = [(row["free_before_ev_a"], row["free_after_ev_a"], row["passed"]) for row in rows]
assert len(changes) == 38
print(sum(ok for before, after, ok in changes), "of", len(changes), "resolved")
```

Use `id` to join `trials`, `atoms` and `continuations` **inside one split**. Each row covers one load direction. The physical unit for comparison is an installation with both directions measured. Keep identical hardware and related installations together. These are evaluation observations.

- `fixed` has 128 signed positions. Take four designs from [Fixed Gears](https://huggingface.co/datasets/nicktitterton/atompile/tree/fixed-gears) at the first 16 common test installations. A label like `002/trained` is installation 2 of the unadjusted self-play winner. Use `original` for the best starting design, `rule` for the existing control and `trained_intact` for the self-play mounting with the original teeth restored. The same zero-based index identifies the installation in `test`, `refine` and `endurance` of the moving experiment. At rest we use both signs of the same load, retaining the shaft errors and tooth. The stationary field defines its own contact distances. Speed is undefined.
- `static_relaxed` starts from every force-only miss in [Static Load](https://huggingface.co/datasets/nicktitterton/atompile/tree/static-load). The `parent_split` and `parent_id` columns point back to the earlier trial. `test` covers the smaller networks in Rivals. `repair` covers the two-step repair policies. These cases were selected for a numerical failure. Do not use them to estimate a failure rate over deployments.
- The `fixed_relaxed` split contains all 11 fixed positions that missed only the free-force tolerance. For these positions `parent_edition` points to this release and the parent split is `fixed`. The original results are unchanged. The `continuations` table exists only for extra relaxations.

## Fields and units

The [stationary fields](https://github.com/NTitterton/atompile/blob/main/docs/static-load.md#inspect-the-forces-without-running-lammps) retain input and output atoms, their original bonds, constrained cores, initial and final coordinates in Å, and force components in eV/Å. Use the zero-based `split_site` to find the first output atom. Reshape each position or force array to three columns. Bond indices start at zero. The trial includes the signed torque in pN nm, the installed geometry, and individual failure checks. Keep any missing seat or contact exclusion in the denominator.

For an extra relaxation, `start` is the opening geometry of the parent, and `loaded` is the best position across both searches. Use the parent's `loaded` array for the coordinates at the restart. The six-column history retains its prefix, with columns for energy, angle, loaded potential, free force norm and two axial moments in pN nm. The extra rows begin at `prior_evaluations`. Absolute angles are in radians relative to the initial seat. `potential_drop_ev` is the decrease in the minimum of energy minus load times angle from the extra steps. `max_shift_a` measures the largest site displacement between the two minima. A small residual force alone cannot establish a stable equilibrium, a working transmission, or manufacturing feasibility.

Derived from Tom Moore’s [Diamond Machine Parts](https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3), `Diamondback Blocks/8T_gear.mmp` (SHA-256 `{{S8}}`) and `Diamondback Blocks/16T_gear_hex.mmp` (`{{H16}}`). The drawings include edited, hydrogen-capped parts. Preserve the [original notice](provenance/Diamond_Machine_Parts.LICENSE). [Catalog](provenance/catalog.json) · [Object list](provenance/objects.csv)
