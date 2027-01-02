# Why do close carbon pairs appear on every usable gear?

The strict check in [Flexible Finals](flexible-finals.md#could-the-flexible-model-hold-the-same-poses) dropped every usable pose, including every usable one on the reference. It asks whether two carbon atoms on the **same** wheel sit less than 2 Å apart despite having no edge between them in the original drawing. The test counts pairs already present at the start and pairs seen at the end. It cannot tell us how a pair got there.

The seven starting drawings and published counts were available when we planned this [follow-up](../configs/close-carbons.json). All seven drawings had zero extra C–C pairs. Every available endpoint had six to nine, all on the large gear. In the first new state, two atoms just inside the cutoff shared two carbon neighbors. Those four atoms form a cycle in the drawing with the close pair on a diagonal.

## Does the gear have to touch its partner?

Take each rotor out of the assembly. Leave its central carbon atoms fixed within 10 Å of the shaft. Relax everything else with zero applied torque, using the same LAMMPS build, AIREBO potential and open boundaries. Repeat in the opposite order. Check each energy and set of forces in a fresh instance of the engine. Report residual forces and retain any failed checks.

Compare pairs in three configurations on each rotor. Use the unrotated drawing, the isolated relaxed rotor and the recorded endpoint at each signed load. Rigidly seating a drawing preserves all its internal distances. Index sites from zero within the original rotor. Remove the listed edges in either order. For each close pair report the original distance, the isolated distance and the carbon sites directly bonded to both in the drawing. Record any central anchors. Compare exact site identities within a drawing, keeping the two rotors separate.

Use all 384 requests in [Held Shapes](held-shapes.md), including the two without atom arrays and the 127 historical endpoints in [Loaded Mesh](loaded-mesh.md). Count the signed requests with any close pair at each of six strict distance cutoffs. Keep failed and unresolved requests separate from usable ones.

A pair present on the isolated gear can arise without a mating tooth or an external load in this simulation. A pair seen only at the loaded endpoint does not isolate the cause. Contact, torque, rotation of the hub and the numerical path to a stationary point can all differ. These are comparisons of stationary configurations. We retain the original torque and geometry verdicts throughout.

## Reproduce the comparison

Use the public [Held Shapes](held-shapes.md) and [Loaded Mesh](loaded-mesh.md#read-an-atomic-state) downloads. The [reader](../src/atompile/close_carbons.py) matches historical requests by their original IDs. It checks the ordering of the atoms, bonds and central clamps on all three shared drawings, then checks each position and force array against its own recorded digest. The check uses one atom array at a time.

```sh
python scripts/download_experiments.py held-shapes
python scripts/download_experiments.py loaded-mesh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/workshop/close_carbons.py check
```

To reproduce the seven new controls from the starting coordinates, use the [pinned LAMMPS build](bevel-flex.md#reproduce-the-comparison) on the same platform. Replace the library path if needed. Use an empty run directory for a fresh solve. The [runner](../src/nanollm/workshop/close_carbons.py) stores the full positions and forces in drawing order, even though the engine receives the central atoms first. The group labels in that input determine the ordering. All atoms interact within one rotor.

```sh
for stage in measure repeat verify
do
    python scripts/workshop/close_carbons.py "$stage" \
        --root runs/check-isolated --library .local/build/force/liblammps.so
done
```

The optimizer works at zero applied load. Use the existing two-stage [free rim solve](../src/nanollm/workshop/sector_forces.py), the metric from [Loaded Mesh](../src/nanollm/workshop/loaded_mesh.py) and a final target of 10⁻⁶ eV/Å for the norm over all free components. The metric scales the optimizer's steps. Only AIREBO contributes energy. The repeated measurement checks reproducibility on the same hardware.
