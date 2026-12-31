# How much force remains if the teeth can bend?

In the [launch comparison](start-angle.md), starting in the middle of the available gap helped a hollow gear turn both ways. Starting at its unloaded equilibrium put too much force on the shaft in half the attempts. Those simulations assumed rigid teeth. Here we hold the hubs at the angles where the rigid drive felt the largest reaction, take away the velocities and let the remaining atoms move to a nearby energy minimum.

**This tests a static hold.** A tooth can retreat or change its shape. The instant of maximum reaction in a moving flexible gear could be different. We keep the launch grades unchanged.

## Hold the two hubs at the same angles

The [protocol](../configs/peak-contacts.json) uses the six-carbon repair of Cut 34 (move 42) and the regular Ring 94. We know how both started in the earlier launch study. The choice of these bodies and settings precedes the flexible tests. All 16 positions on each drawing get forward and reverse starts, once at the unloaded equilibrium and once midway between the two loaded equilibria. That makes **128 peaks**. Retain failed starts too.

Take the earliest maximum of support force during the first 672 ps of the [continuous runs](angle-tolerance.md), using only the 1.25 fs step. Use the signed driver angle, its starting tooth and the absolute follower angle. For every peak, place **both** bodies at exactly those two angles. Verify the same inter-gear contact energy, force, holding torques and minimum normalized distance through a separate pair search. A different interior must not change the rigid force at a fixed pair of angles.

Two comparisons answer different questions.

1. For a given drawing, position and direction, compare the relaxed force at its own Unloaded peak with the force at its own Middle peak. These peaks can come at different times and angles. Take Unloaded minus Middle in nN, so a positive value favors Middle. Report move 42 first, then Ring 94. Also give the differences for the original rigid peaks.
2. At the very same angular pose, compare move 42 with Ring 94. Take the force on the lighter gear minus the force on the regular gear. Group these differences by the drawing that supplied the pose and its starting method. A negative value here means **less** force on the lighter gear.

Use a paired mean over the 32 position and direction combinations for each comparison. Report the signs, extrema and medians as well. If any member of a pair fails the numerical or geometric checks, leave the full comparison open and report what could be matched. The positions are related parts of the same wheels. We make no statistical extrapolation to other tooth surfaces.

## Let the non-hub sites relax

Fix all carbon sites within 10 Å of either shaft at the original coordinates of the posed drawing. This includes the 10 Å boundary. Leave every other site free. The shafts remain 81.5 Å apart with −5.75 Å axial offset. The motor, brake and temperature bath are absent.

The [solver](../src/nanollm/workshop/peak_contacts.py) uses the same LAMMPS AIREBO settings as [Loaded Mesh](loaded-mesh.md). There are no periodic copies. Use cutoff 3 with Lennard-Jones and torsion enabled. The spring graph scales the optimization coordinates. LAMMPS supplies the energies and forces. The variable that usually lets the output rotate stays at zero during every evaluation. The solver projects the gradient onto the remaining Cartesian displacements. Neither hub can turn. We calculate the holding torques from the physical forces.

Use the full norm of the mobile force vector for the stopping criterion. A pilot on the unthinned calibration gear stopped when its energy change became small, leaving 0.000698 eV/Å, above the pilot target of 0.0001. We used the [gradient refinement from Loaded Mesh](../src/nanollm/workshop/loaded_mesh.py) for the calibration and every scored pose. It has a stricter target of 0.000001 eV/Å.

## Check without the minimizer

- Sum the force over the entire follower after a fresh evaluation. Report the magnitude in nN. Check both hub reactions against this result and verify that the vector sum over the full pair is close to zero.
- Translate the whole follower in each Cartesian direction by ±0.0004 Å and ±0.0002 Å while holding the driver fixed. The negative energy gradient gives another estimate of the three components of force. Rotate each entire gear about its shaft at ±0.0001 and ±0.00005 radians to recover holding moments. Combine the two centered differences to cancel the leading quadratic error.
- Compare the contact force and torques to sums from a [separate neighbor search](../src/atompile/mesh_state.py) at both endpoints. Check original edges, extra neighbors, reactive distances between components and the closest separation relative to the corresponding pair diameter. Endpoint checks do not rule out intermediate close contacts. Extra pairs within a distance cutoff do not establish that new chemical bonds formed.
- Run all 256 minimizations a second time in reverse task order, starting from the original coordinates. Compare the complete summaries and require byte equality of the final coordinates and forces. Both traversals run on the same DGX Spark.

All cutoffs appear in the protocol. The [scorer](../src/atompile/peak_contacts.py) keeps numerical failures and geometry warnings with the affected positions.

## Calibration on a third drawing

For the [fixed-hub control](../reports/peak-control.json) we took the unthinned assembly with tooth mask 963 at 0.125 driver pitch from the [earlier rigid seat](loaded-mesh.md#does-the-calibration-agree). The pair has 15,792 atoms. It first had a rigid reaction of 0.217817 nN and reached 0.145919 nN after relaxation. The final mobile force norm was 0.0000009506 eV/Å. The force from energy differences agreed within 0.0000015 nN and the two holding moments within 0.00065 pN nm. The second run returned identical coordinates and force digests. We exclude this calibration from the peak comparison.

## Reproduce the contact check

Use the [native build and pinned LAMMPS setup](../AGENTS.md#checks). This also needs the shared library for the [loaded gear tests](loaded-mesh.md). Use a checkout with the reference CAD and the original [alignment inputs](angle-tolerance.md#reproduce-the-comparison). The [runner](../scripts/workshop/peak_contacts.py) uses `.local/build/force/liblammps.so` on Linux by default. Use `--library` for a matching local path. Keep `RUNS` on a volume with at least 12 GB free after writing the states.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
task=scripts/workshop/peak_contacts.py
peak_digest() { python -c 'from pathlib import Path; import sys; from atompile.fetch import digest; print(digest(Path(sys.argv[1])))' "$1"; }
python "$task" confirm
calibration=$(peak_digest reports/peak-control.json)
```

Once both the alignment report and the selected peak angles are available, use the following commands. Check their Git revision before taking local digests.

```sh
report=$(peak_digest reports/angle-tolerance.json)
python "$task" validate --calibration "$calibration" --report "$report"
plan=$(peak_digest reports/peak-contact-plan.json)
run_holds() {
  python "$task" "$@" --root "$RUNS" --report "$report" --calibration "$calibration" --plan "$plan"
}
run_holds measure --workers 4
run_holds repeat --workers 4
run_holds verify
run_holds check
```

In a checkout without those reports use `control` before `confirm`, `plan` before `validate` and `record` before `verify`. Each completed `states/NNN.bin` contains six little-endian binary64 values per atom, the three coordinates in Å followed by the force components in eV/Å. Use the order of the posed drawing, driver then follower. The final `check` only needs the compressed public summaries and original input drawings. Rechecking the force bytes requires the full run.
