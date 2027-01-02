# Can the five-edit wheel hold the load while its teeth flex?

Restoring site 4 gained two starts overall in the [screen for a simpler gear](restore-symmetry.md#which-changes-can-we-undo). The [direct motion test](five-edits.md) keeps the gears rigid. Here the shaft positions stay fixed and the atoms can relax. We ask whether this change preserves every loaded position where the original six-edit wheel worked, with less error in the input torque.

We chose the wheel after looking at the screen. The [protocol](../configs/loaded-edit.json) fixes the two comparisons before the new direct launches and before the flexible measurements. It uses one drawing at the orientation in the [Five Edits plan](../reports/five-edits-plan.json).

## Two signs at every angle

Repeat the [flexible finalist test](flexible-finals.md#compare-the-same-loaded-positions) at the same 32 angles with both signs of the 925 pN nm output load. The pair contains 13,880 atoms. Allow the output hub to turn through its original permitted range. Start each minimization from the corresponding rigid seat. Use the same LAMMPS AIREBO library, hub constraints, limits and independent torque checks.

Rebuild the seats in reverse order. Require a second process to reproduce each measurement, including the coordinates and forces when the solve returns them. Check those forces twice against [moments from energy differences](loaded-mesh.md#an-independent-check). Keep the failures and unresolved cases in the totals.

## What qualifies?

1. Keep all usable signed positions of the six-edit gear. The parent must have usable positions under both positive and negative loads.
2. On exactly those shared positions, reduce the root mean square error in the relaxed input torque relative to the signed target of 462.5 pN nm. Use the unrounded numbers.
3. Apply the same test to Uniform as a secondary comparison. Also show the rigid and relaxed errors by load direction and the results after excluding extra carbon neighbors.

The parent had 29 usable positions and Uniform had 32 in the [earlier test](flexible-finals.md#could-the-flexible-model-hold-the-same-poses). We will report full coverage separately. All usable positions in that earlier test had extra carbon neighbors within the outer cutoff. That stricter comparison may have no shared measurements. A stationary pose cannot establish that the gear will start or keep moving.

## How to reproduce it

Use the calibrated [flexible finalist environment](flexible-finals.md#reproduce-the-calculation) with the same shared library and potential. The [runner](../src/nanollm/workshop/loaded_edit.py) reconstructs the earlier report before reusing its controls. It looks up the five-edit wheel in the motion plan and checks the driver and follower atom identities and masses. The [comparison](../src/atompile/loaded_edit.py) pairs records by angle and sign, preserving the original classifications.

For a fresh seat plan, run `plan` once before `review`. Choose a new `WORK` directory and set `LIB` to the calibrated `liblammps.so`. To save new results, insert `pack` immediately before `verify` in this loop with unused report paths.

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
tool=scripts/workshop/loaded_edit.py
python "$tool" review
plan=$(sha256sum reports/loaded-edit-plan.json | cut -d' ' -f1)
for stage in measure repeat audit recheck verify
do
    python "$tool" "$stage" --library "$LIB" --root "$WORK" --plan "$plan" || exit 1
done
```

To check a recorded comparison without running LAMMPS, use the same contact kernels to rebuild the seats and read the recorded solves and checks.

```sh
python "$tool" check --plan "$plan"
```

## Initial poses

The [recorded plan](../reports/loaded-edit-plan.json) matched when the solver rebuilt the rigid seats in reverse. It matched the earlier records for all 128 signed control positions. All 64 requests for the five-edit wheel found a rigid seat and can proceed to relaxation. An independent count recovered the 29 and 32 usable positions on the original controls, including 19 unresolved requests on each. Neither control had a usable pose free of extra carbon neighbors.

Use `fc96fc80c507c843a7d39e7d44e919dc83bb8cb7cbc6106f49d50d616ac9beaa` for the initial plan digest.
