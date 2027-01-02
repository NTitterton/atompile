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
