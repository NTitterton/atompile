# Can one more unit of torque make a gear fail?

The [sharing calculation](shared-load.md#can-any-distribution-satisfy-the-brief) predicts that at **409 pN nm** the reinforced gear should bend by just under 40 millidegrees. At **410 pN nm** it should bend by just over. That calculation assumes small motions add linearly. A difference of a few hundredths of a millidegree can now change the answer.

Test all three original designs, including the parent before five chains were restored. Keep the contact assignment chosen using separate pushes at 500 pN nm. The four active sectors are 1, 2, 5 and 6. The precise fractions differ from gear to gear. The [recorded shares](../reports/shared-load-plan.json) use integer billionths. We verified they give the same predicted crossing as the [exact solution](../reports/shared-load-bounds.json). Rounding leaves less than 0.00001 pN of net force even at 1,000 pN nm on the original drawings.

| Follower | Predicted upper limit, pN nm | Settings to test, pN nm |
| --- | ---: | --- |
| Parent | 388 | 387, 388, 389, 390 |
| Reinforced | 409 | 408, 409, 410, 411 |
| Earlier lightweight | 458 | 457, 458, 459, 460 |

## What would confirm a crossing?

Apply **both signs** of every load. Use a fresh copy of that gear’s original unloaded equilibrium for each push. Apply the combined tangential forces, relax the atoms and record their displacement along those forces. Remove the external forces and relax again, preserving the identity of every site. The experiment uses the original serial AIREBO engine at zero temperature with the carbon hub fixed and the rim free. The nominal moment applies to the original drawing. We also measure the moment after relaxation.

The [prespecified test](../configs/rim-thresholds.json) has two requirements for each gear.

1. At the predicted upper load, both signs must satisfy the 20–40 millidegree range and [return requirements](rim-arcs.md#what-constitutes-a-local-pass).
2. At one unit higher, at least one direction must exceed 40 millidegrees. Both directions must still pass all convergence, structure and recovery checks. A numerical stop or a gear that fails to recover cannot confirm this prediction.

Keep the two neighboring loads as diagnostics. Report every passing setting even if the list has a gap. A brief test near one crossing establishes neither a maximum over every possible contact layout nor the torque the gear could deliver while turning.

## Reproduce the comparison

Use the [original sector states](rim-arcs.md#repeat-on-a-compatible-build) for `STATES`, including both independent passes. Set `LIBRARY` to the pinned serial shared library and `TRIALS` to a new directory. Each pass re-evaluates the energy and forces of the unloaded pose for each drawing before testing the individual loads. The independent repeat reverses the order of the drawings, load sizes and signs. Packing compares the exact coordinates and forces as well as the scalar results.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python scripts/workshop/rim_bounds.py --verify
job=scripts/workshop/rim_thresholds.py
for phase in measure repeat
do
  python "$job" "$phase" --root "$TRIALS" --starts "$STATES" --library "$LIBRARY" --workers 2
done
python "$job" pack --root "$TRIALS" --verify
python "$job" check
```

Use `pack --record` for fresh report destinations. To score the released observations without a simulator, run the final command.
