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

## Which signs actually passed?

At **409 pN nm** the estimate was 39.99958 millidegrees. The positive push gave **40.00143**, the negative push **39.99931**. That is a fail and a pass at the same nominal load. All three numbers round to 40.00. A score computed from the displayed two-decimal values would get this case wrong.

[Try the same test](../examples/assembly/sharing.html) on the reinforced gear. Press **Test balanced sharing at 409 pN nm**. Then reduce the load to 408. Both signs passed at that setting. The moment after relaxation at +409 was +405.577 pN nm and at −409 it was −405.515 pN nm. The limits below refer to the nominal settings on the original drawing.

| Design | Highest passing setting tested, pN nm | Peak there, mdeg | Next setting, pN nm | Peak there, mdeg | Predicted limit confirmed |
| --- | ---: | ---: | ---: | ---: | --- |
| Parent | 388 | 39.95930 | 389 | 40.06230 | Yes |
| Reinforced | 408 | 39.90364 | 409 | 40.00143 | No |
| Earlier lightweight | 458 | 39.96738 | 459 | 40.05473 | Yes |

The [full measurements](../reports/rim-thresholds.json) include every sign and both neighbors. The [scalar records](../reports/rim-thresholds.json.gz) contain the contact, force and release checks. All 24 pushes converged and returned. Eleven signed pushes were in band, making five settings with both signs in band. The largest absolute error of the displacement prediction was 0.00608 millidegrees or less. Both traversals reproduced every endpoint on the Spark.

For a benchmark, compare the unrounded results with the band and report the distance to the boundary. [Tightening the force tolerance](torque-precision.md#does-the-split-survive) a thousandfold preserved the split, including when we started again from the refined unloaded gear. A solver repeat on the same machine can reproduce a miss this small without establishing the physical precision of the force model. For an operating interval, test every required setting and report the smallest margin.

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
