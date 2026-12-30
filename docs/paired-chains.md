# Can the two-chain repair pass a second force model?

The lightest [Five Chains](five-chains.md#how-many-chains-were-necessary) repair finished just 0.087 millidegrees below the upper limit in AIREBO. That calculation used a follower with chains C and D. All five other ways of adding the same mass in two long chains failed. We selected CD after seeing that outcome.

Use the same six bodies under the [Force Choices settings](force-choices.md). This is a follow-up to that protocol. Preserve the original seven-body panel. Keep the measured AIREBO result for every one of the six pairs as a required control. Each AIREBO control must reproduce every original force, position and solver decision before we accept the comparison.

## Which result matters?

**CD must pass in both AIREBO and AIREBO-M.** All six repairs weigh 113,662.578 Da including the driver. For each repair, independently relax the drawing under each interaction, hold the rim together, and run two full cycles. The peak angle alone cannot decide success. Every signed load must deflect the gear by 20–40 millidegrees. Every release must return within the [original tolerances](compliance.md#the-design-brief). Preserve unresolved runs.

Separately compare three diagnostic settings. Disable the Lennard-Jones term alone, disable torsion alone and try the REBO parameterization. Keep these observations out of the primary comparison. This changes the physical approximation in one simulator. It does not establish practical stability or a real device's operating margin.

In the two primary models, take all pairs of repairs that reached resolved results in both. For each pair compare which one has the smaller peak deflection. Record ties and reversals. Smaller deflection can still miss the lower limit. Report the number passing under each interaction as well as all the individual results.

## Did the lightest repair survive the second test?

**We could not confirm it.** The CD repair passed again under AIREBO. Under AIREBO-M **all six** reached the 0.5° angle limit while relaxing the unloaded gear. The residual force and torque were too large to call these equilibria. There were **zero comparable pairs** for the planned ranking. A numerical stop here leaves the loaded deflection unknown.

The following peak magnitudes are in millidegrees under 1,000 pN nm in each direction. The second column of measurements is a diagnostic run with the explicit torsion term removed from AIREBO. All six initial relaxations converged in both columns.

| Chains | AIREBO | AIREBO without torsion |
| --- | ---: | ---: |
| AB | 42.549 | 40.946 |
| AC | 42.562 | 40.949 |
| AD | 40.103 | 40.872 |
| BC | 42.426 | 40.831 |
| BD | 42.392 | 40.812 |
| CD | 39.913 | 40.704 |

CD had the smallest peak in both columns. Its **0.087** millidegree margin in AIREBO became a **0.704** millidegree overshoot when we removed torsion. All four signed loads then bent CD too far. None of the six passed that diagnostic. With the Lennard-Jones term disabled, and separately under REBO, all six initial equilibria were again unresolved at the angle limit.

We repeated all [30 trials](../reports/paired-chains.json.gz) in a separate process on the same Spark. The six original controls reproduced the previous sequences. The [independent checks](../reports/paired-chains-audit.json) examined 270 saved states with 2,470,500 atom records. These include states from unresolved trials. The largest discrepancy in the torque derivative was 0.076 pN nm. [Read the outcomes](../reports/paired-chains.json), including which checks stopped each trial.

The [two-rim comparison](two-rims.md) tests a wider selection of previously passing bodies on both rim sizes.

## Repeat the measurements

Use the [force-field files and serial build](force-choices.md). Use a fresh state directory. At the planning and packing steps use `--record` for a new result before verification. The [script](../scripts/workshop/paired_chains.py) uses the original solver and checks every state's forces and a finite difference of energy. A second pass visits trials in reverse order. It must reproduce the entire load sequence, including failures.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
script=scripts/workshop/paired_chains.py
python "$script" plan --verify
plan=$(sha256sum reports/paired-chains-plan.json | cut -d' ' -f1)
set -- --plan "$plan" --library "$LIBRARY" --parameters "$PARAMETERS" \
  --root "$STATES" --workers 2
python "$script" measure "$@"
python "$script" repeat "$@"
python "$script" pack "$@" --verify
python "$script" check --plan "$plan"
```

The last command checks the released scores without a new force calculation. The [rules](../configs/paired-chains.json) and [assignment](../reports/paired-chains-plan.json) specify every drawing and parameter set.
