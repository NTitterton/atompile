# How much torque at the same mass?

Take four gear pairs. Each weighs **121,998.151 Da**, just under a budget of 122,000 Da. The original [Four Cuts](four-cuts.md#did-any-nominated-wheel-qualify) test at 1,070 pN nm left all four short of eight passes. If we reduce the applied torque, which wheel works first?

We ask for the **largest tested torque** where every one of eight static load and release tests passes. We keep all successful and failed levels in the results. This experiment measures local bending under force. A motor turning a brake poses a [different question](common-drive.md).

## Four drawings and one extra starting shape

| Name | Carbon paths removed | Who nominated it? |
| --- | --- | --- |
| Shared | 9, 10, 15, 19 | GPT-OSS-120B after self-play, supervised learning, uniform and prior controls |
| Spring | 4, 10, 13, 15 | Spring search |
| Loss | 4, 10, 15, 16 | Prior with unrounded loss |
| Original | 4, 7, 14, 15 | Unmodified GPT-OSS-120B |

The [primary comparison](../configs/tested-torque.json) asks whether Shared passes at a higher level than Spring. A passing level beats no passes. Record a tie when both have the same highest pass or neither has any. Several policies chose Shared, so a win for that drawing would tell us little about the effect of training.

We also retest Original starting from its [second resting shape](second-rest.md), called Shifted here. A previous trial loaded the wheel on the positive 2–6 axis. It failed the recovery test. Use the exact atomic positions and forces after that release. Starting there can change the twist and where the wheel returns. Keep this comparison separate from the four original drawings. It costs a prior loading cycle to reach this state.

## What counts?

1. Begin from the same designated equilibrium for every attempt. Fix the hub and apply torque to two opposing rim sectors. Test four diameters and both signs.
2. Start with **535 pN nm**. Then increase the magnitude to one of **1,000, 1,040, 1,045, 1,050, 1,055, 1,060, 1,065 or 1,070 pN nm** with the same sign. The earlier peak twists informed the range. The grid includes the original nominal 1,000 and the finer five-unit increments near the limit.
3. At each of the two loads require a resolved equilibrium and no damage. At the final load require a twist in the load direction of 20 through 40 millidegrees inclusive, relative to the starting shape. Release directly to zero. Check every atom and the total energy against the original state for this attempt. Allow at most 0.01 Å of displacement and 0.00001 eV of energy change.
4. A stopped, damaged or unresolved attempt gets no pass. Run every scheduled level regardless of earlier results. We make no claim about torques between grid points.

There are **320 paths** per traversal. The [scorer](../src/atompile/tested_torque.py) checks for missing and repeated signs. Each of the 40 signed starts must agree at 535 across every final load. All 24 familiar two-step paths at 1,070 must match their full records from [Load Steps](load-steps.md) and [Second Rest](second-rest.md). These shared controls are counted once. The second traversal reverses trial and sign order on the same Spark.

## Reproduce the comparison

Use the [pinned potential and LAMMPS setup](bevel-flex.md#reproduce-the-comparison) from Four Cuts. The [runner](../scripts/workshop/tested_torque.py) reads the original drawings and both earlier force archives. Set `LIBRARY` to the shared library. Run `inputs` to regrade the 24 historical paths without integrating new ones.

```sh
trial=scripts/workshop/tested_torque.py
python "$trial" inputs
for phase in measure repeat record verify
do
    python "$trial" "$phase" --root runs/tested-torque --workers 4 --library "$LIBRARY"
done
python "$trial" check
```

Use a fresh run directory and a working copy without either new result file to record the experiment. Keep all historical inputs. Once the reports are available, `check` regrades their recorded forces and compares the summary bytes. It needs no new simulation.

## Check against the earlier paths

The new reader reproduced all 24 signed grades on the historical two-step paths. For a separate test we reran the positive 2–6 path at 1,070 on Shared and Shifted on the Spark. All recorded values matched the earlier simulations. These controls do not tell us how either shape behaves at the seven lower loads. We will record the [players’ torque choices](torque-bids.md) before starting any of those trials.
