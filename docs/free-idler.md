# A 4:1 drive with a middle gear

Can an eight-tooth input drive the 32-tooth output through a 16-tooth gear? Splitting the ratio between two meshes changes the tooth shape at each contact. It also adds another way to lose engagement. This is a mechanical design study on rigid hydrocarbon parts. The output turns in the **same direction** as the input. The [direct 4:1 drive](four-to-one.md) turns the other way. A requirement for a specific direction would rule out one of the two arrangements.

## How the shafts move

Use one physical S16 idler. Its two neighbors interact with the same sites. [Assemble the rotors](../src/nanollm/transmission/free_idler.py) in a line at the chosen center distances. Prove that the outer gears and the optional flywheel are beyond interaction range. The input and middle axes are fixed in space. The output can slide toward or away from the middle on a spring and damper. Only this support translates. The initial axial offsets are fixed.

- Start with a load of 1,620 pN nm at the target output speed of one tooth in 150 ps. Set the viscous brake from this operating point. Apply constant torque at the input equal to one fourth of the specified load times a gain up to 1.5. All three angular speeds are free after initialization. The [integrator](../src/nanollm/transmission/free_idler.c) sums the two torques on the middle gear. This gear has one moment of inertia.
- Seat the middle and output angles together at the starting input angle. Unless starting from rest, apply the initial brake torque during seating and initialize at target speeds. Start the slide at rest with the spring relaxed. Use 100 N/m and a damping ratio of 0.3 by default. Include the passive wheel in the input inertia and charge net drawdown of stored energy in addition to positive motor work. Include kinetic, contact and spring energy in the balance.
- Require the final angular travel of both driven gears to be within 5% of ideal relative to the actual input travel. Check 80–120% of target output speed over the whole window and 90–110% during the second half. Bound the error by 0.30 tooth at each mesh and also **end to end**. If the two signed mesh errors are `u` and `v`, the latter error is `v − u`.
- Limit the support reaction to 8 nN on **each** shaft. Count the vector sum of the two reactions on the middle shaft. At the output use the support force in the sliding direction and the two constrained components of contact force. Require a minimum separation of 0.68 times the pair length scale on both meshes and relative energy imbalance no greater than 0.5%. Assign zero credit to failures.

One nominal turn means a 4.8 ns window of 32 target pitches. A pass can involve slightly less or more than one actual revolution. These are simulations with ideal shafts. The calculations omit deformation, bearing friction, temperature fluctuations and chemistry.

## What the short runs missed

The following runs informed the search. They reuse the nominal start, a 10 fs integration step, 6 and 4 Å axial offsets, and clock indices 0 and 3. The first six used edits (60, 60, 57) and distances of 79.75 and 140.7 Å. At gains 1.0 and 1.2, each combination of no wheel, S16 or S32 failed an eight-pitch window. The two mesh errors at seating were +0.257 and −0.120 tooth, so tracking had already failed before any motion.

Of twelve further four-pitch runs varying cuts, spacing and gain, one passed. It used uncut rotors, the S32 wheel and gain 1.1. Its three-shaft peak was 7.606 nN and the load received 94.16% of input cost. Extending the run and testing two nearby choices gave these results.

| Distances, Å | Gain | Mean speed / target | Late speed / target | Peak, nN | Closest pair / scale | Failed checks |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 79.75 and 140.70 | 1.1 | 0.768 | 0.707 | 8.275 | 0.687 | Speed, late speed, support |
| 80.25 and 141.20 | 1.3 | 0.908 | 0.889 | 8.326 | 0.677 | Late speed, support, clearance |
| 80.00 and 140.95 | 1.2 | 0.812 | 0.736 | 7.288 | 0.686 | Late speed |

Run any of the three cases from the [rotor download](../RELEASE.md#download-selected-tables) after [building the kernels](../AGENTS.md#checks).

```sh
python scripts/download_tables.py --rotors
PYTHONPATH=src:scripts python - <<'PY'
from pathlib import Path

import idler_fields as fields
from nanollm.transmission import free_idler as drive

parts = fields.Stock(Path("artifacts/tables/atompile"))
layout = drive.Layout((0, 0, 0), (79.75, 140.7))
machine = parts.machine(layout, drive.Start())
for pitches in (4, 32):
    result, _ = drive.run(machine, gain=1.1, dt=0.01, pitches=pitches)
    print(pitches, result["failures"], result["credit"])
PY
```

## Screening two contacts together

[Hold the idler](../scripts/idler_fields.py) at each of 256 angles over the full nominal turn. Measure each mesh at 29 offsets from −0.35 to +0.35 tooth. There are four choices for S8 and S16, two for S32, five spacings and three axial offsets per link. Exactly **360** contact grids cover 7,200 layouts because every combination must use the same middle gear.

At a fixed idler angle the input and output can be considered separately. For a signed load `L`, let `W` be its work over one ideal output pitch. At unit gain, minimize `E₁ − W u` and `E₂ + W v` over the two phase offsets. Use the torques to [bracket and refine](../scripts/idler_equilibrium.py) a local minimum, choosing the crossing with the lowest valid endpoint. A sampled endpoint qualifies if its potential is below 40 eV and its clearance at least 0.62. Record missing crossings. Repeat at +1,620, +1,944 and −1,620 pN nm.

The middle gear is held in this calculation and the support does not translate. The method can jump between local minima. It measures geometric variation and the torque needed to hold a pose. Only a free-motion trial can measure delivery and sustained tracking.

```sh
python scripts/idler_fields.py
python scripts/idler_equilibrium.py
```

### How to choose a layout before integration

The [screen](../scripts/idler_screen.py) estimates two numbers for each layout and signed load. Keep only layouts with all three complete sweeps. These heuristics use the same length and force scales as the motion checks.

1. Take the maximum of the peak phase error divided by 0.30, peak force in nN divided by 8, `(0.80 − minimum clearance) / 0.12` and the maximum absolute residual slope divided by 0.10 eV per tooth. Call this value `R`.
2. Average the largest phase jump between adjacent samples divided by 0.20 tooth, the range of tilted energy divided by the absolute brake work per pitch, and the RMS holding torque relative to the ideal torque at the middle shaft. Call this value `V`. Include the last-to-first jump. Use both meshes and end-to-end tracking for the phase measures.

Keep **three distinct layouts for each middle cut**. First minimize `R + 0.4 V` under ordinary load. Then minimize the same expression with the worst `R` and worst `V` over the three loads. Finally minimize `V + 2 max(0, R − 0.85)` with those worst values. Prefer smaller field numbers after rounding the cost to ten decimal places. “Reverse” here means a constant negative static load. The eventual reverse motion starts from rest, where its viscous brake torque is initially zero.

### What did the static screen reject?

[All 21,600 sweeps](../reports/idler-screen.csv.gz) cover 5,529,600 combinations of layout, load and angle. At 37,626 of these combinations at least one contact lacked an eligible equilibrium. The [12 selections](../reports/idler-screen.json) can be recovered using `python scripts/idler_screen.py --verify` without the original contact grids.

| Middle cut | Layouts | Complete sweeps on all loads | Over phase limit | Over force limit | Too close | Within all static limits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1,800 | 1,200 | 698 | 120 | 0 | 436 |
| 28 | 1,800 | 1,740 | 1,310 | 22 | 0 | 430 |
| 59 | 1,800 | 1,254 | 1,024 | 171 | 114 | 173 |
| 60 | 1,800 | 1,372 | 1,372 | 0 | 0 | 0 |
| Total | 7,200 | 5,566 | 4,404 | 313 | 114 | 1,039 |

Count violations only among complete layouts. A layout can violate several limits. None exceeded the residual limit. Phase error alone ruled out every complete layout with middle cut 60. The selection rules still put three of these into motion trials, preserving an opportunity to see whether holding the middle gear fixed made the phase test too severe. All nine other selected layouts met the static limits.

### Prospective test

Freeze [the comparison](../configs/free-idler.json) before ranking the static layouts. Compare those 12 choices with the uncut design that passed four pitches. Give each a chance to use a fixed motor gain of 1.1, 1.2, 1.3, 1.4 or 1.5. Use 32 target pitches, a 100 N/m output spring, a damping ratio of 0.3 and the S32 wheel throughout.

- At 10 fs, keep one choice per middle cut and one gain for the uncut control on the familiar nominal start. Give priority to successful designs and greater delivery. In the event of universal failure within a group, prefer fewer failed requirements, then greater output travel up to the target. Prefer lower gain on a tie, then menu order.
- Compare the four candidates on the same 16 installations at 10 fs. Select by mean load delivery with failures counted as zero, then pass count and the nominal result. Evaluate the fixed control on those installations too.
- Use a separate seed for the 32 final installations. Half run at ordinary load, a quarter at 1,944 pN nm with 120 ps per pitch and a quarter at −1,620 pN nm from rest. Balance each command across the four odd input teeth. Vary the two center distances independently by up to 0.25 Å and the two axial offsets independently by up to 0.9 Å. Use a common contact scale within 1% of nominal. Share each installation across the two arms.
- Report the mean paired change in delivery with failures at 5 fs and the 5th to 95th percentile range from 8,192 paired resamples within command and start tooth. Repeat at 2.5 fs. With two examples in each overload or reverse stratum the interval has limited resolution.

Run the prospective comparison after computing the contact grids. Each simulation rechecks the initial and final contacts and all three support peak samples with a separate full contact calculation. The auditor can use those samples to recompute peak reactions, travel, work and the denominator of delivery.

```sh
python scripts/idler_screen.py
python scripts/idler_screen.py --verify
python scripts/idler_turns.py nominal --workers 2
python scripts/idler_turns.py validation --workers 2
python scripts/idler_turns.py test --workers 2
```

There are 65 nominal runs, 80 validation runs and 128 test runs. A run that fails during initial seating still counts. Each stage retains the preceding measurement digests and rejects changes in plan, proposals, trial order or compiled kernels.

To summarize a complete experiment and check it again, run

```sh
python scripts/idler_results.py --contacts
python scripts/idler_results.py --verify
```

Use `--through nominal --out runs/idler-summary` for an interim report. The analysis checks each installation against its seed and the earlier decisions, reconstructs the energy changes from initial and final states and recalculates support reactions at the three peak samples. It also checks the midpoint-based speed test, final ratios, recorded extremes and credited delivery. The archive contains the endpoints, peak samples and summary measurements. Verifying that no other time has a larger peak requires re-integration. The optional `--contacts` flag reads the CAD parts and recomputes both mesh contacts at each saved pose.

## What passed a full output turn?

Three of 65 nominal trials passed. Two used layout 6 and one used layout 7. In validation layout 6 at gain 1.2 passed 6 of 16 starts and delivered 35.23% including failures. Layout 7 at gain 1.3 passed 5 and delivered 29.68%. The other three finalists, including the intact control, failed every start. We took layout 6 to the [paired test](../reports/free-idler.json).

| Specification | Intact control | Selected layout |
| --- | ---: | ---: |
| Input, idler, output cut indices | 0, 0, 0 | 0, 28, 57 |
| Nominal axis distances in Å | 79.75, 140.7 | 79.0, 140.2 |
| Axial offsets in Å | 6, 4 | 6, 7 |
| Motor gain | 1.5 | 1.2 |
| Total atoms with the passive disk | 143,596 | 142,476 |

The [273 runs](../reports/free-idler.csv) cover 242,784,000 integration steps. On the 32 new installations, the **intact control failed every test** at both step sizes. The middle shaft alone exceeded 8 nN each time. The selected layout exceeded this limit on 13 starts at each step size. Its other frequent problem was speed in the second half of the run. In 17 trials at 5 fs and 16 at 2.5 fs, this speed fell outside the permitted 90–110% range. A trial can fail several checks.

| Selected design | 5 fs | 2.5 fs |
| --- | ---: | ---: |
| Ordinary passes | 6/16 | 4/16 |
| Faster overload passes | 0/8 | 0/8 |
| Cold reverse passes | 3/8 | 2/8 |
| All passes | 9/32 | 6/32 |
| Mean delivery including failures | 26.61% | 17.76% |
| Paired gain over control, 5th–95th percentile | +17.61 to +35.63 points | +8.86 to +26.70 points |
| Delivery on the selected layout's successes | 94.61% | 94.74% |

**Only four installations passed at both step sizes.** On those same four starts mean delivery was 95.10% and 95.08%. Seven more passed at one step size only. Four classifications changed with the peak support reading and three with the speed check. For example, case 7 drew 6.10 nN at 5 fs and 8.41 nN at 2.5 fs. Its measured work fraction changed by less than 0.2 percentage point. Energy agreement alone does not establish convergence of the contact peaks.

The gain combines different tooth edits, mounting positions and motor settings. There are no common successes on which to estimate a gain in mechanical efficiency over the control. The [compressed archive](../reports/free-idler-runs.json.gz) was checked on two computers, including all stored contact samples. This replay checks the calculation from the saved states. Both sets of trajectories came from the same computer.

```sh
python scripts/download_tables.py --rotors
python scripts/idler_results.py --verify --contacts --snapshot artifacts/tables/atompile
```

## Is the gain stable under further refinement?

The [next protocol](../configs/idler-refinement.json) responds to the seven classifications that changed. Keep both layouts, both gains and **all** the same paired installations, including the 21 that failed with both designs at both time steps.

- At **1.25 fs** repeat all 64 one-turn measurements. Recompute the controlled difference and its paired interval. Identify changes across each neighboring pair of resolutions, counts of passes at all three resolutions, and sensitivity of peak support, speed and work. Keep the original 5 fs result as the primary comparison.
- At **2.5 fs**, continue the selected design to 96 pitches on each of the 32 starts. Check the saved one-turn statistics against the first third of each new trajectory. Compute total energy and angular travel from the original launch and assess speed during the last half of the whole window. A speed failure can disappear over a longer observation window. Excess force in the first third rules out the whole run. The intact control already exceeded the support limit at every installation, so extend only the selected layout.
- These are follow-up measurements on the same sample. No new fitting, changes to the limits or pooling of repeated measurements as independent evidence.

The [continuation script](../scripts/idler_refine.py) requires the original numerical build to claim a continuation of these trajectories. It recomputes the first 32 pitches and compares the full measurement record with the previous one, including every peak and the endpoint. Rechecking the archive and individual contacts works across machines. Use the partial download for these checks or omit `--snapshot` to use the full copy.

```sh
python scripts/idler_refine.py fine --workers 2 --snapshot artifacts/tables/atompile
python scripts/idler_refine.py duration --workers 2 --snapshot artifacts/tables/atompile
python scripts/idler_refine.py fine --verify
python scripts/idler_refine.py duration --verify
python scripts/idler_stability.py --contacts --snapshot artifacts/tables/atompile
python scripts/idler_stability.py --verify
```

## Which results held up?

**Only installation 19 passed all four checks.** The [refinement archive](../reports/idler-refinement.json) covers 96 additional trials and 405,544,398 steps. Both computers independently recovered the recorded contact forces and grades. Read the [per-launch measurements](../reports/idler-refinement.csv) together with the [first two resolutions](../reports/free-idler.csv). Every column below uses the same 32 installations of layout 6.

| Measurement | One turn at 5 fs | One turn at 2.5 fs | One turn at 1.25 fs | Three turns at 2.5 fs |
| --- | ---: | ---: | ---: | ---: |
| Ordinary passes | 6/16 | 4/16 | 9/16 | 6/16 |
| Overload passes | 0/8 | 0/8 | 1/8 | 0/8 |
| Reverse passes | 3/8 | 2/8 | 0/8 | 0/8 |
| Total passes | 9/32 | 6/32 | 10/32 | 6/32 |
| Credited delivery | 26.61% | 17.76% | 30.09% | 18.08% |

The control again exceeded the support limit on all 32 trials at 1.25 fs. The selected layout's mean gain at this step was 30.09 percentage points, with a paired 5th–95th percentile interval from +21.05 to +39.11. The original 5 fs comparison remains primary. These repeated measurements quantify numerical sensitivity within the original sample.

**Resolution.** Cases 6, 16 and 19 passed at all three time steps. Thirteen others passed at some resolutions and sixteen failed at all three. Halving the step from 2.5 to 1.25 fs changed eight verdicts, five at the support limit and three at the late speed check. The mean absolute change in peak reaction was 1.14 nN. On the four common successes, mean work fraction changed by just −0.05 percentage point. The work fraction on successful starts was more stable than the identity of those starts.

**Duration.** All 32 long runs reproduced the original first-turn statistics. Both durations gave six passes at 2.5 fs. Five gains and five losses left just one common success. Changes involved late speed in seven cases and support in three. The longer speed window can favor an initially slow drive. The peak force criterion includes the entire trajectory.

Case 19 was an ordinary forward launch at 1,620 pN nm, 150 ps per pitch and starting tooth 7. It made 2.794 of three requested output turns with a 7.12 nN peak support reaction. This pass is within the declared travel tolerance. It provides little evidence for reliability on new installations.
