# Can the lightest compliant gear drive the load?

The [static comparison](service-loads.md#which-design-worked-across-loads) measured a 2.11% mass advantage for nine irregular openings at 1,070 pN nm. That drawing can spring back after a push. Can it start a transmission from rest, run in either direction and stay within the energy budget?

The [rules](../configs/service-motion.json) fix all twelve drawings and both scores before the launches. These are familiar cases. Our primary comparison uses the lightest passing pair from each method at the middle setting.

| Role | Body | Pair mass (Da) | Static passes at 1,070 |
| --- | --- | ---: | ---: |
| Irregular winner | 92% free | 125,077.509 | 8/8 |
| Regular winner | 94% repeated | 127,773.596 | 8/8 |
| Solid control | Shims | 136,335.168 | 8/8 |

## Two different tests of one drawing

1. **Bend and return.** Keep the original [eight signed tests](service-loads.md#count-the-outcomes) at 1,070 pN nm. The isolated follower must twist 20–40 millidegrees and recover on every test. No credit here for the later [settling pulse](prepared-gears.md).
2. **Drive a brake.** Use the original drawing of the complete S8–H16 pair. Fit a viscous brake that resists with 1,070 pN nm at one output turn per 672 ps. Measure the [mean torque](brake.md#recovering-torque-from-stored-results) actually delivered. The brake load varies with speed.

The tests share the design and a nominal torque. The forces, supports and starting coordinates differ. The motion solver keeps each rotor rigid. All twelve use the same teeth, including profile 963 on the follower. At this spacing the changing interior stays out of contact with the other gear. The polar moment of inertia can change. These runs cannot tell us how a flexing tooth will mesh.

## Give each design the same starts

Use the [Five Loads](five-loads.md#which-starts-must-pass) fixture at 81.5 Å between axes, −5.75 Å axial shift, zero installation errors and nominal contact width. Cover all 16 starting tooth pairs by indexing each driver tooth twice, eight follower teeth apart. Start from rest and in motion, forward and backward. Apply each of two drives.

| Motor | Input | Required starts |
| --- | --- | ---: |
| Prescribed speed | 42 ps per pitch for 16 pitches plus a 21 ps ramp from rest | 64 |
| Steady torque | Signed 535 pN nm for 672 ps | 64 |
| Both | Same drawing for both drives | 128 |

Every start must pass the [existing motion and safety checks](two-drives.md#what-counts-as-a-win), including the 8 nN support limit. Supply is positive motor work plus any net decrease in stored mechanical energy. The limit is 80 eV per launch. Require agreement on success at both 5 fs and 1.25 fs. Repeat all 3,072 integrations from scratch in reverse order within each block. Count the same physical launch just once.

## What counts as a win?

Compare **starts passing at both steps** for the two mass winners. Keep individual gains, losses and ties. Compare the same five mass caps across both methods and each winner against the solid control. Show torque, brake work and supply on common successes. Separately average the lower of the two step scores over all requested starts with zero for every missed start.

For each motor and both together, find the lightest drawing passing both the eight static cases and every required launch. At each mass cap find the highest guaranteed mean torque, taking the minimum over starts and both steps. A lighter drawing counts at every cap it fits. Leave the result empty if no entry qualifies. Keep both calibration controls outside the competition. A guarantee here only covers this finite set of starts and integration steps.

## Which designs started?

**Free 92 and Ring 94 passed exactly the same 112 of 128 starts.** The irregular Free 92 kept the 2.11% mass advantage it had in the [static test](service-loads.md#which-design-worked-across-loads). Both gears passed all 64 launches at prescribed speed. Neither could reliably start from rest with the torque drive.

| Starts at 1,070 pN nm | Free 92 | Ring 94 | Solid control |
| --- | ---: | ---: | ---: |
| Prescribed speed, all | 64/64 | 64/64 | 64/64 |
| Steady torque, already moving | 32/32 | 32/32 | 31/32 |
| Steady torque, forward from rest | 11/16 | 11/16 | 11/16 |
| Steady torque, reverse from rest | 5/16 | 5/16 | 5/16 |

In both lighter gears all 16 misses exceeded the 8 nN support limit. Eleven also came too close at the contact. The same starts missed at both step sizes. Both gears gained one reverse start from motion over the solid control at position 13 and lost none. The control has a solid interior and the same profile 963 teeth.

On the 112 shared passes Free 92 delivered slightly less torque, averaging **1,025.62 versus 1,026.94 pN nm** using the lower measurement for each launch. It also drew less energy. At 1.25 fs, average brake work was 45.56 versus 45.82 eV and supply was 57.12 versus 57.60 eV. The differences are small. The [comparison table](../reports/service-motion.json) gives both steps for each method and budget.

## What can a mass budget buy?

Every pair passed all 64 speed-controlled launches. The middle two counts below require passing at both steps. The mean uses the lower torque of the two steps on each success and zero on every failure across all 128 starts. The last column gives the minimum speed-drive torque over starts and steps only for drawings that passed all eight static cases. Torques are in pN nm.

| Pair | Mass (Da) | Static /8 | Torque drive /64 | Combined /128 | Mean with zeros | Speed floor |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Free 90 | 122,592.568 | 0 | 48 | 112 | 895.81 | — |
| Free 92 | 125,077.509 | 8 | 48 | 112 | 897.42 | 1,015.41 |
| Free 94 | 128,132.420 | 4 | 48 | 112 | 898.10 | — |
| Free 96 | 130,736.706 | 8 | 47 | 111 | 890.16 | 1,015.52 |
| Free 98 | 133,564.574 | 0 | 46 | 110 | 882.43 | — |
| Ring 90 | 122,328.156 | 0 | 48 | 112 | 896.68 | — |
| Ring 92 | 124,663.512 | 0 | 47 | 111 | 891.03 | — |
| Ring 94 | 127,773.596 | 8 | 48 | 112 | 898.57 | 1,016.00 |
| Ring 96 | 130,548.392 | 8 | 48 | 112 | 898.10 | 1,016.58 |
| Ring 98 | 132,154.344 | 6 | 46 | 110 | 882.85 | — |
| Solid control | 136,335.168 | 8 | 47 | 111 | 890.16 | 1,015.74 |
| Spring control | 122,643.563 | 0 | 48 | 112 | 896.97 | — |

Of the ten competing entries, **Free 92 is the lightest that passes the static and speed tests**. The 90% cap admits none. Free 92 sets the best floor at 92%, Ring 94 at 94% and Ring 96 at both 96% and 98%. These caps use the mass of the solid control. No pair met the full torque-drive requirement, so every combined guarantee is empty. [Changing the teeth](crossed-gears.md#did-the-launch-advantage-transfer) gives a different ranking.

All 3,072 integrations finished. The two steps disagreed on one launch of Free 98 and one of Ring 98. Neither receives credit. Repeating all 1,040,256,000 integration steps in reverse block traversal on the Spark gave the same [per-launch records](../reports/service-motion.json.gz). The winners and floors apply to this fixture and finite panel, with a rigid contact calculation and a separate static test of compliance.

## Reproduce the drive check

Use a checkout with the reference geometries and [compiled contact kernels](../AGENTS.md#which-native-code-do-i-need). Check the [static records](service-loads.md) first. The validation pass reconstructs each follower and repeats the static grading from the stored trials. It checks the full atomic drawings and verifies exact agreement of the **4,768 exterior atoms** beyond a 32 Å radius. At this installation an atom at that radius stays at least 15.55 Å from any driver atom, outside the 10.2 Å cutoff.

```sh
job=scripts/workshop/service_motion.py
python "$job" validate
python "$job" measure --workers 2
python "$job" repeat --workers 2
python "$job" record
python "$job" verify
```

Recording requires fresh report paths. For an existing checked-out archive, use `python scripts/workshop/service_motion.py check` to verify the stored results without the intermediate working directory. Each of 384 groups contains eight starts. The two steps alternate in measurement order. To share work, use disjoint half-open intervals such as `--start 0 --end 128`, `--start 128 --end 256` and `--start 256 --end 384` for both passes. Verification checks both passes in full.
