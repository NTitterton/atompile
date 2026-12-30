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
