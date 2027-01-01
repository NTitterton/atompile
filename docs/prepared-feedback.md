# Can speed feedback rescue a prepared wheel?

[Move 42](trim-exchange.md) passed every nominal start on the original drawing. Letting its hub-constrained gears settle separately [erased all 32 successes](prepared-launch.md#did-the-launches-survive). We want to know whether changing *how we start the motor* helps after we have adjusted the shaft spacing.

The [registered test](../configs/prepared-feedback.json) makes two decisions separately. First, [choose a spacing and alignment rule](shaft-spacing.md#choose-one-setting-on-half-the-positions) using just the even positions of Move 42 and a constant motor. Freeze the choice, even if it has no successes. Next, try the same arrangement with speed feedback during startup. No controller sees any of the future motion or changes the separation.

## What counts as success?

**All 16 starts on the odd positions of Move 42 must pass.** Start at rest in each direction. The motor never exceeds 535 pN nm and the brake is rated at 1,070 pN nm. Require each start to pass three consecutive 672 ps intervals at both 5 and 1.25 fs. Keep the rotors, speeds and brake work continuous across interval boundaries. Charge the cost of reaching the release angle to the first interval. Check later work and energy in their own intervals.

We use [six pairs of speed readings](sparse-feedback.md) at 12 ps intervals, then restore the full motor at 84 ps. The controller eases off when the driver runs ahead. Compare every launch with its constant-drive counterpart from the spacing test. Count rescues and losses separately. Report energy and work on the launches that pass under both controls.

## What if it only works in one position?

Keep the selected setting and also try feedback with a half-degree setup error in each direction. Count only the starts that work at all three angles. Separately try faster readings every 0.5 ps, a fixed clock with no readings and six readings at the original 81.5 Å nominal setup. Apply the same tests to Ring 94. None can substitute for the original question.

These are two familiar machines. The odd starting positions were held out from choosing this spacing. The gears are rigid once released. We have no model of sensor noise, motor lag, wear or a flexible tooth in motion.

## How do we check the motor handoff?

For the first 84 ps the feedback controller reads only the speeds available at the start of its next command. We first integrate this short section. Then we replay the resulting commands from rest, switch to full torque and continue. Every recorded state before the switch must match. We account for positive motor work, net work and impulse with the actual command and the amount of forward and backward travel. The final command before a slip counts only up to the stopping time. No later command contributes.

As a check, we disabled the controller and ran six launches with the full motor. All six reproduced the original prepared trajectories, including a Ring 94 slip in **each** of the first, second and third intervals on three different starts. With feedback enabled, all four Cut 33 controls matched their earlier 672 ps runs, down to the command history. This includes a 12 ps controller at both time steps. The controls test the calculation. They do not answer whether the prepared designs benefit.

## Repeat the experiment

Build the [native kernels](../AGENTS.md#checks). Use the original [Peak Contacts](peak-contacts.md) directory as `PEAKS` and a fresh `RUNS` directory. The two hashes identify the [79.5 Å setting](shaft-spacing.md#what-changed-when-the-parts-settled) and its [constant-drive results](shaft-spacing.md#did-moving-the-shafts-help). Measurements require the choice alone. Only scoring needs the second hash.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PICK=4d6b48ca11b538ef418586ed69d8a29fa7eec62f92a089e1fd59011a41a0bd3e
REFERENCE=cbd08b8e801980118a49ad8974c5743329ef5be6f070e8ce3b17026815dccf01
prepared_motor() {
    python scripts/workshop/prepared_feedback.py "$@" --folder "$PEAKS" --root "$RUNS" --workers 2
}
prepared_motor control
prepared_motor measure --choice "$PICK"
prepared_motor repeat --choice "$PICK"
prepared_motor verify --choice "$PICK" --reference "$REFERENCE"
```

Use `record` in place of `verify` only when producing fresh reports. Run `check` with the same hashes to regrade the published records alone. A full traversal comprises **768 attempts**, including unavailable releases, and at most 774,144,000 integration steps in the continuous drives. The separate startup calculation, assembly scans and historical controls are additional work. The second traversal reverses both case and controller order on the same host.

## Did feedback keep a prepared gear running?

**No. At 79.5 Å, Move 42 passed zero of the 16 reserved starts** with six pairs of speed readings, exactly as with constant torque. Every start ran for 2.016 ns at each step size. A completed trajectory can exceed a limit at any time. We have no common successful launches on which to compare delivery efficiency.

The table counts each of the 16 starts only once. A first interval must clear both integration steps. Each fault column counts starts with at least one occurrence across all three intervals and both steps. A start can have several faults.

| Command at the selected placement | Clear first interval | Clear all three | Late speed | Shaft reaction | Clearance | Phase | Mean speed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Constant | 1 | 0 | 16 | 16 | 15 | 9 | 0 |
| Six speed readings per shaft | 1 | 0 | 16 | 16 | 9 | 9 | 1 |
| Read every 0.5 ps | 2 | 0 | 16 | 15 | 12 | 9 | 0 |
| Replay a fixed clock | 0 | 0 | 15 | 14 | 12 | 9 | 1 |

**The one early success changed identity.** Under constant torque only position 3 forward cleared the first 672 ps at both steps. Feedback lost that start and gained position 11 in reverse. In interval two of that new start, both trajectories exceeded the phase limit. The coarser one also fell to 84.30% of target speed over the last half of the interval and reached 9.53 nN against an 8 nN limit.

**One fast controller passed a single numerical test.** At position 9 forward, reading every 0.5 ps gave late speeds of 91.01%, 90.88% and 90.42% of target at 1.25 fs. At 5 fs, the corresponding speeds were 91.01%, **89.38%** and 91.59%. A pass requires at least 90% in each interval. We retain the disagreement as a failure. A start that recovers later cannot erase an earlier miss.

Across both gears, six controller and mounting combinations and all openings, there was no start that passed both steps. The [score report](../reports/prepared-feedback.json) and [768 recorded attempts](../reports/prepared-feedback.json.gz) reproduced in reverse order on the Spark, with 734,722,191 continuous-drive steps per traversal. The [axial search](axial-search.md) tests whether changing how much of the teeth overlap can help. These rigid simulations leave open what happens to a moving tooth that can deform.

[Compare the trajectories with standard Python](../examples/assembly/README.md#did-the-motor-help) or export all 1,536 nominal intervals. The reader verifies the starting state and reconstructs the five observed motion faults at 79.5 Å. It does not repeat the simulator’s work and energy audit.
