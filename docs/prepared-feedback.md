# Can speed feedback rescue a prepared wheel?

[Move 42](trim-exchange.md) passed every nominal start on the original drawing. Letting its hub-constrained gears settle separately [erased all 32 successes](prepared-launch.md#did-the-launches-survive). We want to know whether changing *how we start the motor* helps after we have adjusted the shaft spacing.

The [registered test](../configs/prepared-feedback.json) makes two decisions separately. First, [choose a spacing and alignment rule](shaft-spacing.md#choose-one-setting-on-half-the-positions) using just the even positions of Move 42 and a constant motor. Freeze the choice, even if it has no successes. Next, try the same arrangement with speed feedback during startup. No controller sees any of the future motion or changes the separation.

## What counts as success?

**All 16 starts on the odd positions of Move 42 must pass.** Start at rest in each direction. The motor never exceeds 535 pN nm and the brake is rated at 1,070 pN nm. Require each start to pass three consecutive 672 ps intervals at both 5 and 1.25 fs. Keep the rotors, speeds and brake work continuous across interval boundaries. Charge the cost of reaching the release angle to the first interval. Check later work and energy in their own intervals.

We use [six pairs of speed readings](sparse-feedback.md) at 12 ps intervals, then restore the full motor at 84 ps. The controller eases off when the driver runs ahead. Compare every launch with its constant-drive counterpart from the spacing test. Count rescues and losses separately. Report energy and work on the launches that pass under both controls.

## What if it only works in one position?

Keep the selected setting and also try feedback with a half-degree setup error in each direction. Count only the starts that work at all three angles. Separately try faster readings every 0.5 ps, a fixed clock with no readings and six readings at the original 81.5 Å nominal setup. Apply the same tests to Ring 94. None can substitute for the original question.

These are two familiar machines. The odd starting positions were held out from choosing this spacing. The gears are rigid once released. We have no model of sensor noise, motor lag, wear or a flexible tooth in motion.
