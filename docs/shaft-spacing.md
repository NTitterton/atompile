# Can closer shafts restore engagement?

[Settling the gears separately](prepared-launch.md#did-the-launches-survive) erased all 32 successful nominal starts of Move 42. At 81.5 Å between axes, every prepared start exceeded the phase limit in its first interval. Did changing the rotor shapes or their moments of inertia cause that loss? Can the same rigid parts run again if we move the axes closer together?

## Separate the effects of preparation

The [protocol](../configs/shaft-spacing.json) keeps the drive at 535 pN nm, the viscous brake rated at 1,070 pN nm and the axial offset at −5.75 Å. Both wheels start at rest. They stay rigid once installed. We keep all the original launch tests, including a maximum displacement of 0.30 tooth pitch and a maximum shaft reaction of 8 nN. The motor runs through three 672 ps intervals without a reset. The first interval pays for the initial alignment. Each interval has an 80 eV budget.

On the eight even positions of Move 42, run both directions at 5 fs. First use both original parts, then both prepared parts. Require the original nominal trajectories to match the saved records for the corresponding shapes. Then ask three questions.

- What happens if only the eight-tooth driver changes shape?
- What happens if only the sixteen-tooth follower changes shape?
- If the moments of inertia change but the contacts stay the same, does the result follow the moments or the shapes?

For the last question use both original shapes with both prepared moments, then both prepared shapes with both original moments. These two combinations are numerical controls. All other cases use each rotor's own measured moment.

## Choose one setting on half the positions

With both gears prepared, try 15 center distances from **78.5 to 82 Å**, spaced every 0.25 Å. At each separation try the original nominal angle and Middle, the midpoint between the two seats for opposite loads. Recompute the seats and the cost of moving from the neutral seat before releasing the motor. An unavailable seat counts as a failure.

Rank the 30 combinations by how many of the 16 calibration starts pass all three intervals at 5 fs. Ties favor success in both directions at more positions, then successful first intervals, then more complete runs within the phase limit. Remaining ties favor the smallest change from 81.5 Å, then the nominal angle, then the smaller separation. Publish that choice before the next set of measurements.

## Test the other half

**The primary test is all 16 odd-position starts of Move 42 at the selected setting.** A start must pass at both 5 and 1.25 fs. Compare the same starts at 81.5 Å using both the original angle and the chosen angle rule. Also test the even positions at both steps, sample errors of ±0.5° and apply the single selected setting to Ring 94 without another search.

Both stages repeat in reverse order on the Spark. Check the full trace digests, recorded boundaries, setup arcs, peak forces and energy accounting. These tests revisit previously studied shapes. They ask if changing the assembly can restore motion. They leave out the energy required to manufacture and position the shafts, ongoing deformation, thermal noise and wear.
