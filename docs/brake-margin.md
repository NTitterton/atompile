# How close was the reverse start?

At the 925 pN nm setting in [Five Loads](five-loads.md#does-passing-a-heavier-load-imply-passing-the-lighter-ones), only one of ten lightweight pairs passed at prescribed speed on all 32 starts. On the critical reverse start at tooth 0, spring-ring reached a minimum normalized separation of 0.680242 at the finer timestep. The rule requires 0.68. Spring-varied, the lightest pair to pass the separate [elastic task](compliance.md#which-designs-passed-both-cycles), reached 0.677588. The reference reached 0.704039.

These three drawings have the same teeth. The teeth can still move differently when the follower’s polar moment changes. This follow-up tests how sensitive this particular result is to the brake setting and to inertia. The six center readings at the two original timesteps are already known. This experiment does not revise the original event.

## What changes between launches?

Start from rest, turn in reverse at prescribed speed for 16 pitches and leave the mounting at 81.5 Å across the shafts, −5.75 Å along the axes and register 5. Ramp over 42 ps. Keep the viscous load law, 80 eV supply limit and all original pass criteria. Measure the setpoint separately from the mean torque actually delivered.

| Cases | Number | Measurement |
| --- | ---: | --- |
| Three physical drawings, nine settings, two timesteps | 54 | Use 925 pN nm and changes of ±0.1%, ±0.5%, ±1% and ±5%. Keep both 5 fs and 1.25 fs. |
| Three drawings at the center | 3 | Halve the finer timestep to 0.625 fs. |
| Six ordered substitutions at the center, two timesteps | 12 | Keep all atoms of one drawing. Give its follower the polar moment of a different drawing. Use 5 fs and 1.25 fs. |

The substitutions are mathematical controls. They are ineligible for the mass and torque events. For each pair of controls, compare clearance to both the original geometry and the donor. If both originals already have the same pass decision, a matching decision carries little information. Compare the numerical margins as well.

Use the first sampled minimum of distance divided by the pair’s contact length σ. Reconstruct the atomic coordinates from the angles and find the closest pair independently for each species combination. The distance above the threshold in Å equals the pair’s distance minus 0.68σ. Negative values fail this criterion. The integrator's early collision stop is separate at 0.62σ. A small positive margin is evidence about this simulation and sampling grid only.

## Reproduce the probe

Read the [fixed schedule](../configs/brake-margin.json). Follow the [original setup](five-loads.md) for the pinned drawings, reference data and native libraries. Use a fresh output location for measurement. The speed solver directly accepts the short third timestep. No time limit in the other drive modes changes.

```sh
python scripts/workshop/brake_margin.py --record
python scripts/workshop/brake_margin.py --verify
python scripts/workshop/brake_margin.py --check
```

The second process repeats the launches in reverse order on the same build. The last command checks the saved rows, starting graphs, closest pairs and scoring without replaying dynamics. It needs the original drawings. Check all launches, including any that fail seating, work, contact or supply tests. The count of settings passing both steps cannot establish an interval of safe operation between them.
