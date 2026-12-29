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

## What changed when we eased the brake?

Spring-ring cleared the limit at 925 pN nm by **0.000641 Å**. Lowering the setpoint by 0.1% was enough for the same two hydrogen atoms to come too close on this reverse start. At 1% below the original setting the pair passed again. Spring-varied failed even at 0.1% above the original setting and passed at 0.5% above. The reference passed all nine settings.

Each entry is **minimum r/σ minus 0.68**, at 1.25 fs. Negative entries failed. Clearance was the only failing criterion in these [69 launches](../reports/brake-margin.json).

| Setpoint (pN nm) | Reference | Spring-ring | Spring-varied |
| ---: | ---: | ---: | ---: |
| 878.750 | +0.018874 | +0.025749 | +0.028183 |
| 915.750 | +0.021215 | +0.002693 | +0.002980 |
| 920.375 | +0.029122 | −0.002385 | −0.001452 |
| 924.075 | +0.023679 | −0.002478 | −0.003358 |
| 925.000 | +0.024039 | +0.000242 | −0.002412 |
| 925.925 | +0.024074 | +0.005633 | −0.000043 |
| 929.625 | +0.024714 | +0.024369 | +0.022843 |
| 934.250 | +0.024876 | +0.030235 | +0.024234 |
| 971.250 | +0.023464 | +0.024063 | +0.015983 |
| **Pass at both timesteps** | **9/9** | **7/9** | **5/9** |

All 27 decisions agreed between 5 and 1.25 fs. The largest absolute change in margin was 5.38 × 10⁻⁷ or less. At 925 the change from 1.25 to 0.625 fs was below 2 × 10⁻⁸ in every case. Both runs on the Spark covered 26,195,400 integration steps each. All six original starts reproduced exactly.

### Which feature set the clearance?

At the 925 setting the two light followers approached the same hydrogen site near 89 ps. In the unrotated follower coordinates that atom is at (−48.6282, −18.8440, 2.0026) Å. On the reference, a different site at (2.0150, 51.9326, 1.5348) Å came closest much later. Both sites exist at identical coordinates on all three drawings. The indices below start at zero and count the driver before the follower.

| Drawing | Polar moment (10⁶ Da Å²) | Mean brake torque (pN nm) | Time (ps) | Driver and follower indices | Gap above limit (Å) |
| --- | ---: | ---: | ---: | --- | ---: |
| Reference | 84.611 | 880.802 | 326.345 | 2796, 11806 | +0.063704 |
| Spring-ring | 77.998 | 879.203 | 89.405 | 1787, 14348 | +0.000641 |
| Spring-varied | 77.279 | 878.146 | 89.605 | 1787, 14271 | −0.006391 |

Table at 1.25 fs. For **all 12 inertia substitutions** the donor’s entire saved minimum frame, separation vector and grade reproduced exactly, even though the receiving body kept its own atoms. In eight cases the physical drawings had opposite pass decisions. The substituted body followed the donor every time. In four cases the drawings agreed on pass, but the closest approach still moved to the donor’s value.

Changing how much material lies near the rim can therefore change which atoms meet and when, even with fixed tooth shapes. A mass-limited benchmark should publish the worst margin over several neighboring settings as well as the best load delivered. This diagnostic covers a single start with rigid gears. It cannot establish the clearance of a flexible tooth in motion.
