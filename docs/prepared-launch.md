# Do the launches survive a change of shape?

The lighter gear, Move 42, [passed all 32 starts](angle-tolerance.md) at the same nominal shaft alignment. But it changed shape even on its own. In the [static comparison](contact-preparation.md#how-much-of-the-lower-force-came-from-the-initial-shape), bringing two separately settled gears to the original peak angles gave very different forces. The angles where the original gears hit their peak need not be the ones where the prepared gears feel the largest force. We need to run the motor again.

The [plan](../configs/prepared-launch.json) asks first whether **the same nominal setting still works in every position and both directions on Move 42**. The earlier 32 launches are the paired reference. The heavier Ring 94 is a second case with the same original tooth pattern. We are deliberately revisiting known designs.

## Freeze the new shape before turning

Start from the [isolated atom positions](contact-bending.md#let-each-rotor-settle-by-itself). Keep both hubs, the axes, tooth indexing, atom identities and masses. Calculate the moment of inertia from the new positions. Bring the axes back to a spacing of 81.5 Å with a −5.75 Å axial offset. With the driver held, look for the follower’s new equilibria. Allow up to 8 nN on the support, including during the sampled setup arc. This counts the work to move the follower once from its new neutral position. The energy released while preparing the isolated parts is outside the drive test.

Before any new launches, compare the rigid contact engine with the independent calculation on all 238 usable [frozen poses](contact-preparation.md). Check energy, all three force components, the two torques and the closest scaled separation. The other 18 poses failed a check at angles from the old launches. They exclude no new starts.

## Keep the fixture, change the calibration

| Setting | Follower phase | Additional errors |
| --- | --- | --- |
| Nominal | Same geometric reference at all positions | −0.5° and +0.5° |
| Middle | Halfway between the two new loaded equilibria | −0.5° and +0.5° |
| Transferred | Old Middle angle at this position | None |
| Unloaded | New neutral equilibrium | None |

Apply the same angle errors in the laboratory frame for both motor directions. Count missing seats as failures. For each eligible start, let both gears turn under 535 pN nm of input torque and the same viscous brake as in the [original study](angle-tolerance.md#set-the-follower-once). Keep the full 2,016 ps trace continuous across three intervals. Each interval must pass at **both 5 fs and 1.25 fs**. Keep the separate grades when they disagree. For the tolerance test require all three measured offsets per start.

Both parts stay rigid once they are prepared. Any change in grade can involve new tooth geometry, alignment and inertia. This test cannot establish whether the machine would work with flexible teeth in motion.

## How far did the equilibria move?

On **8 of 16 Move 42 positions**, the Middle angle changed by more than the entire 0.5° error tested on one side of the target. At position 0 it moved −1.327°, while at position 14 it moved +1.205°. A single correction to the fixture would miss that reversal.

| Follower | Change in moment of inertia | Mean absolute change in Middle | Over 0.5° | Range of new Unloaded seats |
| --- | ---: | ---: | ---: | ---: |
| Move 42 | −2.57% | 0.568° | 8/16 | −6.218° to +5.822° |
| Ring 94 | −2.83% | 0.625° | 10/16 | −5.838° to +5.930° |

Both preparations reduced the driver's moment by 0.42%. The [calibration](../reports/prepared-seats.json) agreed in both scan orders, including all [sampled setup paths](../reports/prepared-seats.json.gz). Each of the 256 paths cleared the initial checks. No equilibrium was missing. The largest support load on any sampled path was 0.374 nN. Earlier in the calculation, all 238 eligible frozen contacts agreed within 2.30 × 10⁻¹³ nN in support load. These measurements only cover setup and previously selected poses.

## Did the launches survive?

**No. Move 42 fell from 32 of 32 to zero at the same nominal angle.** Every new run exceeded the allowed phase error in the first 672 ps. Resetting each seat from the new equilibria did not restore a single success. Both gears remained rigid throughout motion. This is evidence of sensitivity to the assumed geometry.

| Wheel and angle | Original passes of 32 | Prepared passes of 32 | First interval phase failures | Clearance failures | Support failures |
| --- | ---: | ---: | ---: | ---: | ---: |
| Move 42, nominal | 32 | 0 | 64 | 62 | 60 |
| Move 42, middle | 32 | 0 | 64 | 62 | 60 |
| Ring 94, nominal | 31 | 0 | 64 | 60 | 58 |
| Ring 94, middle | 30 | 0 | 64 | 62 | 58 |

The three failure columns each count 64 integrations, one at each resolution per start. A run can break more than one limit. Across **all 1,024 integrations** the smallest peak phase error in the first interval was 0.350 pitches. The limit is 0.30. The median peak shaft force was 12.03 nN against an 8 nN limit. The 246 early stops were due to slip. The remaining 778 runs reached the end of the first interval and failed at least one check. At Move 42’s nominal setting each step size had nine early stops and 23 completed first intervals.

The [full records](../reports/prepared-launch.json.gz) include the initial state, boundaries, peak force, closest contact and maximum phase deviation for each available interval. The [report](../reports/prepared-launch.json) matched the reverse traversal over 753,805,925 steps per pass. The maximum relative energy error in a completed first interval was below 0.00000042.

Passing the setup checks only means that a gear can be placed at those angles. Once the motor runs, the teeth must also transmit the load. The old 32-start result and the [speed feedback result](startup-feedback.md#did-the-speed-readings-help) use the original drawn shapes. The controller has yet to be tested on the separately prepared shapes. We do not know from these results how a flexible gear would move.

## Reproduce the launch comparison

Use the [native build](../AGENTS.md#checks), the [original drawings and scans](angle-tolerance.md#reproduce-the-comparison), the [Peak Contacts edition](peak-contacts.md#inspect-a-held-contact) and the checked [frozen states](contact-preparation.md#reproduce-the-comparison). Supply a fresh `RUNS` directory. The configuration pins the measurements and source code.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
prepared_launch() {
  python scripts/workshop/prepared_launch.py "$@" \
    --root "$RUNS" --folder artifacts/experiments/peak-contacts --workers 2
}
prepared_launch repeat-scan
prepared_launch validate
seats=$(python -c 'import hashlib, pathlib; print(hashlib.sha256(pathlib.Path("reports/prepared-seats.json").read_bytes()).hexdigest())')
prepared_launch measure --seats "$seats"
prepared_launch repeat --seats "$seats"
prepared_launch verify --seats "$seats"
```

For an independent run without the outputs, use `scan` before `repeat-scan` and `record` before `verify`. The two scan passes visit the positions in opposite orders. The second traverse of the launch groups also reverses the eight settings. Measurements are resumable. Use `check` instead of `verify` to grade the archived intervals without the run directory. Checking stored samples alone cannot establish whether a more extreme value occurred between samples.
