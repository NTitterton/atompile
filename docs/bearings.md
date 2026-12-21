# Bearings under lateral load

## Static choice

A sleeve code chooses a tube type, the number of bands and the initial axial register. The [placement policy](training.md#held-out-placement-results) balances size against torsional corrugation. A design must support the side load with margin, including excess load and 0.35 Å of drift. A rigid scan cannot determine how long a warm shaft will keep spinning.

The [recorded example](../examples/recordings/bearing.json) asks for 4.2 nN with a 30% overload. The first program selected a 250-atom Z25 sleeve with four bands, 0.35 Å register and a 408-atom Z17 shaft. Of the first five choices, four passed the static constraints. Program 100, the same sleeve with zero register, had the best measured utility. It has a 3.132 Å coaxial gap. The [XYZ file](../examples/placement/bearing.xyz) gives the unloaded, coaxial geometry.

```sh
nanollm design bearing examples/briefs/bearing.json artifacts/bearing-replay --recorded examples/recordings/bearing.json --budget 5
```

## Transfer to flexible motion

This [prospective test of the chosen sleeves](../configs/spin-transfer.json) follows the static scores. All eight original held-out shafts contribute. For each shaft choose the request closest to 4 nN, breaking ties by smallest frozen question ID. This uses five requests at exactly 4 nN, two at 4.1 nN and one at 4.2 nN. The A15 request tied with another 0.2 nN below the requested load. The ID rule selects the higher load. Apply the same 4 nN side load during all flexible measurements. Keep the Z17 demonstration separate.

Compare a fixed geometry rule, the unadapted model, the supervised model and the self-play policy at one call. With five static calls try the self-play ranking, the editor alone and the self-play opening followed by that editor. Include the best of the entire static grid. For any sequence return the first maximum of the robust static utility. A sleeve appearing under several policies reuses the exact trajectory. Keep failed static choices. The supervised and league adapters pick the same first sleeve on seven shafts. Only A8 separates these two policies, so their mean difference reflects one changed design. The complete panel has 33 distinct installations and 99 trajectories.

Run [LAMMPS with AIREBO](../src/nanollm/dynamics.py). Clamp the rim carbon planes of the sleeve. Minimize with the side force distributed by shaft mass, then heat the mobile atoms for 1 ps at 300 K with Langevin damping. Remove the thermostat, zero shaft translation and rotation, and impose an initial 0.5 rad/ps spin. Continue for 16 ps in 0.25 fs steps. Record angular momentum, inertia, center of mass and total energy every 10 fs. Use three fresh seeds. At constant initial speed this interval would cover 1.27 turns.

The primary comparison uses the last quarter's mean axial angular momentum divided by its starting value, self-play minus supervision. Average the seeds per shaft before resampling whole shafts 4,096 times. Keep momentum gain, reversals and drift visible. This is short-time kinetic retention with idealized clamps. It cannot establish a steady friction coefficient or a bearing lifetime.

With the static test reports, frozen prompts and LAMMPS installation available, run the following from the project root.

```sh
python scripts/spin_transfer.py --prepare
python scripts/spin_transfer.py --workers 1
python scripts/spin_transfer.py --verify --export artifacts/atompile/spindown
```

`bearing_retention` preserves the center, energy, angular momentum and polar inertia samples together with final atom positions. The signed integral of angular momentum divided by inertia estimates rotation. It is exact for prescribed rigid motion about the z axis. Deformation and axis tilt make this an estimate in the flexible simulations.

### What changed when the shaft could move

The [99 trajectories](../reports/spin-transfer.json) give the supervised sleeves a mean momentum ratio of 0.99430 and the self-play sleeves 0.99592. The paired gain is 0.00161 with a 90% shaft bootstrap interval of [0, 0.00484]. Both average 1.27 effective turns. Seven identical sleeves account for the mass at zero. These data give little evidence of a general change in rotational losses.

On the A8 shaft, self-play selected eight Z22 bands at 0.35 Å register. Supervision selected five bands at zero. Their mean ratios were 1.00931 and 0.99640. Thermal fluctuations and internal motion can transfer momentum back to the shaft over this interval. A ratio above one does not imply a source of sustained power.

The larger difference was in **axial drift**, measured from the shaft position at spin release.

| Heating seed | Five bands, 0 Å | Eight bands, 0.35 Å |
| ---: | ---: | ---: |
| 17747 | 3.297 Å | 0.297 Å |
| 26041 | 0.579 Å | 0.209 Å |
| 39569 | 3.229 Å | 0.209 Å |
| Mean of individual peaks | 2.368 Å | 0.238 Å |

This is an exploratory observation on one shaft. The two sleeves changed both length and register. A longer run with the two intermediate designs can distinguish those effects.

### Separating sleeve length and register

The [follow-up plan](../configs/shaft-drift.json) crosses five and eight Z22 bands with both original registers on A8x17. Run all four combinations under the same load, spin, heating time and temperature for eight fresh seeds. Each production run lasts 64 ps, just over five turns at the initial rate. A seed groups four runs for resampling. Changing the atom count changes the mapping of random draws to atoms.

Measure the maximum absolute change of shaft center along z from release. The primary contrast compares the long sleeve at 0.35 Å to the short one at zero. Negative differences favor the self-play choice. Use the other two designs to estimate the effects of extra bands and initial register at fixed values of the other variable. Report position at release too, since the minimizer and bath can undo an initial shift. The 90% paired bootstrap intervals reflect heating randomness on this one selected shaft. Keep all four arms separate from the earlier transfer benchmark.

Run the crossover independently of model weights or the original prediction files. The script verifies the earlier selection from the checked-in report.

```sh
python scripts/shaft_drift.py --workers 2
python scripts/shaft_drift.py --verify --export artifacts/atompile/drift
```

The `bearing_drift` diagnostic table uses the same units as `bearing_retention`. It retains the full trajectory of the center, angular momentum, inertia and energy, plus the final atomic coordinates. In this table the `policies` entry gives the arm of the crossover. The `id` is the study identifier shared by all 32 trajectories.

### What kept the shaft centered

**Sleeve length explained the large difference in axial drift.** In the [32 new trajectories](../reports/shaft-drift.json), the self-play choice reduced peak drift in every paired seed. Averaged over the two starting offsets, extending the sleeve from five to eight bands reduced the peak by 3.032 Å, with a paired 90% interval of 2.909 to 3.154 Å. Averaged over both lengths, adding a 0.35 Å offset changed the peak by +0.042 Å [−0.071, +0.146].

| Sleeve | Initial offset | Mean z at release | Mean peak axial drift | Mean peak transverse offset | Tail momentum ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| Supervised, 5 bands | 0 | 0.004 | 3.334 | 0.282 | 0.9734 |
| Shift only, 5 bands | 0.35 | 0.336 | 3.390 | 0.268 | 0.9679 |
| Length only, 8 bands | 0 | 0.025 | 0.317 | 0.132 | 0.9752 |
| Self-play, 8 bands | 0.35 | 0.101 | 0.344 | 0.131 | 0.9587 |

All lengths are in Å. The offset is specified before minimization and heating. The long shifted sleeve had already lost about 0.25 Å of its offset by the time rotation began. The peak measures movement from that release position. The final position alone misses large excursions that later reverse.

The primary self-play minus supervised difference was **−2.990 Å** [−3.060, −2.916]. The `wins` and `losses` counts in the raw difference routine count positive and negative differences. Smaller drift is better. All eight differences were negative.

The sleeve length increase adds 132 atoms, taking the assembly from 568 to 700. The eight-band sleeve at zero offset had the best mean peak drift and angular momentum retention among the four. Treat those rankings as descriptive. The self-play minus supervised tail momentum difference was −0.0148 [−0.0388, +0.0099]. The drift improvement is specific to this A8x17 shaft, the Z22 sleeve, a 4 nN lateral load and a 64 ps run at an initial 300 K.

### Watch the shaft move

[Replay the first registered seed](../examples/placement/drift.html), 48781, across all four sleeves. At 13.4 ps the supervised shaft has moved −3.250 Å along its axis and the self-play shaft +0.119 Å. Switch the second sleeve to the longer unshifted one to isolate the effect of length. Use the end view to see the clearance and the side view to follow the center from its position at spin release.

The [snapshot reader](data.md#compare-motion-inside-the-bearings) checks the per-atom records against the same runs. Each of four repeated simulations reproduced all 6,401 thermodynamic observations and the final coordinates. For these repeats we saved positions, velocities and applied forces every 400 steps, or 0.1 ps. The resulting 2,564 frames contain 1,625,576 atomic states. Compute the full peaks from the more frequent center-of-mass series. A peak can fall between two atomic frames.

```sh
python scripts/shaft_frames.py --workers 4
python scripts/shaft_frames_report.py
python scripts/shaft_frames_report.py --verify
```

These commands use the original crossover outputs. Exact replay requires the same simulator build. The positions embedded for display are rounded to 1/256 Å. The Parquet records preserve the values in the dumps.
