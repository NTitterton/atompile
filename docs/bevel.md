# Turning a corner with two nanotube shafts

Can the same mounting transmit power in **both directions** when the shafts meet at nearly 90°? This test uses [Tom Moore’s right-angle assembly](https://github.com/mooreth/Diamond_Machine_Parts/blob/31d160c0a70598eb1a60697d1df93352579ee3c3/spur%20gears/90_deg_spur_gear_sing_sup.mmp), a separate design from the parallel drives. The [source file](../examples/bevel/right-angle.mmp.gz) preserves the original atoms, bonds and groups under [Moore’s license](../third_party/Diamond_Machine_Parts.LICENSE). The [experiment](../configs/bevel.json) changes positions and orientations only.

## How is it mounted?

The drawing contains 10,092 atoms and 14,810 bonds. Each gear has 4,794 atoms and an eight-tooth rim. Both nanotubes have 252 atoms. The original drawing marks 56 atoms on each tube as anchors and 435 atoms on the first gear for motion. Here both tubes are fixed and each intact gear has one rotational degree of freedom.

Use the shortest principal axis of each short tube through its centroid. The drive axis points near +z and the output axis near +y. Their angle is 90.0424° and the shortest separation between the two lines is 0.9122 Å. Keep the original tilt and eccentricity. Each shaft can shift outward together with its rotor. A positive drive adjustment moves along the drive axis. A positive output adjustment moves opposite the output axis. The lateral control translates the output along the unit normal given by the drive axis crossed with the output axis. Rotating a tube changes which atoms face the inside of its rotor.

## Which interactions matter?

Three of the six interfaces contribute forces. Evaluate the gear teeth directly at every integration step. Evaluate each tube against its own rotor from a periodic table. For each omitted pairing the [geometry code](../src/nanollm/bevel/geometry.py) bounds every atom’s projection along an axis over any rotation. At the original mount the two opposite gear-to-tube gaps are at least 12.63 and 13.53 Å and the tube-to-tube gap exceeds 26 Å. Reject a new placement unless all three bounds exceed the 10.2 Å interaction cutoff.

The [contact code](../src/nanollm/bevel/right_angle.c) uses the same switched carbon and hydrogen Lennard-Jones terms as the parallel rotor screen. A neighbor list is valid while the sum of the two largest possible site displacements from the rebuild pose is under 0.85 Å. The [integration](../src/nanollm/bevel/dynamics.py) imposes the drive angle. The output responds to the inter-gear torque, its nanotube torque and a viscous load. Positive rotation about the two axes gives the same local direction of motion at the mesh.

The [support table](../examples/bevel/shafts.parquet) uses 4,096 equally spaced angles per shaft. Interpolate potential energy by a periodic cubic Hermite polynomial with slopes given by negative torque. Obtain torque from the same polynomial. Interpolate Cartesian force components linearly for reporting. Bound the closest approach between samples by allowing the outermost atom to move through half an angular interval, divided by the smallest contact diameter.

| Check against direct evaluation | Drive | Output |
| --- | ---: | ---: |
| Lowest possible distance divided by contact diameter, lower bound | 0.7061 | 0.7300 |
| Range of tube interaction energy, eV | 1.6233 | 1.4616 |
| Peak reaction in the angular sweep, nN | 15.00 | 4.15 |
| Largest midpoint torque error, pN nm | 0.000464 | 0.000417 |
| Largest midpoint force error, nN | 0.000246 | 0.000122 |

The error entries round up. The [checks](../reports/bevel-checks.json) include all 8,192 midpoints, a separate distance search on 120 poses, 80 finite differences for the two gear torques, and 190 steps with direct evaluation of both tubes. The output angle differed by at most 5.5 × 10⁻¹¹ radian over those short prefixes. macOS and Linux passed the checks. Short comparisons cannot certify a long trajectory.

```sh
python scripts/bevel_table.py --verify
python scripts/bevel_checks.py --verify
pytest -q tests/test_bevel.py
```

These commands require a C11 compiler. No GPU or outside data is needed.

## Power and acceptance

The signed load specifies the direction and the resisting torque at the target speed. A warm launch starts both bodies at that speed. A cold launch starts from rest. The drive ramps linearly over one pitch period and the output remains free. Track the angle difference in teeth and total output travel relative to input travel. Measure dissipated load work directly in the exponential drag step. Count positive external motor work without regenerating braking work. Add any decrease in mechanical energy to the denominator. Include both rotors’ kinetic energies and all three interaction energies.

Stop at 0.45 tooth tracking error or a mesh clearance below 0.62 contact diameters. To earn any credit a run must finish, clear 0.68 contact diameters, stay within 0.3 tooth and 5% travel error, close the energy balance within 0.5% and meet every force limit. Use 8 nN at the mesh and 16 nN at each tube and guide. The guide supplies the force needed for the eccentric center of mass to follow its prescribed circle after accounting for the other forces. Retain all five peaks and the peak motor torque. These are study thresholds. A prescribed drive and ideal guides can supply large impulses that an actual device might be unable to produce.

## Why change the mounting?

Exploratory trials at 18 ps per pitch and 360 pN nm stopped for close contact in both directions at the original setting. Moving both shafts outward 1 Å let them turn through a full revolution but still violated the clearance bound. A pilot with 1.375 Å shifts, 36 ps per pitch and 810 pN nm delivered about 86% forward and 85% in reverse. These settings helped choose the following experiment. They have no independent test status.

## Can the bearings and gears improve together?

Use the [fixed schedule](../configs/bevel.json) before scoring the new mounts. Take three choices each for the two outward shifts, lateral position and output tube angle. For each of 81 assemblies, test 32 angular settings of the drive tube. The input path is prescribed. Changing only that tube leaves the complete gear interaction and output motion invariant. Recompute its torque, force, energy and drive work for each setting. Check against independently integrated rotations. This gives **2,592 designs** from 81 distinct moving systems per launch. The table includes correlated alternatives.

1. Pair launches in opposite directions on the same installation. Award 75% of the lower credit plus 25% of the mean. A failed launch gets zero. Development has six installations, one turn and a 10 fs step. This requires 972 integrations and gives 31,104 launch scores.
2. Play a zero-sum game. The designer picks a fixed assembly. The tester spreads half the mass evenly over the six installations and the rest evenly over a chosen pair. Run 4,096 rounds of simultaneous exponential weights. Retain the best mean design, the best single design against its worst tester, four other frequent choices in average play and the pilot reference. This tests a small tabular game on new geometry. The parallel GPT-OSS policies do not see these prompts.
3. On 12 other installations choose the design maximizing half mean and half average of its four lowest paired scores. Commit before measuring the final 32 installations. Vary the two axial mounts, lateral offset, starting phase, common clock position, pitch period and load together. The ranges and random seeds are fixed in the schedule.
4. The primary comparison uses both signs at 5 fs on all 32 and subtracts the pilot reference. Resample **installations** in pairs. Also measure the best development mean and reset the selected drive tube to zero angle. Check all at 10 fs. Use the first eight installations for a 2.5 fs check, cold starts and three uninterrupted turns of the selection and reference.

Every measurement here concerns a single rigid assembly. The shaft energy approximation, guided rotation and force limits are separate assumptions. This study cannot establish fabrication, wear, the behavior of flexible teeth or performance outside the tested loads.

## Reproduce the design game

Use `scripts/bevel_measure.py` for new physical launches. It uses a separate folder for each build, schedule and selection. The verification pass checks the complete ordered set and writes the study receipt. Each stage must finish before its archive is built. `scripts/bevel_play.py` reads an archive or constructs it from the verified runs. This is the complete sequence for an independent rebuild.

```sh
for stage in diagnostic training validation testing cold duration refinement
do
  python scripts/bevel_measure.py "$stage" --measure --workers 2
  python scripts/bevel_measure.py "$stage" --verify
  python scripts/bevel_play.py "$stage"
  python scripts/bevel_play.py "$stage" --verify
done
```

On a different machine use a new checkout for regenerated measurements and keep the original results separately. Move existing `bevel-*.json` reports and matching compressed archives to the comparison folder before building. Keep `reports/bevel-checks.json` in place. The build record includes the operating system, CPU architecture, compiler banner and runtime versions. A check with `scripts/bevel_play.py STAGE --verify` uses the published version of that stage without running the dynamics.

The [public condition generator](../src/nanollm/bevel/study.py) maps an integer design index to the five parameters in the [configuration](../configs/bevel.json). The [training code](../scripts/bevel_play.py) updates the two distributions from each other's previous probabilities. It records the best replies to the average strategies and the resulting gap. This measures how closely the mixed strategies approach equilibrium on the six development cases. Only a single build can go on to deployment.
