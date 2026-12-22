# Turning a corner with two nanotube bearings

Can the same mounting transmit power in **both directions** when the shafts meet at nearly 90°? This test uses [Tom Moore’s right-angle assembly](https://github.com/mooreth/Diamond_Machine_Parts/blob/31d160c0a70598eb1a60697d1df93352579ee3c3/spur%20gears/90_deg_spur_gear_sing_sup.mmp), a separate design from the parallel drives. The [source file](../examples/bevel/right-angle.mmp.gz) preserves the original atoms, bonds and groups under [Moore’s license](../third_party/Diamond_Machine_Parts.LICENSE). The [experiment](../configs/bevel.json) changes positions and orientations only.

## Inspect eight launches offline

Open [Power around a corner](../examples/bevel/drive.html) from a local checkout. Compare the drawing with both shafts shifted 1.375 Å outward. Choose a load and direction. The two speeds use different loads, so the comparison between them includes both changes.

Select **Motor torque** and jump to the peak. In the forward 36 ps launch, a motor driving a nominal load of 810 pN nm would need to handle an instantaneous torque near 16,186 pN nm to maintain the prescribed speed. Select **Clearance** to find the minimum and **Teeth** to locate the pair of atoms. The rings can jump across the gear as a different contact becomes the closest. The tube views keep a 9.4 Å slice around each bearing.

Each `nanollm bevel` run also writes its own `drive.html`. The view retains the launch and endpoint, regularly sampled poses and the exact frames for five extrema. It rounds display coordinates to 0.001 Å and stores angles and measurements at single precision. Scores use every integration step. The guide trace takes the larger reaction of the two guides. The motor torque trace retains the larger magnitude at a change in acceleration.

To rebuild the comparison from scratch, run `python scripts/bevel_view.py comparison.html --measure`. This replays the four conditions in both directions at 5 fs and checks against the [diagnostic archive](../reports/bevel-diagnostic.json.gz).

## Run a launch on a CPU

From the checkout, the following command needs a C11 compiler. It uses the two 1.375 Å outward adjustments from the pilot, a 36 ps tooth period, 810 pN nm in each direction and one warm turn. Add `--refine` to repeat at 5 fs. Set `--original` to compare with the drawing at the same speed.

```sh
uv run --isolated --frozen --no-dev nanollm bevel artifacts/corner
uv run --isolated --frozen --no-dev nanollm bevel artifacts/drawing --original
```

With the package installed, try your own offsets in Å. Use `--drive-tube` and `--output-tube` to rotate a fixed shaft in fractions of a turn. `--start` and `--phase` give the common starting angle and additional follower rotation in teeth. Each command needs a new destination.

```sh
nanollm bevel artifacts/custom --drive 1.5 --output 1.25 --lateral 0.1 --drive-tube 0.03125
nanollm bevel artifacts/backward --index 41 --single --load -810 --cold --refine
```

`result.json` distinguishes the measured work fraction from the credit after all checks. `start.xyz` shows the installed launch pose. `assembly.npz` includes the original zero-based bonds, component numbers, axes and center positions. Components 0 and 1 are the stationary tubes. Components 2 and 3 are the input and output gears. To inspect the first run, load the measurements without Python objects.

```python
import numpy as np

with np.load("artifacts/corner/launch-1.npz", allow_pickle=False) as run:
    phase = (run["output_rad"] - run["input_rad"]) / (np.pi / 4)
    load = np.linalg.norm(run["mesh_nn"], axis=1)
    i = load.argmax()
    print(run["time_ps"][i], load[i], phase[i])
```

Both angles are relative to the drawing. Subtract their initial values to animate `start.xyz`. Use `mesh_nn` for the force on the output gear. `shaft_a_nn` and `shaft_b_nn` give each tube’s force on its rotor in world coordinates. `guide_a_nn` and `guide_b_nn` give the extra constraints. The raw `tube_frame` columns use the original tube frames and eV/Å.

## How is it mounted?

The drawing contains 10,092 atoms and 14,810 bonds. Each gear has 4,794 atoms and an eight-tooth rim. Both nanotubes have 252 atoms. The original drawing marks 56 atoms on each tube as anchors and 435 atoms on the first gear for motion. Here both tubes are fixed and each intact gear has one rotational degree of freedom.

Use the shortest principal axis of each short tube through its centroid. The drive axis points near +z and the output axis near +y. Their angle is 90.0424° and the shortest separation between the two lines is 0.9122 Å. Keep the original tilt and eccentricity. Each shaft can shift outward together with its rotor. A positive drive adjustment moves along the drive axis. A positive output adjustment moves opposite the output axis. The lateral control translates the output along the unit normal given by the drive axis crossed with the output axis. Each fixed nanotube surrounds the moving shaft. Across the middle 8 Å of each bearing, the rotating atoms lie within 7.42 Å of the axis. The tube atoms sit 9.56 to 10.15 Å from it. Rotating the tube changes which sites face the shaft.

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

### Did the pilot survive a smaller time step?

Yes for this pair of launches. The [16 measurements](../reports/bevel-diagnostic.json.gz) use both 5 fs and 10 fs. The table gives the 5 fs results. Positive and negative loads refer to opposite directions. A dash means the run stopped for close contact. Values shown for the faster shifted launches are the measured fractions before their credit was set to zero.

| Mount | Tooth time | Load in pN nm | Forward | Reverse | Forward and reverse peak mesh forces | Passes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Drawing | 18 ps | 360 | — | — | 44.13, 40.33 nN | 0/2 |
| Drawing | 36 ps | 810 | — | — | 31.50, 39.92 nN | 0/2 |
| 1.375 Å out | 18 ps | 360 | 34.67% | 36.19% | 17.82, 10.36 nN | 0/2 |
| 1.375 Å out | 36 ps | 810 | **86.42%** | **84.62%** | 6.09, 5.71 nN | 2/2 |

At 36 ps, dropping the step from 10 fs to 5 fs changed the two passing work fractions by less than 0.0001 percentage point. The 5 fs pair had peak guide forces of 14.95 and 15.18 nN, close to the 16 nN threshold. Peak drive torques reached 16,186 and 15,187 pN nm, around twenty times the nominal load. At 18 ps the shifted gears finished but failed clearance, mesh and guide checks in both directions. Load and speed changed together. These diagnostics cannot identify a speed effect alone.

The default installation is design `1280`. A fresh CPU wheel reproduced both 10 fs summaries exactly, including all quantities used for scoring. To read the compact archive against the [receipt](../reports/bevel-diagnostic.json), run `python scripts/bevel_play.py diagnostic --verify`.

The [finite torque comparison](bevel-motor.md) releases both gears and bounds the actuator. It compares five controllers on the reference, then [crosses two controllers with four designs](bevel-motor.md#which-builds-worked-under-finite-torque).

## Can the bearings and gears improve together?

Use the [fixed schedule](../configs/bevel.json) before scoring the new mounts. Take three choices each for the two outward shifts, lateral position and output tube angle. For each of 81 assemblies, test 32 angular settings of the drive tube. The input path is prescribed. Changing only that tube leaves the complete gear interaction and output motion invariant. Recompute its torque, force, energy and drive work for each setting. Check against independently integrated rotations. This gives **2,592 designs** from 81 distinct moving systems per launch. The table includes correlated alternatives.

1. Pair launches in opposite directions on the same installation. Award 75% of the lower credit plus 25% of the mean. A failed launch gets zero. Development has six installations, one turn and a 10 fs step. This requires 972 integrations and gives 31,104 launch scores.
2. Play a zero-sum game. The designer picks a fixed assembly. The tester spreads half the mass evenly over the six installations and the rest evenly over a chosen pair. Run 4,096 rounds of simultaneous exponential weights. Retain the best mean design, the best single design against its worst tester, four other frequent choices in average play and the pilot reference. This tests a small tabular game on new geometry. The parallel GPT-OSS policies do not see these prompts.
3. On 12 other installations choose the design maximizing half mean and half average of its four lowest paired scores. Commit before measuring the final 32 installations. Vary the two axial mounts, lateral offset, starting phase, common clock position, pitch period and load together. The ranges and random seeds are fixed in the schedule.
4. The primary comparison uses both signs at 5 fs on all 32 and subtracts the pilot reference. Resample **installations** in pairs. Also measure the best development mean and reset the selected drive tube to zero angle. Check all at 10 fs. Use the first eight installations for a 2.5 fs check, cold starts and three uninterrupted turns of the selection and reference.

Every measurement here concerns a single rigid assembly. The shaft energy approximation, guided rotation and force limits are separate assumptions. This study cannot establish fabrication, wear, the behavior of flexible teeth or performance outside the tested loads.

### Which designs survived training?

**250 of 2,592 builds passed all 12 launches.** Across all builds and cases, 17,621 of 31,104 scores were passes. The [shortlist](../reports/bevel-shortlist.json) selected two different moving systems among its six challengers. Every challenger moved the drive shaft outward 1.625 Å, moved the output shaft outward 1.125 Å and retained the original output tube angle. Three shifted the output laterally by −0.25 Å. The others left it centered.

| Build | Reason for inclusion | Drive tube angle in turns | Both directions pass | Mean paired score | Worst tester score |
| --- | --- | ---: | ---: | ---: | ---: |
| 1280 | Pilot reference | 0 | 4/6 | 60.49% | 35.41% |
| 1789 | Highest mean | 29/32 | 6/6 | **91.42%** | 90.78% |
| 1885 | Highest worst-case score | 29/32 | 6/6 | 91.38% | **90.92%** |

The other four all passed 6/6 in both directions. The worst tester can put half the weight on its choice of two cases. These are training scores. Each averages a combination of work fractions and failure penalties. They measure service under the specified conditions, including the ability of the ideal drive to supply large torque peaks.

After 4,096 rounds the average designer guaranteed 89.46% against the worst tester. The average tester held the best reply to 91.08%. A fixed choice of 1885 already beats the guarantee of the average strategy on this panel. We then compared the seven builds on 12 different installations.

### Which installation goes forward?

**Build 1858** won the [validation comparison](../reports/bevel-selection.json). The drive shaft moves outward 1.625 Å and the output shaft 1.125 Å. Leave the lateral offset and output tube angle unchanged. Turn the stationary drive tube by 2/32 revolution (22.5°).

The seven candidates faced the same 12 fresh installations at 5 fs. All six alternatives to the pilot passed 23 of 24 launches, with 11 installations passing both signs. The pilot passed 22, with ten passing both. The choice among challengers depended on paired work fractions. The table shows the highest and second highest scores, the earlier mean leader and the pilot.

| Build | Mean paired score | Worst four mean | Selection score |
| --- | ---: | ---: | ---: |
| 1858 | 84.86% | 69.08% | **76.97%** |
| 1885 | 84.68% | 68.71% | 76.70% |
| 1789 | 84.70% | 68.23% | 76.47% |
| 1280 | 72.68% | 44.44% | 58.56% |

The selection margin is only 0.27 percentage point. Keep 1858 regardless of the outcome on the next 32 installations. Compare it to 1280, 1789, and 1856, which differs from the selection only in the angular setting of the input tube. Use `nanollm bevel artifacts/selected --index 1858 --refine` for a nominal run with this design.

### Did the selected machine improve on fresh installations?

**All 32 installations passed in both directions**, up from 21 for the pilot. The selected design earned a higher paired service score on every installation. The mean score went from 58.61% to 91.03%, a gain of 32.42 percentage points. The 5th and 95th percentiles across 8,192 paired resamples were +22.98 and +42.24 points.

| Build | Both ways | Passing launches | Paired service | Mean work fraction on its passes |
| --- | ---: | ---: | ---: | ---: |
| Pilot (1280) | 21/32 | 53/64 | 58.61% | 85.00% |
| Highest training mean (1789) | 27/32 | 59/64 | 78.75% | **91.60%** |
| Selected shifts, tube at zero (1856) | 32/32 | 64/64 | 84.74% | 86.58% |
| Selected (1858) | **32/32** | **64/64** | **91.03%** | 91.35% |

These [measurements](../reports/bevel-results.csv) use 5 fs integration and a prescribed input speed. All 11 failed pilot launches were forward. In every one the guide force was too large. Seven also failed clearance and mesh force. The highest guide force fell from 20.62 to 15.03 nN and the highest mesh force from 10.80 to 7.89 nN. The selected design came close to the limits of 16 nN and 8 nN. Minimum clearance was 0.683 contact diameters against a requirement of 0.68.

Compare work only where both designs passed the same launch. The [paired results](../reports/bevel-results.json) separate two effects.

- On the 53 common passes with the pilot, the work fraction rose from 85.00% to **91.31%**. Restricting the comparison further to the 21 common installations that passed both ways gave 85.15% and 91.19%.
- The unrotated control 1856 passed every launch. The selected shaft shifts therefore sufficed for reliability here. Rotating the stationary drive tube by 22.5° raised the work fraction from 86.58% to 91.35% on the same 64 output paths. The measured output work, phase, travel, mesh forces, clearance and output reactions matched exactly. The cost of driving the input changed.

The training mean winner 1789 delivered slightly more on the 59 launches it shared with 1858, 91.60% versus 91.43%. Five other launches exceeded the mesh force limit. The game and validation selected a more reliable point in this comparison. These four designs alone cannot measure the benefit of the game over every possible search rule.

[Inspect the first two installations](../examples/bevel/selected.html) with these shaft shifts. Start at the 894 pN nm load and choose **Pilot**, **Teeth**, then **Go to peak**. Switching builds preserves the exact time. The 851 pN nm installation passed both ways on all three builds. Every replay includes all five extrema for each of the three builds at the same timestamps. Rebuild with `python scripts/selected_bevel.py --measure --out selected.html`.

### Did the result depend on the launch?

The largest instantaneous torque still reached 24.4 times the nominal load on 1858, down from 40.4 on the pilot. This requires a powerful ideal actuator. The [finite-torque experiment](bevel-motor.md#does-the-chosen-mounting-still-help-with-a-smaller-motor) tests whether the ordering holds when the motor has a cap. The [internal relaxation check](bevel-flex.md) tests the rigid assumption separately.

The following comparisons share the first eight installations. The selected build's only cold failure was case 5 in the forward direction, at 857 pN nm and 33 ps per tooth. Its peak force between the gears reached **8.046 nN** at 31.595 ps. Even this small overshoot earns zero credit.

| Check | Pilot launches | Selected launches | Pilot both ways | Selected both ways |
| --- | ---: | ---: | ---: | ---: |
| One turn at 2.5 fs | 13/16 | 16/16 | 5/8 | 8/8 |
| From rest at 5 fs | 13/16 | 15/16 | 5/8 | 7/8 |
| Three uninterrupted turns at 5 fs | 13/16 | 16/16 | 5/8 | 8/8 |

All 16 selected launches also passed three full turns without a reset. The work fraction on the 13 common passes rose from 86.08% to 93.44%. This subset is small. It reuses the first eight installations and gives no additional independent samples of manufacturing errors.

Halving the step from 10 to 5 fs changed none of the 256 main launch verdicts. The largest change in a paired score was below 0.0003 percentage point. The 32 finer comparisons at 2.5 fs likewise preserved the 5 fs verdicts.

For the one cold failure we checked the [peak again](../reports/bevel-cold-peak.json) at smaller steps after seeing the overshoot. At 5, 2.5 and 1.25 fs we measured 8.04563, 8.04553 and 8.04551 nN at the same time. An independent sum over the atoms agreed at that pose each time. Use `python scripts/bevel_cold_peak.py --verify` for this separate check.

## Play the bearing game

Install the `rl` extra with `uv sync --frozen --extra rl` and run with `uv run --frozen --extra rl python`. The [170 kB training table](../examples/bevel/credits.parquet) ships in the wheel and needs no network access, compiler or motion solver.

```python
from nanollm.bevel.duel import BearingDuel
from nanollm.bevel.game import Game

game = Game()
env = BearingDuel(game)
obs, _ = env.reset(seed=567)
moves = {"designer": 1858, "tester": 2}
_, rewards, terminated, truncated, info = env.step(moves)
print(rewards, info["designer"])
print(game.design(1858, case=info["designer"]["case"]))
```

Each player submits one integer in a [PettingZoo](https://pettingzoo.farama.org/api/parallel/) parallel environment. Both see `cases`, the six training installations. Each row gives the drive, output and lateral errors in Å, relative phase and common starting angle in teeth, time per tooth in ps and nominal load in pN nm. The designer's `menu` has 2,592 rows, each with the three nominal displacements in Å followed by output and input tube angles in turns. The tester's 15 rows each name a pair of installation indices, starting at zero. Neither player sees scores in the observation.

In this example the tester emphasizes installations 0 and 3. Each has probability 1/3 and the other four each have probability 1/12. The seed draws installation 3. Forward and reverse earn 0.91830 and 0.92098. The designer receives 0.91863, the tester receives its negative, and the episode ends. Reset before the next round. Use `BearingDuel(game, expected=True)` to average the six outcomes under the chosen distribution.

Replay the full-information training rule without the RL extra. Both players update from the complete matrix on every round. Training stops after 4,096 rounds. The output consists of two average probability vectors.

```python
from nanollm.bevel.game import Game

game = Game()
designer, tester = game.self_play()
print(game.bounds(designer, tester))
print(game.game.min(axis=1).argmax())
```

The designer guarantees a score of 0.89464 against these 15 testers. Against the learned tester, the best possible designer scores 0.91080. The remaining gap is 0.01616. The best single worst-case choice is 1885. Validation selected 1858 from the shortlist. To train using only information available during play, use the observations and rewards from `BearingDuel`. Accessing `game.game` or the training table gives access to every counterfactual reward.

Run `python scripts/bevel_credits.py --verify` from a checkout to regenerate the numbers in memory, recheck launch grades, and compare them with the bundled file. `Game.open("artifacts/experiments/bevel", sha256=pin)` can also read a pinned Bevel snapshot. It requests only `bearings/train` and checks each launch against the schedule and the bundled table.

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

## Compare the selected installation with the controls

After the archives are complete, run the [paired analysis](../scripts/bevel_results.py). The first command reads only the measurements and decisions. The second regenerates the report and compares the row table byte for byte in memory.

```sh
python scripts/bevel_results.py
python scripts/bevel_results.py --verify
```

Use the 5 fs test launches to estimate how much paired service changed relative to the pilot. Each draw samples 32 installations with replacement. Keep both directions and both designs together at every draw. Report the mean paired difference and the 5th and 95th percentiles across 8,192 resamples. This interval describes the tested mounting errors, loads and speeds for the given assembly. The run at 10 fs and the eight finer checks measure numerical sensitivity.

A **common launch** passes in both designs in one direction. A **common installation** passes in both designs in both directions. Report raw work fractions on each intersection, alongside the scores that count all failures. Give peak reactions over all launches and again over passes only. The torque multiple uses each launch’s nominal load. In the drive-tube control, explicitly require identical output work, travel ratio, error, clearance, mesh force and output forces. Keep one row per physical build and direction when several controls use the same settings.

## Read the bearing game as data

There are two sources of repetition in training. Every prescribed input trajectory permits 32 angles of the input tube. Also, a positive error on two shafts can put one design at the very same physical location as a negative error on another. For example, moving both shafts out by 1.125 Å and adding 0.125 Å has the same result as moving each by 1.375 Å and subtracting 0.125 Å.

Among 972 integrations, **900 path settings** are distinct. We scheduled 828 once and 72 twice. They give 28,800 distinct installed launches across 31,104 scored choices. All choices matter for the training game. Only the same design and installation enter the paired comparison. When fitting a model of the mechanics, group by `path_id` to keep repeats and alternative input tube positions together. For uncertainty over installation errors, keep all directions and designs on that installation together. Varying the angle of the input tube under finite torque can change the motion itself.

The [verified package](../reports/bevel-dataset.json) contains 31,896 prescribed-speed records and 1,018 finite-torque launches, along with the structures and interaction tables. The [dataset card](../cards/bevel.md) describes the table fields. The [builder](../scripts/bevel_package.py) requires the completed archives for both studies. The second command checks the result even if the original run directories have been removed.

```sh
python scripts/bevel_package.py
BEVEL_SHA=$(python -c 'import json; print(json.load(open("reports/bevel-dataset.json"))["sha256"])')
python scripts/check_bevel.py artifacts/experiments/bevel --sha256 "$BEVEL_SHA" --out reports/bevel-audit.json
```

Recover a starting structure from the measured installation. The design already includes the mounting errors. Positions use Å, in the original site order. Keep the drawing in memory to reconstruct several trials.

```python
import json
from atompile.snapshot import Snapshot
from nanollm.bevel.data import Drawing

pin = json.load(open("reports/bevel-dataset.json"))["sha256"]
db = Snapshot("artifacts/experiments/bevel", sha256=pin)
body = Drawing(db)
row = next(db.batches("bearings", "train", take=1)).to_pylist()[0]
positions = body.launch(row)
print(positions.shape, body.numbers[:5], row["violations"])
```
