# How much brake work can we get from each kilodalton?

[Tom Moore’s drawings](https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3) include an eight-tooth S8 and a sixteen-tooth H16. Keep the original driver. Try the original follower, a wheel with trimmed teeth, one with regular openings and one with an irregular body. Give each pair the same motor and the same search over shaft locations. Can the lightest design deliver more useful work per unit of moving mass than the intact pair?

| Follower | Moving atoms in the pair | Pair mass, Da | What changes |
| --- | ---: | ---: | --- |
| Intact H16 | 16,400 | 141,525.280 | Original parts from the drawing collection |
| [Shims](shims.md) | 15,792 | 136,335.168 | Tooth mask 963, solid body |
| [Ring 94](service-motion.md) | 15,114 | 127,773.596 | Same trimmed teeth, repeated cuts |
| [Move 42](trim-exchange.md) | 14,645 | 122,294.479 | Same trimmed teeth, irregular cuts, six-carbon exchange |

The [protocol](../configs/common-drive.json) pins the element, coordinate and bond arrays. Mass includes every hydrogen cap on both moving wheels. We use the original coordinates for all four bodies. The motor, sensors, bearings and housing are external. The intact control pairs two published parts in our fixture. It makes no claim about the performance of a complete machine of Moore’s design. [Source license](../third_party/Diamond_Machine_Parts.LICENSE).

## One search per pair

At each of 13 shaft separations between 78 and 86 Å try three axial shifts, −5.75, 0 and +5.75 Å. Keep the [same register and starting teeth](service-motion.md) across the comparison. For each placement, hold the driver and find the follower's local equilibrium under zero external torque. Use the original connected seating basin around nominal phase. A missing seat counts as a failed start. There is no extra positioning move or restart.

Run both directions from rest at even positions 0 through 14 for one 672 ps interval at 5 fs. Rank the 39 placements of each design by passes, then by positions working both ways, then total brake work with failures set to zero. Break ties by least squared distance from the old 81.5, −5.75 Å setting, then smallest separation and lowest signed axial shift. Publish one choice per drawing, including any that never pass. Freeze that table before running the longer comparison.

## Same brake, same motor

Use viscous drag rated at 1,070 pN nm at one output turn in 672 ps. Actual brake torque depends on motion. Start at 535 pN nm in the requested direction. At 2, 4, …, 82 ps, read both signed speeds as fractions of their respective targets. Multiply the motor torque by the factor `clip(1 + output fraction − input fraction, 0, 1)` until the next update. Restore full torque at 84 ps and leave it on. The speed readings and actuator have no assigned energy cost. The [previous controller comparison](sparse-feedback.md) informed this choice.

Apply the original limits separately in every interval. Require a full interval, ratio within 5%, mean speed within 20% of target, second-half speed within 10%, phase error at most 0.30 pitch, support at most 8 nN, minimum scaled clearance at least 0.68 and a consistent energy balance with relative error at most 0.005. Charge positive motor work and any net decrease in stored mechanical energy against 80 eV in each interval. Include the release checks. A failed interval invalidates the whole attempt, even if the wheels recover.

## What would count as a win?

Run **three consecutive intervals** from a single start, with no reset of angle, velocity or brake. The primary comparison is Move 42 against intact H16 at each pair’s chosen setting on the 16 starts at odd positions. For each start use the smaller of the two recorded totals of brake work at 5 and 1.25 fs, divided by three. If either calculation fails, credit zero. Average those 16 values, including zeros, then divide by the combined mass in kDa. We require both a strictly higher score and all 16 passes for a primary win. Report unscaled work, actual brake torque, energy charged and paired differences as well. A gain over the intact pair alone cannot establish a benefit over regular cuts.

Also run the even positions, both directions, and repeat the full 32 starts after moving the chosen spacing by −0.25 and +0.25 Å, reseating each time. Count the nominal and perturbed passes out of 96. A robust win requires the primary win, 96/96 on Move 42 and a higher score across all 96. As a separate control run all positions at the chosen setting with full torque from the start. The two timesteps and reversed job order on the same computer are numerical checks. They do not add independent physical observations.

These are **familiar drawings**. The odd positions are reserved from this placement search only. Related runs at the original fixture helped develop the motor, geometry and benchmark. Report every setting and every miss. The search is finite and the two axes are fixed in space throughout each drive. This is a rigid contact model. Body cuts can change inertia, but the solver cannot measure spoke flex, heating, wear or strength. The swept bounds of atom centers describe size without any extra housing clearance. This test asks about mass and work, with no common size cap.

## Which placements survived the short test?

[Try all four pairs on the same shafts](../site/README.md#compare-four-gears-on-the-same-shafts). Pick a spacing, change the follower and compare a single start. Each XYZ file uses the seated coordinates before the motor turns on.

**Move 42 passed every start at five shaft placements. Ring 94 did so at two and Shims at one.** All three passed at the original 81.5, −5.75 Å setting. The intact pair’s only pass came with the shafts much closer together. None of the other pairs passed that start at the intact pair’s chosen placement.

| Follower | Passes over all 624 starts | Placements with all starts passing, out of 39 | Chosen spacing and shift, Å | Passes there | Credited brake work there, eV |
| --- | ---: | ---: | ---: | ---: | ---: |
| Intact H16 | 1 | 0 | 78.0, −5.75 | 1 | 32.46 |
| Shims | 174 | 1 | 81.5, −5.75 | 16 | 577.28 |
| Ring 94 | 216 | 2 | 81.5, −5.75 | 16 | 578.42 |
| Move 42 | 246 | 5 | 80.5, −5.75 | 16 | 577.40 |

Each row uses the same 39 placements and 16 starts per placement. Work is the sum over the 16 attempts at the chosen location. The largest number of perfect placements and the greatest total work went to different gears. The longer trials use the [published choices](../reports/common-drive-mounts.json) even when the short result is poor.

At the same placement, opening and direction, Move 42 and Ring 94 passed together 194 times. Move 42 passed alone in 52 of their comparisons and Ring 94 alone in 22. So switching from the regular to the irregular wheel can lose a working start. Either can beat the other on a particular installation.

The second pass reproduced all 2,496 [launch records](../reports/common-drive-mounts.json.gz). Both passes used the same Spark. Each executed 307,293,420 integration steps. An [independent reader](../examples/assembly/placements.py) checks the limits, assigns zero work to failures and reconstructs the four rankings. Compare all four gears on one fixture or export all matched starts without installing a simulator.

```sh
python examples/assembly/placements.py
python examples/assembly/placements.py --at 80.5 -5.75
python examples/assembly/placements.py --csv > matched-starts.csv
```

The strongest evidence here concerns **fit to this drive**. The controller was developed on related trimmed wheels, and the intact pair’s best placement is at the smallest spacing we tried. We cannot infer its best possible drive or placement from this grid. These short runs selected the mounting positions, so they cannot independently confirm performance over three intervals.

## How much work did the lighter pairs deliver?

**Move 42 passed all 16 reserved starts at its chosen setting. It missed four of 96 across the three spacings.** That meets the primary comparison against the intact pair. It falls short of the registered robustness requirement. The intact pair scored zero for three intervals at its selected spacing under these drive conditions.

Here are the [three-interval results](../reports/common-drive.json) on odd openings. Work is the credited average per interval across all attempts. The mean torque includes zeros for misses. The supply column averages the larger of the two step estimates on successful launches only.

| Follower | Passes | Brake work in eV | eV per kDa | Brake torque in pN nm | Supply in eV |
| --- | ---: | ---: | ---: | ---: | ---: |
| Intact | 0/16 | 0 | 0 | 0 | — |
| Shims | 14/16 | 33.600 | 0.24645 | 865.85 | 38.890 |
| Ring 94 | 16/16 | **38.235** | 0.29924 | **985.21** | 38.644 |
| Move 42 | 16/16 | 38.212 | **0.31246** | 984.22 | 38.479 |

Ring 94 delivered slightly more work per start than Move 42. The lower moving mass gave Move 42 **4.42% more brake work per kDa**. The margin fell to 0.95% across all spacings. We compared the two chosen assemblies, so both geometry and shaft placement differ.

| Follower | −0.25 Å | Chosen | +0.25 Å | Combined | eV per kDa across 96 | Full torque at chosen |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Intact | 0 | 0 | 0 | 0 | 0 | 0 |
| Shims | 22 | 27 | 22 | 71 | 0.20784 | 12 |
| Ring 94 | 31 | 32 | 32 | **95** | 0.29611 | 16 |
| Move 42 | 31 | 32 | 29 | 92 | **0.29892** | 16 |

All counts except Combined are out of 32. Starting with full torque removes the speed correction. With feedback, both Ring 94 and Move 42 retained all 16 successes of that control and gained 16 more. On the starts Move 42 passed either way, feedback reduced mean brake work by 0.36–0.38 eV per interval depending on timestep.

All four misses for Move 42 involved reverse motion and a second-half speed outside the allowed range. At the closer setting, both rings missed opening 1. At the wider setting Move 42 also missed openings 2, 3 and 4. Three of its four misses had a different verdict at the two steps. The same rule counts them all as misses.

The two Spark traversals agreed on [1,024 trajectories](../reports/common-drive.json.gz) and 1,032,192,000 integration steps per traversal. An independent calculation from the original interval measurements reproduced all 28 combinations of follower and test group, including the exact failed starts and mean credited work. These tests cover rigid dynamics and ideal feedback. They cannot establish strength or a general advantage over another machine.

## Reproduce the comparison

Follow the [machine setup](five-loads.md) to build the reference parts and the [native kernels](../AGENTS.md#checks). Start from the checkout root. `check` recomputes the grades from stored measurements once the corresponding archive is published. To measure again, work in a separate copy without the four Common Drive output files. Keep the earlier reports and check their digests. Use a fresh run directory.

```sh
python scripts/workshop/common_drive.py calibrate control --root runs/common-drive
for stage in measure repeat record verify check
do
    python scripts/workshop/common_drive.py calibrate "$stage" --root runs/common-drive --workers 3
done
```

This repeats all 2,496 starts in reverse group and direction order on the same host. Each traversal can use up to 335,462,400 integration steps plus 41,932,800 steps to generate the startup commands. The command generator and the final integration must agree on every step through handoff or an earlier stop. The solver preserves the full and abbreviated trace hashes, sampled speeds, motion under each motor command and the interval accounts. The scorer reconstructs the commands, impulse, work, changes in stored energy, interval joins and grades.

Publish the SHA-256 of `reports/common-drive-mounts.json` before starting confirmation. Pass that value as `--choice` to the [confirmation runner](../scripts/workshop/drive_verified.py) for the same five stages. The checkout includes the [paired startup controls](#why-we-replayed-64-additional-controls) required by the runner.

```sh
CHOICE=ae0df81acdfdbf331b2f38bbdae7c53dd8479af8dd4500d9a53385a7ca3a1197
for stage in measure repeat record verify check
do
    python scripts/workshop/drive_verified.py "$stage" --root runs/common-drive --choice "$CHOICE" --workers 5
done
```

The runner regrades the entire placement search before accepting a choice. It compares the first 672 ps of all 64 selected calibration starts to their longer continuations. Confirmation adds 1,024 trajectories per traversal, up to 1,032,192,000 integration steps plus 32,256,000 for control.

Four control starts on the Spark reproduced earlier startup measurements exactly. The controls include both signs and time steps, full torque and two-picosecond feedback. Two of the replays extended through three intervals. The check compares the first interval to the saved short run. The four reference hashes and case names digest to `68421e8dc6b04adc7365f49f751453329459a1e55dd77950e95f94c54836acd4`.

### Why the confirmation uses a separate energy check

Two intact wheels at positions 6 and 7 under the 5 fs step exposed a rounding issue in interval three. At position 6, the two calculations differed by 4.73 × 10⁻¹⁷ eV. The positive input was only 1.38 × 10⁻⁷ eV. Dividing turned that difference into 3.43 × 10⁻¹⁰ in relative error, above the checker's 10⁻¹⁰ tolerance. Both values were below the physical limit of 0.005.

The [recorder](../src/nanollm/transmission/torque.py) computes `(kinetic change + final contact) − initial contact`. The [original grader](../src/atompile/angle_tolerance.py) uses `kinetic change + (final contact − initial contact)`. The [new check](../src/atompile/drive_balance.py) requires an exact match to the saved arithmetic, bounds the rounding difference and recomputes the two ratios using the grader's order on a separate copy. It stops if this changes the energy decision. The grader still checks the work, endpoints, balance and every other acceptance condition. Stored readings stay in recorder order.

We kept the calibration, placements and cutoffs fixed. The first 15 completed confirmation groups from the interrupted run stay outside the published sample. Both traversals of every group start fresh in `confirm-balance`. [Regression tests](../tests/test_drive_balance.py) exercise the two original discrepancies, altered readings and a synthetic threshold crossing.

### Why we replayed 64 additional controls

A later check stopped at Ring 94, position 0 at 5 fs. At this mounting the three-interval run must reproduce a previous one-interval run. The original [constant-torque reader](../src/nanollm/transmission/torque.py) multiplies torque by net angle. The [command reader](../src/nanollm/transmission/governor.py) sums torque times each increment, even under constant torque. The two readers also group the kinetic and contact terms differently. On the forward start they reported 38.52145314318506 and 38.52145314318507 eV of net work from the same motion.

We reran all 16 positions, two directions and both grids under constant torque. The [paired calculation](../scripts/workshop/drive_prefixes.py) applies both readers to each short trajectory. It requires exact reproduction of each historical record, including the motion hash. All 64 controls repeated in reverse order on the same Spark. Of these, 17 differed in signed work and 37 in the residual. The largest absolute differences were 7.11 × 10⁻¹⁵ eV in work and 7.22 × 10⁻¹⁵ eV in the residual. No launch changed its decision, positive work, load work or credit.

The [control report](../reports/drive-prefixes.json) gives the paired hashes and each changed number. The [verifier](../scripts/workshop/drive_verified.py) pins this report, checks both energy balances, then requires each long start to match its exact short command record. It only substitutes these expectations for the 64 Ring 94 constant-torque comparisons. All original checks on the 64 selected calibration starts still run separately. The two groups use different commands.

The interruption left 354 completed groups in `confirm-balance`. We keep them under the original simulation identifier and recheck each record during recovery and on the reverse traversal. The solver, inputs, choices, thresholds and scoring stay fixed. The final report records the simulation identifier and the additional validation code separately.

To rebuild the control report in a fresh checkout, set the published copy aside, then run `python scripts/workshop/drive_prefixes.py record --workers 5` and `python scripts/workshop/drive_prefixes.py repeat --workers 5`. Both must give SHA-256 `8e260ff1f3e53f97b1b74c38f83b549ad839e06c6dfa5bf2b845e6f1e8bfd6b6` before measuring the long drives. Use the original Spark environment for exact numerical replay.

## Reuse the matched starts

The **Shaft Trials** [reader](../src/atompile/shaft_trials.py) keeps each physical trial, including a failure to seat. It has separate tables for the five parts, requested starts, measured signals, interval outcomes and matched scores. Each sign of a launch counts once when the two integration grids are compared.

* For a placement policy, show the five geometries and the calibration rows of `starts`. Save the choices before showing the calibration ranking or any confirmation tables. Each selected setting reappears in confirmation.
* For a model that learns from the short trials, keep the even and odd positions separate. Do not treat all longer drives as fresh cases. The first interval of 64 runs repeats the selected calibration motion at 5 fs.
* For a speed controller, only reveal the readings available at the command boundary. `signals` includes travel measured **after** the command. A model that can see that travel has seen the future.

Download the public [Shaft Trials archive](https://huggingface.co/datasets/nicktitterton/atompile/tree/shaft-trials) with `python scripts/download_experiments.py shaft-trials`. For the reader, set `folder` to `artifacts/experiments/shaft-trials` and `digest` to [`7fd75a3d8a97bde170f4eb13a2c8d38e1b9dc71668a357dfab644f26ec9b7cdd`](https://huggingface.co/datasets/nicktitterton/atompile/blob/adbef74a3107a32b1dc2fe2137e1a00ae101a098/manifest.json). To rebuild locally, run both simulation stages above first. The [builder](../src/nanollm/workshop/shaft_archive.py) checks the original controls, both reports, all of the geometry hashes and each interval. Choose a clean destination and retain the manifest digest printed by `build`.

```sh
python scripts/workshop/pack_shafts.py build
python scripts/workshop/pack_shafts.py audit --sha256 "$DIGEST"
python scripts/workshop/pack_shafts.py audit --sha256 "$DIGEST" --verify
```

From a verified folder, reconstruct the measurements and check the rankings with the Python package. This works without a GPU or the original CAD checkout.

```python
from atompile import shaft_trials as shafts

db = shafts.evidence(folder, sha256=digest)
print(shafts.replay(db))
shapes = shafts.library(db)
for start, trial, signals, slots in shafts.records(db, "calibration"):
    release, row = shafts.recover(trial, signals)
    gears = shafts.assembly(shapes, start, release)
    if gears is not None:
        print(start["drawing"], start["id"], len(gears.z), trial["faults"])
        break
```

`gears.initial` gives the atom positions in Å. `gears.bonds` indexes the combined array with the driver first. `row` contains the saved readings and hashes of the full motion. With the native kernels installed, use `shaft_archive.simulate(shapes, start)` from `nanollm.workshop` to integrate one calibration start. For a confirmation start, supply the frozen mapping `shafts.plans(db)["calibration"]["selection"]` as the third argument.

### Checks before publication

The first export test caught a 16-bit limit on step counts. Both step columns now use 32 bits and have a test covering 1,612,800 steps. On the Spark the table conversion preserved all 48,397 atoms across five distinct parts and all 256 combinations of drawing, position, step and sign at the original placement. Rebuilding the rotor pairs from those columns reproduced the published startup records on Move 42 forward at position 2 with feedback and Ring 94 in reverse at position 7 with full torque. Both controls ran at 5 fs. The second continued through three intervals. These are development checks using earlier measured starts.

## Can we take more mass out?

[Light Drive](light-drive.md) keeps the Move 42 mount, the brake, both integration grids and all 32 signed starts. Each of five search methods supplies a 121,998.151 Da pair. For this comparison we also require each design to pass a separate flexible twist and unloading test.
