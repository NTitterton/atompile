# Which mounting changes mattered?

Two permanent S8–H16 transmissions won [validation](permanent.md#which-machine-won-validation). Both kept the original S8 driver and used cut 059 on the follower. The winner from GPT-OSS self-play changed three mounting settings relative to the best starting machine. Test each change in the presence and absence of the other two.

| Setting | Starting winner | Self-play winner | What changes |
| --- | ---: | ---: | --- |
| Shaft span | 82.10 Å | 81.50 Å | The centers move 0.60 Å closer |
| Axial offset | −2.00 Å | −5.75 Å | The follower moves 3.75 Å along the shaft in the negative direction |
| Register | 0 | 5 | A different follower tooth starts at the mesh |

The [plan](../configs/mounting-changes.json) follows the earlier validation, nominal example and first repair comparison. At the time we specified this analysis the main [Fixed Gears](permanent.md#evaluate-without-further-edits) launches had run and the endurance tests were in progress. We reuse the 192 test installations. A successful mixed mounting on these tests would need a fresh panel before any claim that it performs better.

## Measure all eight combinations

Use three digits in span, axial, register order. A one means the setting came from the self-play winner. For example, `100` uses the narrower span at the original axial offset and register. The **000** and **111** endpoint observations already exist. The six other builds require 4,608 new launches. Use the same rigid rotors, mounting errors, load, speed, tooth draws and 5 fs timestep as the endpoints. A failure to seat earns zero.

## How to separate the changes

Start at 000 and change one setting at a time until reaching 111. In the order span, axial, register, the axial contribution is the score at 110 minus the score at 100. When axial comes first its contribution is 010 minus 000. The two can differ. Calculate all six orders, splitting the total score change according to the average contribution of each setting. The three contributions must add to the difference at **each installation**. Also show all four possible changes for each setting so that an average does not hide a reversal.

Repeat for passing all four starts, the fraction of starts that pass, and the mean credited work fraction including failures. Use the original 8,192 bootstrap samples of whole installations for 90% intervals. These intervals cover sampling variation in the operating conditions. They do not cover new model training runs, different teeth or the effects of testing several changes.

For the separate energy comparison, keep a given start only if **every mounting** passed it. Compare the total supplied energy, useful work at the load and their ratio with an identical set of starts throughout. A low pass count can make that subset small and unrepresentative.

## Reproduce the six mixed builds

Start in the [training checkout](../AGENTS.md#checks) on the computer used for the [original 5 fs measurements](permanent.md#reproduce-the-choice). Keep the original simulator libraries. `plan` needs only the committed selections and the training dependencies. `run` needs the saved original panel. It will resume a partially recorded study.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python scripts/workshop/mounting_changes.py plan
python scripts/workshop/mounting_changes.py run --workers 3
python scripts/workshop/mounting_changes.py run --verify
```

The [runner](../scripts/workshop/mounting_changes.py) checks the recorded platform, library digests and simulator source of the two endpoints against the new simulations. The CPU verification command can read these measurements on a second machine.

### Recover the effects

Supply the manifest SHA-256 of Fixed Gears as `FIXED`. The [analysis](../src/nanollm/workshop/mounting_effects.py) reads only its `evaluations` test table. The new mixtures have their own candidate numbers. Match them to the endpoints by installation and the saved build definitions.

```sh
python scripts/workshop/mounting_scores.py --fixed-sha256 "$FIXED"
python scripts/workshop/mounting_scores.py --fixed-sha256 "$FIXED" --verify
```

In the output, `attribution.score.settings.axial.changes` contains the four changes in mean score due to moving the follower along its shaft. Each edge is labeled with the before and after settings. The separate `range` spans those four estimates. The `interval` on the average contribution comes from resampling complete installations. The common energy calculation skips draws containing no common passes and reports the number of draws retained.

### Check an archive

The [Mounting Changes tables](../cards/mounting-changes.md) follow the Fixed Gears schema. They contain only the six additional machines. The same ID on both sides denotes the same installation, while candidate indices refer to different machines. Use `labels` to identify a mounting.

When building from raw records, run the first command. An external reader needs just the second command, with `MOUNTINGS` set to the new manifest digest and `FIXED` set to the parent digest.

```sh
python scripts/workshop/pack_mountings.py build --fixed-sha256 "$FIXED"
python scripts/workshop/pack_mountings.py audit --fixed-sha256 "$FIXED" --sha256 "$MOUNTINGS" --verify
```
