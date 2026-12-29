# How much does the recommended mounting depend on the simulation?

A [comparison of 20 and 5 fs steps](shims.md#what-changed-when-we-reduced-the-step) changed the set of best mountings on 70 of 128 training installations. In 19 cases none of the original winners was still best. We tested two questions.

1. If we choose a mounting with a 5 fs limit, what does that choice cost at 1.25 fs?
2. If we give the machine three times as long to run, do the same failures appear? A motor may come up to speed late. A tooth that hit a force limit cannot undo that event.

The [follow-up plan](../configs/mounting-repeats.json) was written after the first comparison. It keeps all 128 training installations and reuses the first 64 for the longer test. It excludes the separate Shims test set and all model predictions. The original Shims policies train only on their original labels. Repeated measurements here are for studying the simulator and for future training.

[Download Mounting Repeats](https://huggingface.co/datasets/nicktitterton/atompile/tree/mounting-repeats) · [Read the measurements](../reports/mounting-repeats.json) · [Try the training labels](#check-the-labels-without-a-model) · [Check the two-attempt rule](#did-the-benefit-survive-refinement)

## What changed at a smaller step?

**Picking among the best mountings at 5 fs lost 0.01619 points of joint score at 1.25 fs on a 0–1 scale.** The 90% interval was 0.01123 to 0.02174. This is the score gap to a designer who could see the finer results before choosing. The identity of the best choice changed often. At 60 of 128 installations the set of best letters changed. At 12, **every** earlier winner fell behind.

The Spark measured 18,240 new launches and 10,968,184,254 integration steps. The [paired report](../reports/mounting-repeats.json) preserves seven comparisons. The two rightmost columns count starts whose pass decisions changed. Each counts identical physical starts once. The loss treats tied letters equally as the installer would see them.

| Choose at | Check at | Sites | No common winner | Mean score lost (90% interval) | Speed changes | Torque changes |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 20 fs | 1.25 fs | 128 | 16 | 0.03202 (0.02112–0.04417) | 110 / 3,048 | 393 / 3,048 |
| 5 fs | 2.5 fs | 128 | 14 | 0.02724 (0.01692–0.03939) | 72 / 3,048 | 296 / 3,048 |
| 5 fs | 1.25 fs | 128 | 12 | 0.01619 (0.01123–0.02174) | 74 / 3,048 | 315 / 3,048 |
| 2.5 fs | 1.25 fs | 128 | 7 | 0.01952 (0.01213–0.02801) | 54 / 3,048 | 249 / 3,048 |
| 5 fs over 48 pitches | 1.25 fs over 48 | 64 | 7 | 0.02375 (0.01086–0.04077) | 90 / 1,512 | 98 / 1,512 |
| 5 fs over 16 pitches | 5 fs over 48 | 64 | 10 | 0.03371 (0.01844–0.05245) | 109 / 1,512 | 180 / 1,512 |
| 1.25 fs over 16 pitches | 1.25 fs over 48 | 64 | 7 | 0.03188 (0.01949–0.04733) | 119 / 1,512 | 168 / 1,512 |

All comparisons cover 16 pitches unless stated otherwise. The choice made at 2.5 fs actually had a slightly larger mean loss at 1.25 fs than the choice made at 5 fs. These results give no reason to treat the finest panel as ground truth.

The corrected action E had the highest mean score in all six panels. Its gain over the corresponding fixed action B at 1.25 fs was 0.03613 (0.00977 to 0.06348) over 16 pitches. Over 48 pitches it was 0.03027 (−0.00488 to 0.06445) on the smaller panel. This supports looking at the effect of a particular change across installations, even where picking the individual winner is uncertain.

### Which outcomes are safe to reuse?

**538 of 6,144** action and start combinations disagreed at least once between 5, 2.5 and 1.25 fs over 16 pitches. Of these, 438 were torque starts. There was a shared winner on 107 of 128 sites. Only 23 sites had a mounting passing every start at all three steps.

Adding the 48-pitch checks on the 64 eligible sites gave 509 disagreements in 3,072 entries. Of these, 324 were torque starts. There was a common winner on 47 sites and a consistently complete mounting on 11. These counts include duplicate action letters. Use the [label mask](#build-training-targets-from-agreement) and [group all copies](installation-groups.md) before splitting.

## Which starts repeat?

At each installation use the same [three base mountings and their corrections](shims.md#what-the-installer-can-change). Run both drives from rest and in motion, forward and backward. Do not change the machine between starts. A correction rounds to zero at two of the installations. At those two sites each letter still gets a score, but a duplicate launch is only integrated once.

| Panel | Training IDs, inclusive | Nominal pitches | Maximum step, fs | Distinct starts | Source |
| --- | --- | ---: | ---: | ---: | --- |
| train | 4–131 | 16 | 20 | 6,096 | Shims training subset |
| resolution | 4–131 | 16 | 5 | 6,096 | Original paired check |
| half | 4–131 | 16 | 2.5 | 6,096 | New |
| quarter | 4–131 | 16 | 1.25 | 6,096 | New |
| long | 4–67 | 48 | 5 | 3,024 | New |
| deep | 4–67 | 48 | 1.25 | 3,024 | New |

This gives **18,240 new launches** and 12,192 earlier ones. Each site has six possible commands and eight starts. Use the installation number for splitting and resampling. A repeat or an action that happens to describe the same machine contributes no additional independent installation.

## How to decide whether a change matters

Take the letters with the highest [joint score](two-drives.md#what-counts-as-a-win) at 5 fs. At 1.25 fs, average the scores of just those letters and subtract this average from the highest score available at 1.25 fs. For example, if two letters tied at 5 fs and their new scores are 1 and 0.375, the loss is 0.3125. Even when one letter stays best, a user breaking the tie at random risks a worse score.

The primary estimate averages this loss over 128 installations. A paired bootstrap resamples entire installations 8,192 times and uses the 5th and 95th percentiles. Inspect changes to individual torque launches, the all-eight requirement and which corrected mountings helped. Compare 16 and 48 pitches only on common sites. The finest step is another approximation within a rigid force model.

### Separate a slow start from a later failure

The [runner](../src/nanollm/workshop/mounting_repeats.py) observes the long torque runs before it discards their full trajectories. In each one, look at the signed output angle from 8 to 16 nominal pitches and from 24 to 48. Interpolate the angles linearly between adjacent integration samples at each boundary. Divide the angular change by the commanded displacement in the same window. A value of 1 means the output kept up. Values between 0.9 and 1.1 inclusive meet the late-speed requirement.

Record the first sampled crossing of each of three limits, including a violation at the starting pose. The shaft reaction must stay at or below 8 nN, the closest pair at or above 0.68 contact diameters, and absolute phase error at or below 0.30 teeth. A missing window remains missing if the shaft stops early.

The two windows share a trajectory. The independent 16-pitch run rounds the step count separately from the longer run, so its early motion can differ. A window alone cannot tell us that a machine passed all the other checks.

## Do small changes in the step also change the motion?

A machine can narrowly miss a limit even if its trajectory scarcely changes. Alternatively, two numerical runs can agree on the final decision and differ on the force or useful work. Use the [continuous measurements](../scripts/workshop/step_response.py) to check both possibilities. These comparisons are exploratory. They use the same training installations as the main report. No new simulations or tests of a model enter them.

1. Match each distinct physical launch, including failures. Check the mounting, starting tooth, direction, initial phase, load, contact scale, ramp and time grid. Count duplicate action letters once.
2. Compare the work at the brake, peak reaction, minimum clearance and worst phase error on launches that finish both runs. For torque, include the output speed relative to target over the full run and its second half. Check the subset that changed pass decision separately. A stopped launch contributes to counts and has no full-duration comparison.
3. For launches that finish at all three steps of 5, 2.5 and 1.25 fs, compare adjacent changes on the same sample. For example, `101` means a pass at 5 fs, a failure at 2.5 fs and a pass at 1.25 fs. A single refinement would have missed the second reversal.

The original [20 to 5 fs check](shims.md#what-changed-when-we-reduced-the-step) already shows a spread. All 3,048 distinct torque starts finished both runs. Across those starts the median absolute change in late speed was **1.44 percentage points of target**. Among the 416 with a changed verdict it was **4.10 points**. The corresponding medians for peak reaction were 0.22 and 1.81 nN, and for brake work 0.31 and 0.84 eV. Several checks can fail together. The larger changes among starts with different verdicts do not establish which measurement caused each reversal.

### Compare the same 8 pitches twice

At each of the two step limits with long runs, compare pitches 8 through 16 from the short torque measurement with pitches 8 through 16 from the long one. This holds the observation interval fixed. Changes in this statistic cannot be attributed to wear or to what happens after pitch 16.

The integrator uses an even number of steps. To cover time $T$ at a requested maximum step $h$, it uses $n = 2\lceil T/(2h)\rceil$ steps of $T/n$. Tripling the duration can give $3n$, $3n-2$ or $3n-4$ steps. The report separates three cases.

| Key | What changed |
| --- | --- |
| `same_step` | Exactly three times as many steps with the same stored step size |
| `roundoff` | Three times as many steps but division yields different floating-point step sizes |
| `different_count` | Fewer than three times as many steps. The long run interpolates angles where a boundary falls between samples. |

For each group, compare the signed speed with the target and check for a change in whether it fell between 90% and 110%. Compare sampled crossings of the contact, force and phase limits through pitch 16. `over_1e_10` counts speed differences above $10^{-10}$ of target, a reporting tolerance for the two arithmetic paths. The groups contain different installations. Their relative sizes and differences describe this solver and these inputs.

With the base reader and the Hub extra, the following uses `games`, `measurements` and `windows` on the training split.

```sh
python scripts/workshop/step_response.py --download --out steps.json
python scripts/workshop/step_response.py --verify steps.json
```

### How often did a pass change twice?

All 3,048 distinct torque launches finished at each of the three finer settings. Of the launches that passed at 5 fs, **59 failed at 2.5 fs and passed again at 1.25 fs**. Another 56 changed from failure to pass and back. At prescribed speed these counts were 16 and 10. This is why a single comparison can undercount uncertainty.

The [continuous measurements](../reports/step-response.json) link each pair of pass decisions to the motion. Between 5 and 1.25 fs, 315 torque starts changed verdict. Of those, 237 missed the late-speed requirement in the failed run, 156 exceeded the support limit and 123 violated clearance. Several can apply to the same start.

| Absolute change from 5 to 1.25 fs, 16 pitches | Median over all 3,048 torque starts | Median on the 315 that changed verdict |
| --- | ---: | ---: |
| Late speed, percentage points of target | 0.97 | 3.85 |
| Peak reaction, nN | 0.028 | 1.452 |
| Brake work, eV | 0.225 | 0.832 |

The [brake calculation](brake.md) also separates work at uniform output speed from the contribution of speed variation. Its torque values come from actual shaft travel.

### Did a longer run just give the motor time to settle?

Both slow starts and new failures appeared. In the same 48-pitch run at 1.25 fs, 207 of 1,512 torque starts missed the speed band over pitches 8–16 but met it over pitches 24–48. Another 177 moved out of the band. At 5 fs the counts were 231 and 183. At the finer step, 198 starts first crossed the 8 nN reaction limit after pitch 16, 202 first crossed the clearance limit late and seven first crossed the phase limit late. One launch may cross several limits.

Even when examining **only pitches 8–16**, separately rounding the short and long time grids can change the verdict. At 1.25 fs, all 456 torque starts with exactly the same step agreed on the speed band. Among 144 with the same proportional step count but a rounding difference in step size, one changed band. Among 912 with a different proportional count, 87 changed band. This is a reason to compare windows within each long trajectory. Changing a stopping time can change the simulated past if the grid depends on the requested duration.

## Repeat the measurements

Start with the [build instructions](../AGENTS.md#checks) and the original training and [resolution](shims.md#are-the-training-verdicts-stable-at-5-fs) receipts. The exact comparison checks the earlier ordered digests and the numerical build, including the compiled kernels. For the cold start it allows only [the recorded verifier correction](two-drives.md#why-two-verifier-versions-appear-in-the-receipts).

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/workshop/mounting_repeats.py plan
for panel in half quarter long deep
do
  python scripts/workshop/mounting_repeats.py "$panel" --workers 4
  python scripts/workshop/mounting_repeats.py "$panel" --verify
done
```

Each new installation has an atomic, checksummed receipt in `runs/mounting-repeats`. Repeating a command reuses verified installations. The read-only check reconstructs the physical inputs and grades, checks that every new measurement references the same pair of earlier receipts, and compares the long-run measurements to the solver summary. It does not recover the transient trajectory or independently prove the first crossing time.

## Is a second try still useful after a finer check?

The [two-attempt comparison](../scripts/workshop/mounting_retry.py) asks what an installer could achieve with a simple rule. We added it after seeing the original 20 and 5 fs training panels and the Shims test results, while the longer training repeats were still running. This is an exploratory diagnostic on training data. It leaves the primary loss estimate unchanged.

1. Exclude training sites 4–131, including every repeat. On the other 1,408 training sites, choose the letter with the highest mean joint score. Then find the second letter that would maximize the mean of the better score at each site. Break ties in alphabetical order.
2. On a repeated installation, test the first mounting under all eight starts. Stop if all pass or the second mounting is physically identical. Otherwise test the second under all eight starts. Keep it only if it scores strictly higher. Retain the original on a tie. Neither machine changes between starts.
3. Freeze that choice. At a finer step or longer duration, compare the chosen machine with the first machine at the **same** installation. A negative gain is possible. Keep lost passes and newly successful ones. Each record gives the number of launches this rule would request from scratch. The analysis reuses observations and makes no new calls to the solver.

**The rule picked E, then A.** In the 1,408-site fit, E alone averaged 0.40736 and the two attempts averaged 0.45583. D on a second attempt would have given 0.45095. The rule always knows the measured errors for E. A has a fixed mounting.

| Choose on the 128 sites at | Retries | Switched to A | Gain at selection | Gain at 5 fs (90% interval) | Passed all eight at 5 fs |
| --- | ---: | ---: | ---: | ---: | ---: |
| 20 fs | 121 | 24 | +0.03613 | +0.02734 (+0.01172 to +0.04492) | 14 |
| 5 fs | 119 | 24 | +0.04102 | +0.04102 (+0.02295 to +0.06104) | 16 |

At 5 fs, E alone passed every start on nine sites. Among the 24 switches made at 20 fs, 15 were better, three worse and six tied at 5 fs. The 5 fs row uses the same scores to choose and evaluate the switch. To see how much of its apparent gain survives an independent calculation, focus on **choosing at 5 fs and checking at 1.25 fs**, over the same 16 pitches, followed by the 48-pitch comparison on the common 64 sites. Resample whole installations, with both machines and all repeat conditions together. A small step is still an approximation.

```sh
python scripts/workshop/mounting_retry.py --original --download
```

The command above reads only `games/train` and `games/resolution` from Shims. The full comparison also needs `games/train` from Mounting Repeats. `apparent` is the gain at selection, `gain` the gain after remeasurement and `shift` their paired difference. `left_on_table` is the loss relative to choosing the winner of the same pair in hindsight. `ceiling` gives the remaining average gap to the best of all six letters in hindsight.

### Did the benefit survive refinement?

**Yes over 16 pitches.** On the 128 training installations, choices made at 20 fs and 5 fs both retained a positive average gain at 1.25 fs. In each case the estimated gain decreased by 0.00537. The change was smaller than the original gain, meeting the [rule for starting Rebuild](rebuild.md#when-is-a-second-try-worth-training-for).

| Choose E or A at | Independent check | Sites | Gain when chosen | Gain after checking (90% interval) | Complete with E → with retry |
| --- | --- | ---: | ---: | ---: | ---: |
| 20 fs | 16 pitches, 1.25 fs | 128 | +0.03613 | +0.03076 (+0.01465 to +0.04883) | 9 → 14 |
| 5 fs | 16 pitches, 1.25 fs | 128 | +0.04102 | +0.03564 (+0.01807 to +0.05491) | 9 → 15 |
| 20 fs | 48 pitches, 5 fs | 64 | +0.02148 | −0.01172 (−0.03125 to +0.00195) | 7 → 6 |
| 5 fs | 48 pitches, 5 fs | 64 | +0.03418 | +0.00098 (−0.02246 to +0.02539) | 7 → 7 |
| 20 fs | 48 pitches, 1.25 fs | 64 | +0.02148 | +0.01270 (−0.00195 to +0.03125) | 5 → 6 |
| 5 fs | 48 pitches, 1.25 fs | 64 | +0.03418 | +0.02148 (+0.00098 to +0.04492) | 5 → 7 |

Over 48 pitches, a choice made at 20 fs produced opposite signs at the two test resolutions, and both intervals included zero. This [training control](../reports/mounting-retry.json) supports trying a second design in the short experiment. It gives limited evidence about endurance. It measures a simple rule. No language model produced the second choice.

To check all twelve comparisons against public training tables, run the following after installing the Hub extra.

```sh
python scripts/workshop/mounting_retry.py --download --verify reports/mounting-retry.json
```

## Build training targets from agreement

The [reader](../src/atompile/mounting_labels.py) matches on the installation, six machines, candidate indices and prompt. It produces a `short` target for all 128 sites and an `extended` target for the first 64. The short target uses 5, 2.5 and 1.25 fs over 16 pitches. The extended target adds both 48-pitch panels. The original 20 fs measurement remains available for comparison. Neither target uses it.

- `agreement` is a six-by-eight array. A value of 1 means the start passed in every included run, 0 means it failed in every run, and −1 marks disagreement. Mask −1 when learning only from consistent examples.
- `minimum` and `maximum` are the lowest and highest joint scores actually seen for each mounting. A componentwise vote over starts can describe a game that never occurred.
- `winners` lists all letters tied for best in **every** included panel. An empty list is a valid outcome. A missing extended target means the site has no longer runs.

With the original paired records and the four repeat panels, use the [report builder](../src/nanollm/workshop/repeat_report.py) to check the inputs, recompute the original diagnostic and recover all seven comparisons.

```sh
python scripts/workshop/repeat_report.py
python scripts/workshop/repeat_report.py --verify
```

## Check the labels without a model

With the [base reader and Hub extra](data.md#install-just-the-reader) and a guide containing Mounting Repeats, the following needs only `games/train`, `labels/train` and `windows/train`. It reconstructs every target from the games, verifies the separate physical starts and recovers the paired comparisons. Once downloaded the tables work offline.

```sh
atompile mounting-repeats --download
atompile mounting-repeats --site 4 --mounting E --json
atompile mounting-repeats --site 4 --mounting E --request site-4.json
nanollm drives artifacts/site-4 --request site-4.json
```

The middle commands show each score and the measured pass decisions. The question mark in the text view means the included runs disagree for that letter and start. The JSON also includes the individual speed windows, first crossings and input geometry. The request carries the exact installation and machine to the [drive simulator](two-drives.md#change-the-teeth-or-mounting). Its default 5 fs, 16-pitch mode corresponds to `resolution`. Use `--panel refine` for `half` or `--panel endurance` for `long`. To run the 1.25 fs panels use the research commands above.

### Rebuild the training supplement

The [builder](../src/nanollm/workshop/repeat_archive.py) stores the two finished rotors, games, derived labels, long torque windows, measured launches and 640 checksummed receipts. It includes only the paired training files from Shims. The data check uses the manifest digest printed by the builder. It reconstructs the measurements from a new copy of the receipts and compares all six tables.

```sh
python scripts/workshop/pack_repeats.py build
python scripts/workshop/pack_repeats.py audit --sha256 "$RELEASE"
python scripts/workshop/pack_repeats.py audit --sha256 "$RELEASE" --verify
```
