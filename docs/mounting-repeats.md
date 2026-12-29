# How much does the recommended mounting depend on the simulation?

A [comparison of 20 and 5 fs steps](shims.md#what-changed-when-we-reduced-the-step) changed the set of best mountings on 70 of 128 training installations. In 19 cases none of the original winners was still best. Two questions remain.

1. If we choose a mounting with a 5 fs limit, what does that choice cost at 1.25 fs?
2. If we give the machine three times as long to run, do the same failures appear? A motor may come up to speed late. A tooth that hit a force limit cannot undo that event.

The [follow-up plan](../configs/mounting-repeats.json) was written after the first comparison. It keeps all 128 training installations and reuses the first 64 for the longer test. It excludes the separate Shims test set and all model predictions. The original Shims policies train only on their original labels. Repeated measurements here are for studying the simulator and for future training.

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
