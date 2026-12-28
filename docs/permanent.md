# Keep one machine from GPT-OSS self-play

For a builder who must make one transmission before knowing its load, a useful result of training would be a single robust design. Can we take one of the **twelve machines that finished self-play**, leave it unchanged and outperform the best starting machine on new installations?

The [repair study](repair-training.md#compare-successive-edits) gives a trained model two attempts to revise a failing installation. Here the language model has finished its work before validation. We compare the transmitted work of fixed, fully specified machines. This is a test of the whole search process, including candidate selection. It cannot separate memorization, exploration and learning from rewards. The [matched search](controls.md) tests the effect of updating the designer.

## Where the machines came from

The twelve lanes of [GPT-OSS-120B self-play](../reports/repair-league.json) started with two copies each of the [six Rivals designs](../configs/rivals.json). A learned opponent chose a different installation from 32 offers per lane and round. The model saw the four launch measurements and sampled four commands. Each lane kept the best machine including its parent. After 5,760 training launches, **all twelve had the intact eight-tooth driver and cut 059 on the sixteen-tooth follower**. That pair already appeared in the starting machines. The [earlier menu experiment](joint-design.md#what-changed-on-the-112-reserved-requests) also saw it do well.

The open question is where to mount those parts. Final shaft spans ranged from 79.875 to 82.35 Å, axial offsets from −6.9 to 6.9 Å. Some builds start the follower at a different tooth. The [protocol](../configs/permanent.json) fixes the following comparisons after seeing the training results and earlier Rivals validation results. Both selection stages and the primary test use fresh draws.

## Select the machines

On 24 common independent installations at 10 fs, start each pair forward and in reverse, once at speed and once from rest in each direction. A failed launch earns zero. Each installation scores half the mean and half the minimum of the four credited work fractions. Select the highest mean over installations, breaking ties by original order.

| Group | Eligible machines | Question |
| --- | ---: | --- |
| Trained | All twelve final designs | Which build would we take from the whole run? |
| First six | One lineage from every starting design | How much depends on using a larger shortlist? |
| Original | Six starting designs | How well could we do by selecting before training? |
| Rule | Opening 5 alone | How well does the existing 059 design at 81.6 Å span, −4 Å axial and register 0 do? |

As a separate experiment, adjust the trained winner, original winner and rule with the same search budget. Keep the tooth cuts and register. Try all combinations of the three span settings (unchanged or ±0.23 Å) and three axial settings (unchanged or ±0.92 Å). Clip at the limits, deduplicate and compare on **another 24 installations**. The original center remains an option. Credit any gains here to the grid search.

### Which machine won validation?

**The best self-play design and the best starting machine used the same teeth.** Both have an intact driver and cut 059 on the follower. Self-play selected a smaller span and moved the follower along its axis and around its shaft. Its winning design came from lane 4, counting from zero. Expanding the list from the first six to all twelve did not change that choice.

The first panel required 1,728 launches and the second 2,592. Columns two and three below score the same unadjusted machines on different sets of 24 installations. Compare columns three and four to see how much the mounting search helped on the second panel.

| Machine | First panel | Second panel before adjustment | Second panel after adjustment | Span, axial offset in Å and register before → after |
| --- | ---: | ---: | ---: | --- |
| Self-play | 0.57236 | 0.58159 | 0.62271 | 81.50, −5.75, 5 → 81.27, −5.75, 5 |
| Original | 0.52215 | 0.53029 | 0.53992 | 82.10, −2.00, 0 → 82.10, −1.08, 0 |
| Rule | 0.43837 | 0.52172 | 0.60924 | 81.60, −4.00, 0 → 81.60, −4.92, 0 |

We [committed these choices](../reports/permanent-selection.json) before running the evaluation panels. There are nine roles and eight distinct builds. Both hosts recovered the same winners and selection digest. The apparent gains on the panels used for selection can overstate the benefit on new installations.

```sh
PERMANENT=d14e6a7475d2713b9f011a8c5c582bcc91fa834840d9673b11da84610ed261ae
```

## Evaluate without further edits

Publish the selections first. Compare all machines on **192 fresh installations** at 5 fs. The primary result is trained minus original with **neither machine adjusted**. Report the mean paired difference in score with a 90% interval from 8,192 bootstrap draws over installations. Separately check how many launches and complete installations passed, and how much energy reached the load where both passed. Compare with the fixed rule, the six-candidate run and the adjusted machines. Also restore intact teeth on both mountings of the trained winner.

Check the first 24 installations at 2.5 fs and the first 32 over three output turns. The separate set of 48 harder installations comes from the already [committed Rivals testers](../reports/rivals-selection.json). These common challenges test transfer to an existing opponent. All tests use the [same operating ranges](rivals.md#one-round-in-the-workshop). These are simulations of rigid rotors at prescribed input speed.

The [mounting comparison](mounting-changes.md#what-worked) reused the 192 primary installations. Each single change lowered the score. Narrowing the span and moving the follower along its shaft together brought the number of complete installations from 124 to 146. Changing the register as well brought it to 149.

## Which machine worked on new installations?

**The fixed machine from GPT-OSS self-play passed all four starts in 149 of 192 installations. The best starting machine passed 124.** In the [paired comparison](../reports/permanent.json), the self-play design completed 36 installations that the starting machine missed, and missed 11 that the starting machine completed. The gain was 13.02 percentage points, with a 90% interval from 7.29 to 18.75 points.

Both machines used the same tooth cuts. The search changed their mounting. The difference in the primary score was **+0.11301** [0.08723, 0.13775]. The self-play choice scored higher in 169 installations and lower in 23. Selecting from only the first six candidates gave the same build. The [separate controls](controls.md) test whether keeping successful proposals alone could explain the result.

| Machine | Score | Mean credit | Passes out of 768 | All four out of 192 |
| --- | ---: | ---: | ---: | ---: |
| Self-play | 0.57774 | 0.63140 | 708 | 149 |
| Original | 0.46473 | 0.53278 | 657 | 124 |
| Rule | 0.46545 | 0.52887 | 632 | 122 |
| Self-play after adjustment | 0.59823 | 0.63443 | 722 | 162 |
| Original after adjustment | 0.44749 | 0.51028 | 645 | 123 |
| Rule after adjustment | 0.54462 | 0.60381 | 686 | 139 |
| Self-play mounting, intact teeth | 0.00044 | 0.00088 | 1 | 0 |
| Adjusted self-play mounting, intact teeth | 0.00047 | 0.00093 | 1 | 0 |

**Why did more starts pass?** The trained mounting exceeded the support force limit on 20 launches, down from 109. Clearance failures increased from 26 to 44, and 21 launches exceeded the phase limit, up from zero. One launch can miss several limits. The trained design gained 11 passes forward at speed and lost one in reverse at speed. It gained 22 and 19 from rest. Replacing the edited follower with the intact one at the same mounting caused 286 collisions.

**Did the extra grid search help?** Moving the trained shafts another 0.23 Å closer led to 13 more complete installations. It was a tradeoff. Scores rose in 39 installations and fell in 153. The mean change of +0.02049 [−0.00176, 0.04355] includes the benefit of avoiding failures. On 683 common passes the load received 67.66% of supply, down from 68.83%. Adjusting the rule helped it catch up. The adjusted self-play build still led the adjusted rule by 0.05362 [0.02704, 0.08077].

### Check the headline numbers in Python

Use the [installed reader](data.md#install-just-the-reader) and Hub client in any writable directory. This example fetches two tables, their manifests and credits. They take 2,194,855 bytes in a new directory. Rerun it offline once you have those files. To require a local copy, add `verify=True` to `tables.obtain`.

The test split contains the primary experiment and three follow-ups. Keep IDs beginning with `test.` and use the labels on each candidate to find the two **unadjusted** selections. Match launches by installation and starting condition. Keep failures when counting successful installations. Only restrict to shared passes for the separate ratio of total brake work to total supply. Supply includes released stored energy.

```python
from math import fsum
from pathlib import Path
from atompile import tables
from atompile.snapshot import Snapshot

parts = [("panels", "test"), ("measurements", "test")]
info = tables.obtain("fixed-gears", tables=parts, limit_mb=3)
data = Snapshot(Path("artifacts/tables/fixed-gears"), sha256=info["manifest"])

def main_rows(name):
    for batch in data.batches(name, "test"):
        for row in batch.to_pylist():
            if row["id"].startswith("test."):
                yield row

machines = ("trained", "original")
labels = {(p["id"], p["candidate"]): p["labels"] for p in main_rows("panels")}
starts = {name: {} for name in machines}
for row in main_rows("measurements"):
    for name in machines:
        if name in labels[row["id"], row["candidate"]]:
            key = (row["id"], row["case"])
            assert key not in starts[name]
            starts[name][key] = row

assert starts["trained"].keys() == starts["original"].keys()
cases = ("warm_forward", "warm_reverse", "cold_forward", "cold_reverse")
assert set(starts["trained"]) == {(f"test.{i:04}", c) for i in range(192) for c in cases}
shared = [k for k in starts["trained"] if all(s[k]["admissible"] for s in starts.values())]
print(len(shared), "shared passes")
for name, group in starts.items():
    failed = {k[0] for k in group if not group[k]["admissible"]}
    rows = [group[k] for k in shared]
    work = fsum(x["load_work_ev"] for x in rows)
    supply = fsum(x["positive_work_ev"] + max(0, -x["delta_energy_ev"]) for x in rows)
    print(name, 192 - len(failed), "complete", f"{work / supply:.2%}", "delivered")
```

The expected output is `626 shared passes`, `trained 149 complete 68.90% delivered` and `original 124 complete 62.08% delivered`. This calculation audits the measured outcomes. Use the [exported requests](#inspect-one-installation) to integrate trajectories again.

### Inspect one installation

[Compare the two machines at the same loads](../examples/assembly/installations.html). Open the downloaded file and choose a point. The horizontal axis gives the score for B and the vertical axis for A. The installation list includes all points, even when two are exactly on top of each other. The nine comparisons cover eight distinct machines. Choose a panel to repeat the comparison at a smaller step, over three turns or under an installation chosen by a tester.

At **test 0000** the load is 744.98 pN nm at 39.77 ps per tooth. The original installation exceeds the support limit twice, going forward at speed and backward from rest. The trained mounting passes all four. Open **Run either machine on a CPU** to save the two requests. Each contains the unrounded starting geometry and the six physical installation fields.

```sh
nanollm repair run-test-0000-a --request fixed-test-0000-trained.json --refine
nanollm repair run-test-0000-b --request fixed-test-0000-original.json --refine
```

On the Mac the installed wheel reproduced all eight 5 fs launch records exactly. The scores were 0.63271 and 0.14183. Another numerical build can give a [different trajectory](fast-turns.md#how-often-does-the-verdict-change). The command always checks a single turn at 5 fs. On the longer and finer panels the downloaded request preserves the machine and operating conditions. Use [the study runner](#reproduce-the-choice) to repeat those simulation settings.

The [builder](../scripts/workshop/installations.py) verifies every score and all 36 paired comparisons, then embeds the conditions and compact measurements. Only displayed work, supply and fractions have reduced precision. Both hosts reconstructed identical files. To repeat this check, first [download the two test tables](#does-this-account-for-the-other-installations).

```sh
python scripts/workshop/installations.py --folder artifacts/tables/fixed-gears --verify
```

### Did the advantage survive longer runs?

The first 24 and first 32 installations also occur in the main panel. Count each installation only once when estimating the effect of changing the machine. The last panel comes from the earlier Rivals testers. These challenging installations are a separate check with a different distribution.

| Test | Self-play complete | Original complete | Adjusted self-play complete | Score difference without adjustment, 90% interval |
| --- | ---: | ---: | ---: | ---: |
| Half the timestep | 22/24 | 17/24 | 21/24 | +0.13758 [0.08226, 0.19741] |
| Three turns | 26/32 | 22/32 | 27/32 | +0.09974 [0.03571, 0.16174] |
| Opponent choices | 15/48 | 1/48 | 18/48 | +0.22577 [0.17436, 0.27850] |

Halving the step changed the pass decision on three of the trained machine’s 96 starts and five of the original machine’s. Extending to three turns cost the trained design six passes and gained one. The original lost four. Even the best adjusted design missed at least one start on 30 of the 48 challenger installations. All of these results use the rigid simulator. In a separate [constant-torque test](fixed-torque.md#what-happened-when-the-motor-could-slow-down), only 10 of the 149 self-play successes survived. That check also changes the cold start and sets minimum throughput. The [stationary load test](#can-the-fixed-design-hold-torque-with-flexible-teeth) asks a different question about tooth deformation.

## Reproduce the choice

Follow [the build instructions](../AGENTS.md#checks) with the training dependencies. Limit CPU Torch and BLAS to one thread per operation. The [runner](../scripts/workshop/permanent.py) reads the public training summary and the previous Rivals selection to recover the designs and the challenge list. No model weights are needed.

```sh
python scripts/workshop/permanent.py nominate --workers 4
python scripts/workshop/permanent.py adjust --workers 4
python scripts/workshop/permanent.py select
python scripts/workshop/permanent.py select --verify
```

Use the published selection digest as `PERMANENT` below. Add `--verify` to any of the simulation steps to check the recorded launch groups without integrating again.

```sh
python scripts/workshop/permanent.py test --sha256 "$PERMANENT" --workers 4
python scripts/workshop/permanent.py refine --sha256 "$PERMANENT" --workers 4
python scripts/workshop/permanent.py endurance --sha256 "$PERMANENT" --workers 4
python scripts/workshop/permanent.py challenge --sha256 "$PERMANENT" --workers 4
```

After all four tests, [reproduce the comparisons](../src/nanollm/workshop/permanent_results.py) from the measurements. A missing installation, altered search result or changed deployment prevents scoring.

```sh
python scripts/workshop/permanent_results.py --sha256 "$PERMANENT"
python scripts/workshop/permanent_results.py --sha256 "$PERMANENT" --verify
```

### Separate reliability from energy delivery

For each design, mean credited work averages the delivered fraction across **all** launches, assigning zero on a failure. To explain a difference we add three contributions, each divided by the total number of launches.

1. On common passes take the difference in delivery.
2. When only the first machine passes, add its delivery.
3. When only the second passes, subtract its delivery.

These three terms sum to the change in **mean credited work**. The primary score also depends on the worst result in each group of four. A single failure can affect both terms of that score. We report common passes and their delivered energy separately, since a gain on this subset alone could coincide with fewer successful starts.

## Use the machine in another study

For a short comparison in the source checkout, use the [original](../examples/assembly/original.json), [trained](../examples/assembly/trained.json) and [adjusted](../examples/assembly/trained_adjusted.json) requests. Each is a complete physical specification. This runs only the starting design and its 5 fs check, with no repair proposals.

```sh
for name in original trained trained_adjusted
do
  nanollm repair "runs/bench-$name" --request "examples/assembly/$name.json" --refine
done
```

### How much energy did one installation deliver?

[Compare three mountings in motion](../examples/assembly/permanent.html). Open the downloaded page in a browser. Choose a start and select **Show peak** under Support force. Switch between mountings to inspect the teeth near that time. The playback uses the same cuts, 15,792 atoms, 925 pN nm load magnitude and 42 ps period per tooth in every run. The shaft settings change. Every start passed the 20 fs and 5 fs checks.

| Nominal machine at 5 fs | Supplied | Delivered | Delivered / supplied | Highest reaction | Four-start score |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 303.91 eV | **181.91 eV** | 59.86% | 6.65 nN | 0.59685 |
| Self-play | **254.55 eV** | 172.80 eV | **67.88%** | **4.64 nN** | **0.67487** |
| Self-play with adjustment | 260.25 eV | 173.24 eV | 66.57% | 6.08 nN | 0.66286 |

**Self-play raised the delivered fraction by using less energy.** Across these four starts the design used 49.35 eV less and delivered 9.11 eV less than the original. Supplied energy counts positive drive work plus any decrease in stored energy on each run. The ratio column divides the totals. The score weights the mean and worst individual ratios equally. These [nominal results](../reports/permanent-example.json) use one starting tooth and no installation errors. Robustness requires the full panels.

To rebuild the comparison, run the following in the checkout with the contact kernels. Every 5 fs trajectory must reproduce its recorded measurements before export. Small numerical differences can prevent this on a different host. The archived playback works without reintegration.

```sh
python scripts/workshop/replay.py reports/permanent-example.json --mounts --out runs/mountings.html
```

### Did the load receive less work because the output slowed down?

**Most of the difference came from smoother motion.** The load is a viscous brake. Its torque magnitude is 925 pN nm at the reference output speed. It takes more work to turn that brake at a varying speed than at a steady speed through the same net angle in the same time. Extra work from speeding up and slowing down still counts as delivered energy in the score.

For each of the nominal launches above, calculate the work at the mean angular rate, then subtract that amount from the brake work. Here are the [sums across the four starts](../reports/permanent-speed.json). The last column measures work the prescribed input absorbs when its torque opposes its rotation. The simulator gives the motor no credit for recovering this energy.

| Mounting | Work at mean speed | Extra brake work from speed variation | Total brake work | Work returned to input |
| --- | ---: | ---: | ---: | ---: |
| Original | 142.08 eV | 39.83 eV | 181.91 eV | 119.73 eV |
| Self-play | 141.75 eV | 31.05 eV | 172.80 eV | 81.30 eV |
| Self-play with adjustment | 141.64 eV | 31.60 eV | 173.24 eV | 86.75 eV |

The unadjusted self-play machine delivered 9.11 eV less than the original. Of that difference, 8.77 eV came from less speed variation and 0.34 eV from less work at the mean speed. The 49.35 eV decrease in supply also includes 38.42 eV less returned to the input and 1.82 eV less added to storage, up to rounding and the measured energy residual. The steady component divided by supply rose from 46.75% to 55.68%. These are results for one installation at prescribed speed. The uniform-speed calculation is a lower bound. It does not establish that a gear can turn uniformly or recover energy from the drive.

#### Recover speed variation from the brake work

Each [integration step](../src/nanollm/gears/trajectory.c) drifts the output for half a step, damps its angular velocity, and drifts again for the other half. Write $h$ for the full timestep, $I$ for the follower's moment of inertia and $v$ for its angular velocity after the first torque kick. The [damping factor](../src/nanollm/gears/dynamics.py) $a=\exp(-\gamma h/I)$ uses the brake coefficient $\gamma$, which is the magnitude of nominal torque divided by nominal angular speed. Convert torque to eV per radian, inertia to eV ps² and time to ps.

* The angular increment is $\Delta\theta=h(1+a)v/2$.
* The brake absorbs $I(1-a^2)v^2/2$, or $K(\Delta\theta)^2/h$ with $K=(2I/h)\tanh(\gamma h/(2I))$.

Let $u_i=\Delta\theta_i/h$ and write $\bar u$ for the mean over steps. With elapsed time $T$, the total brake work splits exactly in the discrete model.

$$
W=K T \bar u^2 + K h\sum_i(u_i-\bar u)^2
$$

The first term needs just the final angle change, time and brake parameters. For a completed run the magnitude of that change is `ratio_fraction` times the requested number of output pitches times radians per pitch. The second term gives the speed variance. Taking the square root of the second term divided by the first gives the standard deviation of the step-averaged angular velocity relative to the magnitude of its mean. A cold start includes the acceleration from rest. The [reader](../src/nanollm/rival/speed.py) recovers the speed variation for one start. Separate warm and cold starts when comparing designs.

Run the [nominal check](../scripts/workshop/steady_drive.py) directly from the repository. The second command also reconstructs all 12 trajectories from the gear drawings and compares the recovered variation with every step of the full angles. Use the project Python environment and compiled contact kernels.

```sh
python scripts/workshop/steady_drive.py --verify
python scripts/workshop/steady_drive.py --verify --integrate --workers 2
```

On the Mac the largest absolute discrepancy in work reconstructed from the angle increments was below $6\times10^{-12}$ eV. The viewer displays a subset of the samples. Differencing the displayed angles would miss much of the variation.

The Spark verified the saved report. Fresh integration on the Spark failed the strict check of all endpoint values. The stored energy change differed by up to $5.85\times10^{-9}$ eV. Use `--angles-only` in place of `--integrate` for a separate comparison that checks completion, admissibility and the moments of all the angles, and reports the stored-energy difference. On the Spark, all 12 starts passed this check. The maximum absolute difference in reconstructed brake work was below $7.3\times10^{-10}$ eV. No recorded measurements were replaced.

#### Does this account for the other installations?

We added a [paired calculation](../scripts/workshop/speed_panels.py) after the nominal example, while the four evaluation panels were still running. Compare the two original winners, the same winners after adjustment and the adjusted self-play design against the adjusted rule. Condition on starts that passed for **both** machines. Report the average work per shared launch and ratios of summed work, then split by starting speed. Use the same installation draws as the main comparison for the 90% intervals. Report the number of contributing installations and skip empty resamples. Since the set of shared passes changes with the comparison, keep the primary score and the total pass counts alongside these diagnostics.

```sh
python scripts/download_tables.py fixed-gears --out artifacts/tables --table panels test --table measurements test --limit-mb 16
python scripts/workshop/speed_panels.py --root artifacts/tables --verify
```

**The smoother motion carried over.** The [measurements](../reports/fixed-speed.json) include 626 common passes across 187 installations. Each average below uses exactly those starts. The self-play machine required 11.8% less supply and delivered 2.1% less brake work. Of the 0.912 eV difference in output per launch, 0.853 eV came from the change in speed variation.

| Per common pass | Self-play | Original | Difference, paired 90% interval |
| --- | ---: | ---: | ---: |
| Supply | 61.265 eV | 69.461 eV | −8.196 [−8.880, −7.488] |
| Work at the brake | 42.210 eV | 43.122 eV | −0.912 [−1.103, −0.710] |
| Work at mean speed | 34.825 eV | 34.884 eV | −0.059 [−0.077, −0.041] |
| Extra work from speed variation | 7.385 eV | 8.237 eV | −0.853 [−1.042, −0.657] |
| Work returned to input | 18.696 eV | 25.883 eV | −7.187 [−7.688, −6.673] |

Summed brake work divided by summed supply rose from 62.08% to 68.90%, a gain of 6.82 percentage points [6.45, 7.16]. The difference was 6.96 points across 332 starts at speed and 6.66 across 294 from rest. Dividing just the work at mean speed by supply gave 50.22% and 56.84% for the original and self-play machines. This distinction matters because the simulated load absorbs energy when the output speed fluctuates.

**The baseline matters.** When both machines received the same adjustment search, the gain over the original was 7.18 points [6.79, 7.55] on 617 common starts. Against the adjusted rule it was only 0.016 points [−0.194, 0.226] on 656 common starts. All 8,192 bootstrap samples contributed to each comparison.

For the unadjusted pair, the difference in mean credited work over **all** 768 starts was +0.09862. Common passes contributed +0.05239. The 82 starts passing only with the trained mounting contributed +0.07205 and the 31 passing only with the original contributed −0.02583. This decomposition counts each start equally. The primary score also rewards avoiding the worst failure.

### Reuse all nine requests

Use the [public Fixed Gears dataset](https://huggingface.co/datasets/nicktitterton/atompile/tree/fixed-gears) from the [research releases](../RELEASE.md#download-the-follow-up-experiments). The two tables used in the [work calculation](#does-this-account-for-the-other-installations) need only 2,194,855 bytes including the receipts. For the drawings, nominal requests and full audit, get the complete edition.

```sh
python scripts/download_experiments.py fixed-gears
FIXED=3bff1d69ab5944846ec898f96f02fbcd9d6b7f488caf629fc7291c4c931e796c
```

The [Fixed Gears archive](../cards/fixed-gears.md) includes an input file for each of the nine roles. With the downloaded folder under `artifacts/experiments`, use these requests to compare the raw and adjusted winners at the same nominal load on a CPU. Use a new output folder for each run.

```sh
REQUESTS=artifacts/experiments/fixed-gears/requests
nanollm repair runs/fixed-original --request "$REQUESTS/original.json" --refine
nanollm repair runs/fixed-trained --request "$REQUESTS/trained.json" --refine
nanollm repair runs/fixed-trimmed --request "$REQUESTS/trained_adjusted.json" --refine
```

Each request specifies 925 pN nm at 42 ps per tooth with zero installation errors. The command writes [poses and indexed bonds](repairs.md#make-two-edits-on-a-cpu). Use the original test rows to estimate performance under installation errors. You can edit the request to add your own errors and start a new simulation.

From the repository root, the [builder](../scripts/workshop/pack_permanent.py) needs the measured selections and test runs. For a downloaded archive, use just the two audit commands with the official manifest digest as `FIXED`. The audit repeats the selections and paired tests in temporary storage and checks all drawing and launch rows against the reconstruction.

```sh
python scripts/workshop/pack_permanent.py build --selection-sha256 "$PERMANENT"
python scripts/workshop/pack_permanent.py audit --sha256 "$FIXED"
python scripts/workshop/pack_permanent.py audit --sha256 "$FIXED" --verify
```

## Can the fixed design hold torque with flexible teeth?

The [stationary repair study](static-load.md#what-passed-both-tests) found that an installation can pass a rigid motion test and miss the stationary force tolerance. We added the [following comparison](../configs/fixed-load.json) while the permanent gear panels were in progress. It does not enter model selection. The [test order](../reports/fixed-load-plan.json) fixes the machines, shaft errors, loads and starting teeth before running any of these new static trials.

Start with the first **16 installations** of the 192. They also occur in the finer and longer panels. Use the **unadjusted** self-play and original winners, the fixed rule, and the self-play mounting with both teeth restored. Check both load signs, giving 128 positions. Fix the core radius at 10 Å. Use the original [stationary checks](static-load.md#what-holds-the-gear) including all torque, contact and numerical limits. Omit speed and the simulated diameter error at rest. The AIREBO potential defines its own interactions.

The primary measurement is the paired count of installations that hold both signs with the trained and original designs. Count failures of the original solver in the denominator. Also count how often the same machine on the same installation passes both stationary checks and all four launches on each of the three moving panels. These use different mechanical assumptions. A combined pass would still leave open what happens to the flexible teeth during a turn.

With the [native builds](../AGENTS.md#which-native-code-do-i-need), run the steps below. Several workers may share `run`. Finish all of them before replaying. Use a second LAMMPS build on the same files for `replay`. Copy the resulting `reports/fixed-load-replay.json` back before `verify`.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
SEAL=d14e6a7475d2713b9f011a8c5c582bcc91fa834840d9673b11da84610ed261ae
python scripts/rival/fixed_loads.py check --sha256 "$SEAL"
python scripts/rival/fixed_loads.py run --sha256 "$SEAL"
python scripts/rival/fixed_loads.py replay --sha256 "$SEAL"
python scripts/rival/fixed_loads.py verify --sha256 "$SEAL"
```

### What held at rest and turned under load?

The [unadjusted self-play design](../reports/fixed-load.json) held both signs on **6 of 16** installations, compared with **13 of 16** for the original. Three held with both, three only with self-play and ten only with the original. All 128 signed positions produced measurements. This small subset favors the trained design in the rigid motion tests and the original in the flexible stationary test.

| Design | Stationary signs / 32 | Held both / 16 | Main motion / 16 | Finer step / 16 | Longer run / 16 | All motion / 16 | Held and passed all motion / 16 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Self-play | 20 | 6 | 15 | 15 | 13 | 13 | **5** |
| Original | 29 | 13 | 11 | 11 | 11 | 11 | **9** |
| Fixed rule | 27 | 11 | 12 | 12 | 11 | 11 | 7 |
| Self-play mounting with teeth restored | 26 | 10 | 0 | 0 | 0 | 0 | 0 |

Each moving pass requires all four starts under prescribed speed at that setting. All motion requires all twelve starts across the three settings. These counts reuse 16 installations. The separate [steady motor](fixed-torque.md) does not enter this table.

Eight signed positions missed the torque tolerance on the self-play machine, seven reached the angle stop and five missed the free-force threshold. A position can miss several checks. Only the free-force test failed on the original's three misses. The second LAMMPS build [checked the energies and slopes](../reports/fixed-load-replay.json). The largest component difference in force was $1.82\times10^{-10}$ eV/Å. The primary simulations used 103,891 field evaluations and retained 4,081,664 site vectors in the starting and final states.

The [restart plan](../reports/fixed-relax-plan.json) includes all eleven positions missing only the residual force criterion. Four belong to self-play, three to the original, one to the rule and three to restored teeth. Even resolving all four self-play cases would leave at most ten installations holding both signs. Keep the original result above when reporting the numerical sensitivity.

With [Fixed Gears](#use-the-machine-in-another-study) under `artifacts/experiments/fixed-gears`, recompute the paired counts and recover the restart list after checking the stationary trials. The script uses the Fixed Gears digest from the public experiment index.

```sh
python scripts/rival/fixed_balance.py --verify
python scripts/rival/relax.py fixed check
```

### What changed after more iterations?

Of the [eleven eligible positions](../reports/fixed-relax.json), eight reached the target during an additional 164 field evaluations. Three stopped again at the relative energy criterion. Their original IDs are 96, 113 and 121. The median residual force fell from 0.001211 to 0.000741 eV/Å, with a median change in loaded potential of −2.88 × 10⁻⁸ eV. The largest site shift in any of the eleven cases was 0.000024 Å. The largest independent [force component discrepancy](../reports/fixed-relax-replay.json) was below 1.12 × 10⁻¹⁰ eV/Å.

| Design | Held both signs before → after | Passed stationary and all moving tests before → after |
| --- | ---: | ---: |
| Self-play | 6 → 9 | 5 → 7 |
| Original | 13 → 14 | 9 → 9 |
| Fixed rule | 11 → 12 | 7 → 8 |
| Self-play mounting with teeth restored | 10 → 13 | 0 → 0 |

These are sensitivity counts on the same 16 installations. The numerical change reduced the difference between the original and self-play designs at rest from seven installations to five. Even after the restarts, seven held both signs only with the original and two only with self-play. One design on its own would hide the fact that these two sets of installations differ. [Read the recorded trials](static-load.md#restart-data-and-verified-lineage) to check which ones changed.
