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

The [mounting comparison](mounting-changes.md) reuses the 192 primary installations. It separates the three differences between the unadjusted winners by simulating all six additional combinations.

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

### Reuse all nine requests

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
