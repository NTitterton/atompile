# Choosing training targets that survive disturbances

The v1 placement teacher optimizes one nominal setting. The self-play environment scores the same choice against several conditions. Can we improve the examples used for a first proposal by applying those conditions while selecting a teacher?

This is a **training-data study**. The original checkpoints and benchmark stay frozen. The [supplement](../cards/robust.md) contains no validation, test or self-play rows. Use the original [Machines](data.md#build-atompile-machines) data for those partitions.

## Selection before simulating longer runs

The new teacher considers every legal placement on the short test. It requires a pass on every condition and then maximizes the same utility as the league. This means 25% nominal, 25% mean and 50% worst case. Ties go to the first option in menu order. Keep a null target for an unsolved request in the reward table and exclude it from imitation.

| Training task | Requests | With an all-condition solution | Original teacher passes all | Different target among solved requests |
| --- | ---: | ---: | ---: | ---: |
| Bearing | 2,208 | 2,197 | 1,787 | 1,087 |
| Static gears | 7,000 | 4,952 | 2,481 | 3,690 |
| Moving gears | 4,800 | 1,414 | 543 | 1,233 |
| **Total** | **14,008** | **8,563** | **4,811** | **6,010** |

One output file holds all 8,563 supervised targets. The 3,752 pairwise comparisons each cover a request where the old choice met the nominal limits and then missed a stress condition. The other 2,258 changes compare placements that both passed every short test. Those changes do not appear as preference pairs.

## Read the supplement

Download the [verified training folder](https://huggingface.co/datasets/nicktitterton/atompile/tree/robust) with `python scripts/download_experiments.py robust` from a checkout with the Hub extra installed. The [release guide](../RELEASE.md#download-the-follow-up-experiments) also lists the experiments using the new targets.

The 95 MB folder `artifacts/experiments/robust` is self-contained and separate from the five v1 datasets. The [card](../cards/robust.md) describes the reward matrix, the bit order of the feasibility flags and the meaning of each disturbance. The [audit](../reports/robust.json) reconstructed every nominal and robust decision from the rewards. Rounding scores to float32 changed no robust argmax.

```python
from datasets import load_dataset

folder = "artifacts/experiments/robust"
pairs = load_dataset(folder, name="contrasts", split="train", streaming=True)
case = next(row for row in pairs if row["task"] == "drive")
print(case["prompt"][0]["content"])
print("All conditions", case["chosen"][0]["content"], case["chosen_passes"])
print("Nominal choice", case["rejected"][0]["content"], case["rejected_passes"])
```

Use `name="supervised"` for imitation. For a different reward function, read `name="grids"` and keep the scores private from the players. All three configurations share the prompt ID with AtomPile Machines. Avoid combining old and new answers for the same prompt. The all-condition rule also excludes all unsolved requests from imitation. Keep them in the environments to test how frequently policies fail.

To reproduce this supplement from Machines alone, use a fresh folder and the [pinned source digest](../configs/robust.json). The [builder](../scripts/teach_robust.py) restricts inputs by their physical partitions because the original self-play shards also have a `train` label inside their rows. The [audit](../scripts/check_robust.py) reads back the rewards and feasibility flags, reselects the teacher and checks the texts and scores of both alternatives.

```sh
machines=artifacts/snapshots/v1/machines
target=artifacts/rebuilt-robust
sha=$(python -c 'import json; print(json.load(open("configs/robust.json"))["machines"])')
python scripts/teach_robust.py "$machines" "$target" --sha256 "$sha"
python scripts/check_robust.py "$machines" "$target" --out artifacts/robust-audit.json
python scripts/check_release.py "$target"
```

The Mac and Spark builds produced matching manifest and Parquet digests. For another build compare the exact digest first. Changes to compiler, dependencies or source data can require fresh verification.

### One choice on the eight-tooth gears

The first drive contrast in that file is request `c437ff99a892a87d6b3e78ee833af2e0495781d3736b7d99e4933219645d871c`. Both answers place the B8–B8 gears 59.75 Å apart with an axial offset of −1 Å. The target is 54 ps per pitch under a load of +810 pN nm. The support limit is 12 nN.

| Code | Follower tooth offset | Nominal utility | Worst utility | Passed |
| --- | ---: | ---: | ---: | ---: |
| 241 | 1 | 0.8291 | −0.3284 | 33 / 36 |
| 242 | 3 | 0.8185 | 0.5402 | 36 / 36 |

The first choice completes all three runs it fails. At a spacing 0.25 Å tighter and a speed of 18 ps per pitch, it exceeds the support limit under three combinations of axial offset and load. Conditions 1, 3 and 11 reach 16.54, 13.32 and 12.87 nN respectively. Code 242 gives up a little nominal utility to avoid these peaks. This change alters the initial tooth register. It keeps the gear bodies and their positions fixed.

## Full-cycle protocol

Fix the [two label sets and conditions](../configs/robust.json) before starting any longer runs. Test **all 1,414 training drives** with a solution on the 36-condition short grid. This includes 142 P6–P6, 330 B8–B8, 220 S8–S8 and 722 S16–S16 requests. No S8–S16 training request qualifies. Keep the 181 requests where both teachers chose the same action. Report the 871 strict contrasts separately.

1. Rebuild each selected position from the original parts. Replay the nominal two-pitch measurement at 20 fs as a check on the old and new answers.
2. Extend each placement to one complete engagement cycle, using the least common multiple of the two tooth counts. Use the four cases from the [earlier transfer protocol](../configs/transfer.json). Repeat every full cycle at both 5 and 2.5 fs. The nominal case keeps the original speed and load. The two perturbed cases also change the speed, load and contact diameter. The fourth reverses direction and starts from rest.
3. Compute the primary contrast at **5 fs**. At each condition subtract the original teacher’s delivery fraction from the new teacher’s, assigning zero to inadmissible attempts on either side. Average over the four conditions, then over requests. Separately compare pass counts, requests that survive all four conditions and delivery for shared passes. Show how these measures change with the smaller step and report differences by gear family.
4. Reuse a trajectory only when the physical mesh, installation, motion, load, numerical settings and simulator build agree. The support limit and goal only affect grading. Grade the motion again for each request. Verify the actual load work, motor work, stored energy and safety limits. Record all failures.

Use the Spark build for the reference tables and repeat the measurements on the Mac. These runs use the same sources with different compiled binaries. The Mac slowed under high system load during the first full-cycle pass. Both checks on the Spark can proceed independently. Keep each host's measurements separate and report which conclusions change across hosts or time steps.

Several requests can pick the same physical assembly. Treat the comparison as a census of this training subset. Do not infer a number of independent machines from the request count or attach a population confidence interval to these paired scores. A benefit here would be evidence for the teacher change on existing drives. To show any benefit to a learned model requires a separate fit and a test on reserved geometries.

## What survived a complete cycle?

The stress-tested answer survived all four conditions on 803 drives, compared with 676 for the nominal answer. It rescued 275 requests and lost 148. Most of the gain came from avoiding failures. On the 3,899 individual cases that both passed, delivered work rose only from 74.03% to 74.28%. The [complete results](../reports/robust-cycles.json) include the failures.

| Test at 5 fs | Drives | All four, nominal | All four, stress | Change in credited delivery | Change at 2.5 fs |
| --- | ---: | ---: | ---: | ---: | ---: |
| B8–B8 | 330 | 136 | 228 | +18.45 pp | +17.05 pp |
| P6–P6 | 142 | 80 | 107 | +5.52 pp | +5.52 pp |
| S8–S8 | 220 | 56 | 82 | +10.71 pp | +10.03 pp |
| S16–S16 | 722 | 404 | 386 | −1.41 pp | −1.22 pp |
| All | 1,414 | 676 | 803 | +5.81 pp | +5.47 pp |
| Within that total, strict contrasts | 871 | 317 | 451 | +9.80 pp | +9.07 pp |

On the largest group, S16–S16, nominal choices did better at both time steps. Averaging over all four cases and all requests, delivery with failures scored zero rose from 55.61% to 61.41% at 5 fs. The stress choices passed 4,718 of 5,656 cases and the nominal choices passed 4,285. At 2.5 fs these counts were 4,686 and 4,291. This repeat changed the pass classification for 134 stress choices and 120 nominal choices. The aggregate direction was stable even though individual placements could be sensitive to integration settings.

### Use the Drive Cycles training supplement

The [data card](../cards/robust-cycles.md) gives the join and a streaming example. The three tables contain 1,414 training requests, 6,714 distinct motion summaries and 25,452 grades. The physical runs used 703,481,526 integration steps. Of the 6,714, 866 are calibration runs, 2,924 use the primary settings and the other 2,924 use the finer step. Across all three phases there are 581 collisions. Do not randomly split the grades. Group by gear pair and check that no motion identifier crosses the split.

To verify the frozen dataset and reproduce the 479 changed answers without a simulator, use the training environment and a new output path.

```sh
cycles=artifacts/experiments/robust-cycles
pin=761fa1fc2e68d47fde9af5c5d31510adf9a796ee9d21f4ea82fb58ff29a92c6e
python scripts/check_cycles.py "$cycles" --sha256 "$pin"
python scripts/cycle_labels.py --package "$cycles" --sha256 "$pin" --out runs/check-targets.json
```

The primary choices used for training regenerate exactly. The Spark files are the reference. Building Parquet again on the Mac from the same raw records changed ten values of `utility` by at most 1.12 × 10⁻¹⁶. All other grade fields, the motions, requests and summary statistics matched. This file rebuild tests portability of the reader and grading arithmetic. Rerunning the integrator is a separate check.

### How often did the two machines choose the same answer?

On **1,348 of the 1,414 requests**, both time steps on both builds picked the same placement. They agreed on the stress proposal in 906 cases and on the nominal proposal in 442. This counts which of two proposals delivered more over the four conditions. Ties keep the stress proposal. Both proposals can fail.

The [Mac rerun](../reports/robust-platform.json) took 703,471,859 integration steps, with 582 collisions in 6,714 physical trajectories. Each build and time step below grades 5,656 cases per proposal. Rows count the number of requests that passed all four conditions and the mean delivery including zeros for failed cases.

| Build | Step | Stress passes / 1,414 | Nominal passes / 1,414 | Stress delivery | Nominal delivery | Change to nominal answer |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Spark | 5 fs | 803 | 676 | 61.41% | 55.61% | 479 |
| Mac | 5 fs | 807 | 678 | 61.46% | 55.62% | 480 |
| Spark | 2.5 fs | 793 | 676 | 61.14% | 55.66% | 472 |
| Mac | 2.5 fs | 793 | 677 | 61.13% | 55.65% | 471 |

At a fixed time step, switching computers changed one answer at 5 fs and three answers at 2.5 fs. Halving the step changed 63 on the Spark and 65 on the Mac. S16–S16 accounted for 62 of the 66 disagreements across the four settings and B8–B8 for the other four.

Apply the Spark 5 fs labels to the 2.5 fs Mac measurements. Mean delivery is 65.35% versus 65.56% when choosing the better of the two proposals using the Mac measurements themselves. The largest loss for one request is **13.56 percentage points**. These are in-sample comparisons of the labels. The following section tests how the labels affect a trained model.

The [decision table](../reports/robust-decisions.csv) has one row per training request. A positive margin means the nominal choice did better. A negative value favors the short stress choice. `worst_transfer_loss` measures the largest loss from applying the Spark 5 fs choice under any of the other three settings. A zero margin can include two failures. Read the placement codes as strings to preserve leading zeros. The training run includes all 1,414 labels. To study consistency, join the following set of IDs with the Drive Cycles requests.

```python
import csv

with open("reports/robust-decisions.csv") as stream:
    stable = {r["id"] for r in csv.DictReader(stream) if r["stable"] == "1"}
assert len(stable) == 1348
```

Reconstruct all four sets of labels from the [45,248 individual grades](../reports/robust-platform.csv.gz) with `python scripts/robust_platform.py --verify --decisions`. The two hosts produced identical decision tables. Rebuilding the grade table itself requires the original motion folders. The additional measurements and the stability filter are separate from the frozen supplement.

## Does the teacher change help GPT-OSS?

Fix the [study settings](../configs/placement-study.json) before fitting. Use GPT-OSS-120B's original hidden state at the final prompt position, saved when the Spark evaluated the full checkpoint. These are the unadapted final states used to check decoder replay. Load the original output weights from the checked checkpoint. Use CPU matrix products to compute the unmodified vocabulary and its log normalizer. Train a rank-64 adapter on the output projection alone. This experiment can isolate a change in the labels without running a second copy of the full transformer. It cannot tell us how the final four attention blocks would respond to that change.

**Study population.** Limit the comparison to bearing, static gear and moving gear placements. Use the same frozen v1 splits and action vocabulary. The earlier project already examined these test cases, so this comparison is retrospective. The new selection uses validation only. Keep all 2,432 machine test prompts out of every optimizer and lock checkpoint choices before generating test predictions. The v1 science and assembly scores are outside this comparison.

| Arm | Prompts | Training signal |
| --- | ---: | --- |
| `nominal_all` | 14,008 | Original choices at the nominal condition |
| `nominal_subset` | 8,563 | Same choices, only where an all-condition solution exists |
| `robust_subset` | 8,563 | New choices for those exact prompts |
| `robust_all` | 14,008 | Highest league utility, including least-bad choices on unsolved requests |
| `soft_all` | 14,008 | Distribution over every legal action, proportional to exp(utility / 0.1) |

Use the original three comparison seeds. Within each pair on identical prompts, share initialization, minibatch order, total updates and task weights. Use all rows once per epoch. The task weights are the placement portion of the earlier continuation mixture, renormalized. Select the best of six supervised epochs by the validation score. Start each self-play run from its selected supervised adapter. All five variants then play on the same 13,008 separate requests, 16 matches per request in each of six epochs. Draw the opponent from the current policy half the time and from earlier policies otherwise. Include the full-vocabulary validity penalty. Use no science rehearsal. Reset the random seed at the transition so the original cohort size cannot change self-play random draws.

**Primary comparison.** At the selected supervised checkpoints, subtract `nominal_subset` from `robust_subset`. Average the three paired differences. The score puts each request’s league utility on the unit interval, averages within each mesh or shaft and gives each group within a task equal weight. Use the original selection weights renormalized over the three mechanical tasks. Also report how often the first legal proposal passed every condition, the legal probability mass and the rate of producing a legal top token without masking. For each comparison, keep seeds paired and resample requests within their fixed groups 4,096 times, using the same draws for both arms. The 5th and 95th percentiles describe variation across requests within those groups. They do not account for uncertainty over new geometries or new training seeds.

**Self-play and selection.** Show the final self-play epoch regardless of its effect. For deployment select the best of the chosen supervised epoch and all six league epochs by validation. Favor earlier epochs on ties. Rank the five recipes by their mean validation score across seeds. For each recipe choose its best validation seed and retain all three seeds for reporting. Keep the v1 attention adapter separate.

**Additional full-cycle check.** Use the next three requests in each cell of the [original ordering](../src/nanollm/gears/transfer.py), after skipping all 72 from the first transfer study. Compare the selected nominal-all, robust-subset and validation-winning recipes with the original v1 placement adapter. Use only the first proposal. Test the four conditions of the [original transfer study](../configs/transfer.json) at 5 fs. Repeat the nominal condition at 2.5 fs on the first request in each cell. Reuse identical motions. Compare the new labels on the solvable subset with the original all-request recipe by delivery with failures counted as zero. Report the separate pass counts and common-pass delivery. This combines filtering and changing labels. It is distinct from the matched-label comparison on the short tests.

## What changed in the model?

**Better labels improved supervised scores on static gears. They hurt moving gears, and the overall advantage disappeared after self-play.** Keep the [v1 placement policy](training.md#held-out-placement-results) for use alongside this experimental dataset.

The [paired fits](../reports/placement-study.json) ran on saved GPT-OSS states. Each row below averages three seeds on the same 2,432 mechanical test requests. Validation shows the mean of each seed's selected validation score. The remaining columns are test scores. The last column counts requests whose highest-scoring vocabulary token was legal, before applying the menu mask.

| Training recipe | Validation | Supervised | Final self-play | Selected | Legal top token, selected |
| --- | ---: | ---: | ---: | ---: | ---: |
| Nominal, all | 0.44858 | 0.41539 | 0.4357 | 0.43747 | 2,432 |
| Nominal, solvable subset | 0.44315 | 0.42471 | 0.4369 | 0.43926 | 2,432 |
| All conditions, solvable subset | **0.44880** | **0.43469** | 0.4349 | 0.43372 | 2,432 |
| League utility, all | 0.44389 | 0.43078 | 0.4358 | 0.44042 | 2,432 |
| Soft labels, all | 0.43049 | 0.42044 | 0.4368 | 0.43685 | 2,432 |

The **primary** matched difference just after supervision was +0.00998. The three differences were +0.01503, +0.02250 and −0.00758. The 5th and 95th request resampling percentiles were +0.00742 and +0.01258. The negative third seed is important. Resampling the fixed requests cannot measure the training variance. Across the three runs, changing just the labels added an average of 7 bearing and 41 static gear passes while losing 34 moving gear passes.

| Mechanical task | Requests | Nominal subset, supervised | All conditions, supervised | Nominal subset, selected | All conditions, selected |
| --- | ---: | ---: | ---: | ---: | ---: |
| Bearings | 512 | 493.3 | 500.3 | 503.0 | 501.7 |
| Static gears | 960 | 163.3 | 204.3 | 172.0 | 155.7 |
| Moving gears | 960 | 97.0 | 63.0 | 95.0 | 83.3 |

These are mean pass counts across seeds. At the last league epoch the paired score difference was −0.00200. After validation selection it was −0.00554, negative in all three seeds. On the full training population, giving an answer even when no placement passed all tests helped at the supervised stage by +0.01539 on average. That secondary comparison improved in each seed. None of the five selected means exceeded the unmodified model with constrained decoding.

**Legality and design quality diverged.** The mean legal probability mass for the all-condition subset rose from 63.9% just after supervision to 99.45% after selection. The selected checkpoints of all five recipes led with a legal token on every request. The unmodified model's top token was never legal. Restricting the unmodified model to legal codes still produced a score of 0.45052. With the same three mechanical tasks and weights, v1 attention supervision scored 0.43874 and v1 attention self-play scored 0.45920. The v1 headline score of 0.48007 also includes science.

**Which adapter is saved?** The all-condition subset beat nominal-all by 0.00022 on mean validation. Its best validation seed was 617 at league epoch 1. The [experimental adapter](../cards/placement-head.md) scored 0.43375 on test. It passed 501 bearings, 155 static gears and 87 moving gears. Nominal-all's selected seed passed 503, 208 and 123. The validation winner therefore duplicates the all-condition arm in the longer simulation panel. Keep those results paired with the selected nominal-all and v1 adapters.

## Reproduce the placement comparison

Use the training checkout on a host with the [pinned original model and boundary cache](training.md), both input datasets and the original test predictions. Source hashes cover the projection, prompts and frozen transformer features. Store experiments outside the immutable snapshots. Generate test states only after the combined selection is saved. The score command expects an empty export directory.

```sh
export CUDA_VISIBLE_DEVICES=''
machines=artifacts/snapshots/v1/machines
python scripts/placement_states.py "$machines"
python scripts/placement_study.py
python scripts/placement_states.py "$machines" --test
python scripts/placement_score.py
python scripts/placement_verify.py
python scripts/placement_package.py
python scripts/placement_panel.py
python scripts/placement_panel.py --verify
```

All fits used 249,984 trainable parameters per run on the CPU. Across all 15 fits they processed 266,938,974 supervised prompt positions and 294,283,620 self-play positions through the output adapter, including repeated epochs. The 18,731,520 matches used precomputed physics tables. They are not additional unique simulations or full-model forward passes. These totals are separate from v1.

The [replay](../reports/placement-replay.json) checked 111,872 decisions from 45 checkpoints and the original base. The highest-ranked code, feasibility within the first five and legality of the top vocabulary token agreed on every request. Expanding the winner to standard PEFT factors preserved all 2,432 decisions on the saved states. A different inference engine could still change logits. For a CPU replay on a second host, use `--states` for the saved compact projections and `--boundaries` for a separate directory of boundary manifests. The verification can run without the original large batch files.

## First proposals over complete cycles

**The adapter trained on the all-condition subset survived more trials than the one trained on all nominal examples. On trials where both passed, it delivered less of the input work to the load.** The original v1 attention adapter led on both measures. These results apply to first proposals on this set of requests.

The [72 different requests](../reports/placement-panel.json) cover three gear pairs, four loads and two speeds with three requests per combination. We ran four conditions on each. Each column of pass counts covers 72 trials. The all-four column counts requests, and delivery averages the 288 fractions with failures scored as zero.

| Policy | Nominal | Near | Far | Reverse | Total passes | All four | Delivery |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Nominal, all | 9 | 15 | 17 | 14 | 55 | 7 | 11.24% |
| All conditions, solvable subset | 13 | 21 | 20 | 18 | 72 | 9 | 15.39% |
| V1 attention and output | 20 | 23 | 24 | 21 | 88 | 16 | 19.18% |

The selected all-condition and nominal adapters chose the same code on only one request. The first gained 25 passes and lost eight. Its advantage in average delivery was **4.15 percentage points**. The 5th and 95th percentiles from paired request resampling were +1.21 and +7.09 points. On the 47 trials that both passed, the two figures were 59.00% and 61.74%. The all-condition adapter only won on mean delivery for 10 of the 72 requests. It lost on 13 and tied on 49. The change combines new targets, a smaller teaching set and separate validation selections.

**The difference came from one pair of gears.** All 17 additional passes came from H16–S16. On its 96 trials, the collision count fell from 19 to 2 and both adapters finished 22 other trials outside the limits. V1 passed 84 H16–S16 trials and four on S8–H16. All failed on S16–S32. On the 68 trials passed by both v1 and the all-condition adapter, delivery averaged 66.40% and 62.33% respectively.

Repeating the first nominal request in each of the 24 cells at 2.5 fs changed no pass decisions. The three policies passed 3, 4 and 7 of those 24 trials in table order. Identical proposals within a request share a measurement. The validation winner duplicates the all-condition adapter. This gives 212 distinct request and placement combinations, 848 primary trials and 71 finer repeats. The Linux simulator took 68,962,428 steps.

### Inspect all 919 trials

The [CSV](../reports/placement-trials.csv) preserves individual readings, including collisions and failed starts. Keep `action` and `request_trial` as three-character strings. The `request_` fields describe the original request. The other physical fields describe the actual operating condition. A blank field is absent, for instance on a drive that never seated. `null` in `delivery_fraction` means that work accounting could not give a usable fraction. Only admissible runs earn credit. The space-separated `policies` field tells you which policies shared a motion. Do not count `validation_winner` twice.

```python
import csv
from collections import Counter

counts = Counter()
with open("reports/placement-trials.csv", newline="") as stream:
    for row in csv.DictReader(stream):
        if row["case"] == "half_step" or row["admissible"] != "true":
            continue
        for policy in row["policies"].split():
            if policy != "validation_winner":
                counts[policy, row["request_mesh"]] += 1
print(counts)
```

`python scripts/placement_trials.py` reconstructs the sealed proposals from this table and checks their digest. It verifies that the [previous 72 requests](../examples/drive/policies.json) are absent, recomputes the installation, duration, work and acceptance checks, and compares the aggregate results. It needs the checkout and Python dependencies. New measurements require the original model decisions, CAD and solver.

Both hosts generated the same CSV. Exact verification of the original summary uses Python 3.12 on both. On Python 3.11 the native float sum changed 13 delivery averages by at most 1.12 × 10⁻¹⁶. The CSV reader permits differences below 2 × 10⁻¹⁵ only on those aggregate delivery fields. It requires exact fingerprints for the proposals and trial measurements. Replaying the adapter decisions on the Mac also preserved all 111,872 choices, top-five pass flags and vocabulary legality checks.

## Does teaching the full cycle change the design?

Use the [matched experiment](../configs/cycle-study.json) below. Freeze it before fitting. The training-only comparison at 5 fs is already available. The short stress teacher is ahead on mean work delivered, but the nominal teacher wins on 479 requests. Can we do better by comparing the two teachers on complete cycles before choosing a training answer?

- Keep the same 8,563 supervised prompts. On the 1,414 moving drives, average the difference in admissible delivery over four complete-cycle conditions on the Spark at 5 fs. Credit failures with zero. Use the nominal teacher only if it strictly beats the stress teacher. Keep the short stress label on ties, on bearings and on static gears. Only two of 75 possible placements have been compared here. A choice that wins over a full cycle can fail a short test.
- Fit rank-64 output adapters to GPT-OSS-120B's cached states for both sets of labels. Reuse the placement study's three seeds, inputs, six supervised epochs, six league epochs and short-horizon validation criterion. The league still uses its original reward tables. Replay the previous control and check its weights. Seal selections before evaluating on test requests.
- Use first proposals. Reserve 16 consecutive requests per cell in the earlier transfer order, starting after the previous six. The cells cover three pairs of gears, four loads and two speeds. This is 384 requests with 432 left over. These requests already have **short** evaluation results from previous work. Their scores and labels are excluded from fitting and selection. The new complete-cycle comparison concerns the same three test geometries.
- For the primary result take the mean change in delivered fraction from using the longer teacher at each matched seed's validation-selected checkpoint. Score failures as zero and average equally over the four operating conditions, the three seeds and the 384 requests. Compare the selected supervised checkpoints separately. Include the v1 attention model as a reference. Check nominal motion at 2.5 fs on the first request in each cell. Share motion measurements only for identical simulator settings. Regrade each request.
- Report individual seeds, gear families, failure counts, survival across all four cases and delivery on shared passes. Resample whole requests within cells 8,192 times with the three seeds and four conditions kept together. Show the 5th and 95th percentiles as a sensitivity check on request composition. The small set of geometries and repeated installations preclude a population interval over machines.

### What changed on the short tests?

We trained the three matched pairs of GPT-OSS-120B output adapters and [replayed all 46,208 decisions](../reports/cycle-replay.json) on both machines. Checksums matched the previous experiment for all nine control checkpoints. The combined validation score still favored the original stress labels, 0.44880 to 0.44529. The short test score after self-play moved slightly in the opposite direction.

The [results](../reports/cycle-study.json) below average the three seeds. The first two columns of measurements count passes out of 512 bearing and 960 static requests. The third counts passes out of 960 moving requests. The final column also gives credit for partial performance.

| Training answer | Checkpoint | Bearings | Static | Moving | Placement score |
| --- | --- | ---: | ---: | ---: | ---: |
| Short stress | Supervised | 500.3 | 204.3 | 63.0 | 0.43469 |
| Full cycle | Supervised | 486.0 | 148.7 | 78.7 | 0.41964 |
| Short stress | Selected after league play | 501.7 | 155.7 | 83.3 | 0.43372 |
| Full cycle | Selected after league play | 501.7 | 161.0 | 99.3 | 0.43660 |

Changing 479 teaching answers for moving gears also affected static answers. All three tasks share the same weights and validation criterion. Different epochs won on validation. Immediately after supervision the longer teacher lost 55.7 static gear passes on average while gaining 15.7 moving passes. The league recovered most of that cost. After validation selection the changes on moving gears were +1, +27 and +20 passes for seeds 617, 1279 and 8029. Only 241 moving requests had any solution on the entire short grid. The strongest v1 attention adapter passed 175.

The [experimental export](../cards/cycle-head.md) keeps the top validation seed **within the new treatment**. It is useful for inspecting how this label change affects predictions. The v1 deployment is unchanged. Seed 617 at league epoch 1 passed 503 bearings, 150 static and 88 moving requests. The saved example on S8–H16 fails. The original placement experiment and this one both use the same unmodified GPT-OSS-120B prompt states.

All six fits processed 77,301,396 supervised positions and 117,713,448 league positions through the output layer across repeated epochs. The league used 7,492,608 matched duels with precomputed payoffs. The Mac and Spark agreed on every first choice, feasibility in the five highest-ranked choices and top-token legality. The largest difference among the 17 aggregate contrasts affected by floating-point summation was below 1.6 × 10⁻¹⁷.

### Reproduce the matched fits

Use the same training environment, [placement state cache](#reproduce-the-placement-comparison) and Spark solver build. Keep the folders for the previous experiment intact. The first command reads the primary and calibration runs from the training-only comparison. The target check uses a digest over the answers and the underlying measurements.

```sh
export CUDA_VISIBLE_DEVICES=''
build=$(python -c 'import json; print(json.load(open("configs/cycle-study.json"))["simulator"])')
python scripts/cycle_labels.py --raw "runs/robust-turns/$build"
python scripts/cycle_study.py
python scripts/cycle_score.py
python scripts/cycle_score.py --replay reports/cycle-replay.json
python scripts/placement_package.py --study cycle
python scripts/cycle_panel.py --plan
python scripts/cycle_panel.py --workers 3
```

The Mac replay uses the same optional `--states` and `--boundaries` flags as the short experiment. The new adapter manifest has SHA-256 `c09b25f50aead0b7c177a34f0dadf5a68f7d0b86b622c250b63a8845a034195e`. The proposal digest on both platforms was `ce65b341f84da54082529a0863de14440e313d2dc28ec887a23cf61ac62c0ba6`. The complete test schedule has 5,529 distinct motions for the validation selections and v1, plus 4,264 additional motions for the supervised checkpoints. Both sets include the finer repeats.

### Did longer labels improve actual motion?

**The longer labels helped after supervision. Most of that advantage disappeared after short-test self-play.** On the [384 requests](../reports/cycle-evaluation.json), supervised delivery improved from 12.48% to 14.15%, counting every failure as zero. All three training seeds improved. After selecting checkpoints from league play, the change was **+0.15 percentage points** with a paired resampling range from −0.17 to +0.47. The previous v1 attention adapter remains the strongest individual policy here.

Each output-only row below pools three seeds. Passes count 384 requests × 3 seeds × 4 conditions. The “All four” column counts request and seed combinations passing all conditions. The last row uses the one original checkpoint.

| Label used for supervised training | Checkpoint | Passes | All four | Delivery with failures |
| --- | --- | ---: | ---: | ---: |
| Short stress | Supervised | 932 / 4,608 | 117 / 1,152 | 12.48% |
| Full turn | Supervised | 1,043 / 4,608 | 155 / 1,152 | 14.15% |
| Short stress | Selected after league | 1,050 / 4,608 | 145 / 1,152 | 14.27% |
| Full turn | Selected after league | 1,049 / 4,608 | 152 / 1,152 | 14.42% |
| Original v1 attention adapter | Selected after league | 399 / 1,536 | 57 / 384 | 16.55% |

| Effect of changing labels, percentage points | Seed 617 | Seed 1279 | Seed 8029 | Mean | Paired 5th to 95th percentiles |
| --- | ---: | ---: | ---: | ---: | ---: |
| After supervision | +1.46 | +0.87 | +2.69 | +1.67 | +1.02 to +2.33 |
| Selected after league | −0.08 | +0.98 | −0.45 | +0.15 | −0.17 to +0.47 |

- After supervision, the full-turn labels added 228 passes and lost 117. Delivery rose from 62.60% to 64.44% on 815 shared passes. After league selection they added 81 passes and lost 82. On 968 shared passes the average rose from 63.70% to 64.60%. The original short reward helped the short-label model catch up. Both arms had the same short-horizon rewards and validation criterion.
- After league selection the full-turn model passed **1,045 of 1,536** H16–S16 conditions, **4 of 1,536** S8–H16 conditions and **0 of 1,536** S16–S32 conditions. The short-label control passed 1,044, 6 and 0 respectively. No first proposal from any of the 13 policies passed on the large gear pair. This result concerns the selected placements on this grid.
- At half the time step the four groups of three readouts retained every pass decision on 72 nominal checks apiece. The v1 reference lost one of its five passes in 24 checks. A repeated physical setting can be graded against multiple requests. The resampling interval measures sensitivity to the mix of requests on these gears.
- The [4,992 proposals](../reports/cycle-proposals.csv.gz) reduced to 3,260 request and placement combinations. There were [9,793 distinct simulated motions](../reports/cycle-motions.csv.gz) over 726,423,519 integration steps. Of those, 4,066 completed, 5,714 collided and 13 failed during seating. Completion alone does not certify a pass.

Run `python scripts/cycle_results.py` to reconstruct the results from both tables without a model or simulation. Run `python scripts/cycle_results.py runs/cycle-panel/CONTEXT --out runs/cycle-check` with the original inputs and the folder named by `plan.context` in the report to regenerate the tables.

## Can short tests pick a better design?

Fix the [selection rules](../configs/portfolio.json) during the longer runs, before comparing any models on the 384 full cycles. Aggregate simulator status counts were already visible. The same panel serves two questions. The first is whether a different teacher improves the first answer. The second is whether access to the short simulator helps choose between answers.

- Take the first placement from v1 and each of the six validation selections. Evaluate distinct placements once apiece on the 36 short conditions from AtomPile Machines. Keep repeated votes for the plurality rule. Give all other ties to the first proposal, starting with v1. No full-cycle reading from a test mesh is an input to the choice.
- Fit a linear score on the 1,233 **training** requests where the two teachers chose differently. For each request subtract the nominal choice's 50 short-run features from the robust choice's. Predict the difference in average delivered work fraction across the four long conditions, counting failures as zero. Minimize mean squared error plus a ridge penalty, without an intercept. Normalize by the root mean square difference before fitting. Hold out one entire training mesh at a time to select the penalty on pooled error and refit on the four training meshes. The labels come from the Spark at 5 fs.
- Use means over all short runs, nominal only, both separate spacing errors, higher load and the alternate speed. Each group contributes pass frequency, admissible delivery with failures zero, completion frequency, reaction relative to the limit, absolute ratio error, peak phase error, minimum separation relative to the contact diameter, and utility. Cap reaction, ratio error and phase error at three times their limits, and separation at 1.5 diameters. Assign missing readings those error caps or zero separation. Include worst utility and the original league score. No mesh, vote count, model identity or placement indices enter the fit.
- Compare the learned rule primarily with the **league score**. Also report the original v1 answer, plurality and mean successful delivery counting short failures as zero. An upper bound chooses the best single proposal for all four cases after seeing every result. It cannot be used during design. Compare paired outcomes as above, keeping each request whole, and include how often selections disagree and how many distinct placements are needed. These comparisons share proposals, so they measure the choice rule at a fixed proposal budget. Comparing any screening rule with v1 alone must account for the extra work.

### Fixed choices before evaluating the proposals

Holding out training gear pairs selected the largest tested penalty, 1.0. The pooled squared error was 0.04652 against 0.06776 for always predicting a tie. With seven proposals per request there were 1,713 different request and placement combinations, or 61,668 short checks. Of the 384 requests, 78 had a proposal passing all 36 conditions. The league chose one for all 78, v1 for 70, the new score for 69, average short delivery for 68 and plurality for 37. The new score and the league chose different designs 97 times.

The [inputs](../reports/portfolio-inputs.csv.gz) contain the paired training outcomes and the short features of all proposals. The [frozen choices](../reports/portfolio-choices.json) include the validation errors, weights and prediction digest. Both machines independently reproduced every choice. Use `python scripts/portfolio.py --replay` to fit again with these two files alone in the checkout. Use `python scripts/portfolio.py --sha256 "$pin" --out runs/selector-check` to extract the features again from the training supplement, machines and model outputs.

### Which short test predicted delivery over a full turn?

**Average delivery during the short simulations led this comparison.** Over 384 requests the [learned score](../reports/portfolio-results.json) reached 16.75% delivery, 0.40 percentage points above the original league reward. The paired 5th and 95th percentiles were −0.01 and +0.84 points. The average-delivery rule reached 17.27% and beat the learned score by 0.51 points, with a paired range of +0.16 to +0.88.

| Selection rule | Passes out of 1,536 | All four conditions out of 384 | Delivery with failures |
| --- | ---: | ---: | ---: |
| First v1 proposal | 399 | 57 | 16.55% |
| Most votes | 351 | 50 | 14.49% |
| Highest league reward | 388 | **63** | 16.35% |
| Average short delivery | **402** | 60 | **17.27%** |
| Learned score | 395 | 59 | 16.75% |
| Highest mean delivery with hindsight | 441 | 76 | 18.84% |

The league rule found 63 of the 77 requests with an available design that passed all four conditions. Even with perfect knowledge of the results, choosing for highest mean delivery missed one such request. A design that does particularly well on three conditions can deliver more overall.

The learned score chose a different design from the league on 97 requests. It improved delivery on 25 and worsened it on 22. On 374 condition-level tests that both passed, mean delivery was 65.73% versus 65.45%. Against average short delivery the learned score won on 16 requests and lost on 38. It delivered 65.53% versus 66.70% on 384 common passes. Neither comparison found a passing design on S16–S32. The seven policies used 5,420 distinct physical motions from the [full comparison](#did-longer-labels-improve-actual-motion).

Run `python scripts/portfolio_results.py` to rebuild every selection, grade and paired comparison from the saved inputs and the two motion tables.

### Did the model propose a workable design?

Count each request once if **any one placement** in the list could do the job. Keep the design fixed across conditions. These [coverage counts](../reports/portfolio-coverage.json) use the same 384 requests. They are an exploratory analysis of the saved results.

| Proposals per request | Distinct request and placement pairs | Passed all 36 short tests | Passed all four full turns | Same placement passed both sets |
| --- | ---: | ---: | ---: | ---: |
| Seven after league selection | 1,713 | 78 | 77 | 51 |
| Six after supervision | 2,039 | 63 | 81 | 44 |
| All 13 combined | 3,260 | 82 | 88 | 60 |

With seven proposals, **26 of 77** requests with a working placement would lose every full-turn solution if we first required all 36 short passes. Six of the 26 had another placement that passed the short tests alone. On 15 of the 26, no placement among all 75 options passed every short test. The two sets of conditions differ in speed, load and direction as well as duration. Short failure can still indicate a real weakness outside the four cases.

Adding the six earlier checkpoints raised the number of requests with a working placement from 77 to 88. All 88 were on H16–S16, out of 128 requests for that pair. The 13 proposals produced at least one pass for 14 S8–H16 requests in the nominal condition, three at smaller spacing, three at wider spacing and none in reverse. No choice passed on S16–S32. Changing how we rank these proposals alone cannot solve the other 296 requests.

## Can GPT-OSS narrow the search?

The [five-proposal test](../configs/shortlist.json) asks whether five placements proposed **by a single model** are worth the simulation cost. Use positions 23–26 inclusive in each of the 24 existing cells, counting the first position as one. These 96 requests exclude the 72, 72 and 384 from the other full-cycle panels. Their original short evaluations are known. No outcome from a full cycle on these requests may inform selection. Keep the same three test gear pairs. There are 336 further requests outside these panels.

- Take the v1 placement model’s five highest probability positions. Compare with a uniform sample of five different codes per request and with all 75 legal codes. Sort by SHA-256 of `salt:id:code` for the random sample and by three-digit code for the 75. Use the fixed salt in the configuration.
- For each list apply the same three rules from the previous comparison. Choose the highest league score, highest mean credited delivery over short runs or highest learned score. Resolve ties at ten decimal places by list order. Five positions require 180 short checks per request. The full search requires 2,700. The first model proposal requires none. These are counts of precomputed operating cases consulted, excluding model inference.
- Freeze the inputs, choices and schedule before computing the full cycles. Run all distinct proposals from both short lists and the winners of each rule over the whole menu. Apply the same four complete-cycle tests and the same finer nominal check on the first request per cell. Two hindsight bounds choose once per request after seeing all four outcomes for either list of five. No bound for all 75 is available.
- The primary contrast uses the learned score minus the league score on v1's five proposals. Secondary comparisons in the configuration address proposal quality, screening cost and the gap to hindsight. Score failures as zero, average within request and report the paired mean and sensitivity to resampling requests within cells as above. The uniform sample represents a single draw. Neither the resampling nor repeated cases increase the number of gear geometries.

### Did five proposals save simulation work?

**A better list helped more than changing the scoring rule.** The [primary comparison](../reports/shortlist-results.json) gave the learned linear score −0.06 percentage point against the short league rule. The paired 90% interval ran from −0.52 to +0.42. Seven requests improved, six got worse and 83 tied. Both rules passed 103 of 384 trials.

| Proposals | Selector | Short checks per request | Delivery | Passes / 384 | All four / 96 |
| --- | --- | ---: | ---: | ---: | ---: |
| First GPT-OSS choice | None | 0 | 16.56% | 101 | 15 |
| GPT-OSS top five | Linear | 180 | 16.87% | 103 | 15 |
| Uniform five | Linear | 180 | 14.27% | 89 | 12 |
| All 75 | Linear | 2,700 | 15.73% | 97 | 14 |
| GPT-OSS top five | League | 180 | 16.93% | 103 | 14 |
| Uniform five | League | 180 | 12.72% | 79 | 9 |
| All 75 | League | 2,700 | 14.00% | 87 | 13 |
| GPT-OSS top five | Short delivery | 180 | 17.09% | 102 | 16 |
| Uniform five | Short delivery | 180 | 14.69% | 92 | 14 |
| All 75 | Short delivery | 2,700 | 17.19% | 102 | 15 |

With the same linear rule, GPT-OSS improved on the uniform five by 2.61 points (+0.93 to +4.40). Its lead over searching all 75 was 1.14 points (−0.55 to +2.89). Even with the full measurements, the best single action per request in the uniform five averaged 17.29% delivery. With the model's five, the equivalent bound was 19.95%. These choices maximize delivery. They can differ from choices maximizing the number of passes.

The [4,366 distinct motions](../reports/shortlist-motions.csv.gz) produced [4,706 grades](../reports/shortlist-grades.csv.gz), including the smaller time step. Replay with `python scripts/shortlist_results.py`. The separate [75-choice experiment](full-turns.md) measures all positions over full turns.

## Can GPT-OSS learn from the consequences of full turns?

The [full-cycle league](../configs/cycle-league.json) trains a second decision after the original v1 proposal. This is the first league here whose rewards come from **complete cycles**. The original v1 league uses shorter trajectories. Keep v1 frozen. Use the same five proposals and the same held-out panel as the preceding experiment. Fix these comparisons before examining its full-cycle outcomes. Aggregate counts of ongoing simulator statuses and short-test feasibility were visible during design.

### New training data

- Recover the policy captured before v1 league epoch five, after four epochs. Its attention and output weights are the selected v1 placement adapter. Match the [run recipe and opponent digest](../configs/league-motions.json) and all three play input files in their original order. The final 4,800 rows cover every drive prompt in the self-play partition of Machines. They span five training gear pairs. None belongs to a test pair.
- Rank the legal actions by conditional probability at unit temperature with menu order for ties. Record the [top five](../reports/league-moves.csv.gz), including log probabilities. All five stay in the experiment even if none passes the short tests. Each sees 36 short tests, summarized in the same 50 features as the preceding study.
- Apply the [same four full-cycle conditions](../configs/robust.json) at 5 fs. The 24,000 placements produce 96,000 grades from 27,724 distinct trajectories. Reuse a training motion only if its physical inputs, integration settings, solver source and build agree. Regrade it for each request's support and goal. A repeated trajectory can have different admissibility flags. Some overlap with the earlier supervised training motions is expected. No model gets a test motion or its grade as a feature.

### Models and controls

The **joint** policy combines a low-rank update to the 75 action scores from GPT-OSS-120B’s 2,880-dimensional frozen final state with a shared score from the 50 measurements, the proposal rank and the log probability relative to the first option. Only five actions are available. The final state comes from the original unadapted model, the ranks and probabilities from the attention-tuned v1 model. Using both at inference requires both outputs. The additions here run on saved model outputs. No transformer layers change in this experiment.

The **screen** control uses the measurements alone. Both joint and screen start at six times the preceding fitted linear score, with a residual network consisting of a 48-unit tanh layer and a scalar output. The **prompt** control drops the short simulations. It starts at the v1 relative log probabilities, with the same learned update from the frozen state as joint. That update is a linear map factored through 16 units. Use training-column statistics for normalization and zero-initialize each last projection. The supervised linear score used training motions only. Every comparison here is conditional on the v1 list. Even the screen control depends on GPT-OSS to produce it.

Define the utility of an action as 75% mean and 25% minimum credited delivery across the four cases, with failures counted as zero. Use three learning objectives from the same initialization within each seed and model.

1. **Duel** each placement against another sampled from the current policy or a uniformly chosen earlier policy, with equal probability per request. Draw 16 independent action pairs given the policies. Half the payoff is the difference in utility. The other half is the same 75/25 weighting applied to wins minus losses on the individual cases and their minima. Assign a tie when the absolute difference is at most 0.01. This antisymmetric term lets the reward for an action depend on its rival. Accumulate a frozen opponent after each epoch, starting with the initial policy.
2. **Direct** uses the same sampled actions and a reward of own utility alone. Use a leave-one-out baseline for both policy gradients. The direct control tests whether playing against an opponent helps beyond receiving a full-cycle reward.
3. **Imitate** minimizes cross-entropy to a soft target proportional to the exponential of utility divided by 0.08. It has access to all five outcomes on each example and uses no sampled rewards.

Use the same KL penalty to the starting policy and entropy bonus for all arms. Train for eight epochs on all 4,800 requests in batches of 96 with matched order and three original seeds. Retain every arm. No checkpoint search, mesh-specific adjustment or change to the five proposals.

### Prospective comparison

Average final choice probabilities across seeds. Select one placement per request before seeing test outcomes. The primary comparison is **joint duel minus the previously fitted linear score** in mean credited delivery on the 96 requests. Both see 180 short runs per request. Also report the contrast to direct, imitation, both input controls, the old league rule, the first proposal and the five-action hindsight bound. Show all seeds and gear pairs, failures, worst delivery, perfect four-case passes and the 24 finer nominal checks. Resample whole requests within the 24 cells, including identical choices and failures. Three test gear pairs limit any claim of transfer. This panel is shared with the five-proposal experiment, so the two results are dependent.

Recover the training inputs with the original private run, or start the motion schedule from the saved proposals and Machines. Two workers can share a run directory with further workers on the same host. A verification pass over the completed run is required before scoring.

```sh
python scripts/league_moves.py
pin=96871233a15da69ccf3bab5e8e6ad495157effc15df1080b220e561933d944a5
python scripts/league_motions.py --pin "$pin" --measure --workers 2
python scripts/league_motions.py --pin "$pin" --verify
```

The [short measurements](../reports/league-features.csv.gz) include only training proposals. Read codes as strings to preserve leading zeros. The first proposal passed all 36 checks on 722 training requests. Across the five choices there was at least one all-pass placement on 947 requests. The league rule picked one on all 947, the fitted linear score on 819 and average short delivery on 877. These comparisons cover 864,000 short checks read from Machines. Requests can share trajectories. The results do not measure sustained performance.

The two hosts agreed on all 24,000 proposed training actions and their feature values. For [test confidence](../reports/league-test.json), use the five v1 conditional probabilities recorded in the original test file. Recompute all inputs with `python scripts/league_screen.py --extract` or inspect the saved tables with `python scripts/league_screen.py`. Neither command uses the new complete-cycle outcomes.

### Did complete-cycle self-play help?

**On H16–S16 it did.** On that gear pair the joint policy raised average credited delivery from 49.76% for the linear rule to 51.38%. Both rules passed only 2 of 128 individual trials on S8–H16 and none on S16–S32. The gain over all three meshes was **0.54 percentage point**, with a paired 90% interval of +0.14 to +0.94. This measures variation across requests within the 24 cells. It gives little information about performance on a new type of gear.

The two hosts [committed the choices](https://github.com/NTitterton/atompile/commit/5efd893fd3cb183c52ae8c08511c0c9592f69202) before scoring. [Try the same placements](../examples/drive/cycles.html), read the [96-request comparison](../reports/league-evaluation.json) or [run the policies](../examples/drive/README.md#pick-one-of-five-on-96-unseen-requests) from a CPU installation. Each delivery entry counts failures as zero. The worst column averages the lowest delivery in each group of four.

| Choice from the same five proposals | Delivery | Worst | Passes / 384 | All four / 96 |
| --- | ---: | ---: | ---: | ---: |
| First GPT-OSS proposal | 16.56% | 7.90% | 101 | 15 |
| Linear predictor from short tests | 16.87% | 7.87% | 103 | 15 |
| Imitation, both inputs | 16.59% | 7.68% | 102 | 16 |
| Direct reward, both inputs | 16.71% | 7.82% | 101 | 16 |
| Self-play, prompt alone | 17.12% | 8.10% | 105 | 16 |
| Self-play, short tests alone | 17.07% | 7.88% | 103 | 16 |
| **Self-play, both inputs** | **17.41%** | **7.86%** | **105** | **16** |
| Best mean in hindsight | 19.95% | 11.07% | 123 | 24 |

The joint policy changed 46 of the 96 choices. Eleven requests improved, seven got worse and 78 tied. It gained three passing trials and lost one. On the 102 trials passed by both policies, mean delivery rose from 63.02% to 64.84%. The gain came primarily from the closer-spacing overload case. The worst-condition mean barely changed. Halving the time step on the 24 designated nominal repeats changed one pass for the joint policy and none for the linear predictor.

Using the same inputs, the self-play advantage was +0.70 point over direct reward (+0.28 to +1.18) and +0.82 over imitation (+0.40 to +1.28). Individual joint seeds delivered 17.44%, 17.41% and 17.41%. Against the prompt-only duel policy the difference was smaller and uncertain at +0.29 point (−0.61 to +1.21). That policy needs only the original prompt state and proposal probabilities. These are secondary comparisons with no multiplicity adjustment.

The joint policy still encountered 206 collisions and five failures to seat. Among completed runs there were 52 clearance failures, 63 reaction failures and one phase failure, with overlapping reasons. [Reranking proposals from a different model](revision.md#did-the-reviser-generate-better-options) and [training on all 75 options](full-turns.md) address two different limitations of this result.

### Check the training pipeline

Use the model environment and the placement state exports under `runs/placement-states`. The following checks need no GPU. Pass `--states` and `--boundaries` to read separately copied state files and the prompt-cache manifests.

```sh
python scripts/league_learn.py check
python scripts/check_league.py
pytest -q tests/test_cycle_policy.py tests/test_league_motions.py tests/test_cycle_game.py
```

Both hosts recovered the same state and candidate hashes for 4,800 self-play prompts and 96 test prompts. Joint and screen initially agree with the old fitted score, including 1,138 first-rank choices. The prompt control initially selects the first option on all 4,800. The three arms have 49,872, 2,496 and 47,280 trainable parameters, respectively. Gradients update the new scoring layers alone. For each architecture the three training objectives share initialization, precision, minibatch order, normalization and optimizer settings. The sampled objectives have a separate random stream for drawing their own actions.

The [example match](../examples/drive/README.md#pick-from-five-proposals-over-a-full-cycle) needs only the 20 motions already shared with Drive Cycles. The [archive audit](../scripts/check_league.py) checks each new set of trials against the recorded settings, then regrades every choice and plays all 25 possible pairings. The [training command](../scripts/league_learn.py) requires that audit. The complete-cycle test readings enter only the later [scoring step](../scripts/league_results.py).

### Refit a selector without running GPT-OSS

The [portable fitter](../scripts/fit_cycles.py) takes **two** small datasets. [Cycle Inputs](data.md#start-from-the-prompt-states) supplies the frozen states, the candidate list and the starting linear predictor. [Cycle Play](../cards/cycle-play.md) supplies the outcomes. The fitter checks every question, candidate, log probability and short measurement before turning an outcome into a training signal. It fits only the new scoring layers. The same input data can support a different objective or architecture.

With both folders under `artifacts/experiments` and Torch installed, choose an unused output directory.

```sh
python scripts/fit_cycles.py runs/my-duel --branch joint --objective duel
```

Use `--branch screen` for the policy based solely on short motion tests. Choose `--objective direct` to learn from utility or `--objective imitate` to predict a distribution over actions from their known utilities. Each run fits the same three seeds. `fit.json` records the source digests, training history and architecture. `policy.safetensors` contains all three sets of weights. Only then does the program load the 96 test inputs and write `choices.json`. These files contain no held-out motion results. Keep the exact software versions with a run, as CPU arithmetic and optimization can differ across builds.

To run a saved policy on one request without Torch, use the core installation.

```python
import json
from pathlib import Path
from atompile.snapshot import Snapshot
from nanollm.gears.cycle_inputs import Inputs
from nanollm.gears.cycle_picker import CyclePicker

folder = Path("runs/my-duel")
run = json.loads((folder / "fit.json").read_bytes())
data = Snapshot("artifacts/experiments/cycle-inputs", sha256=run["sources"]["inputs"])
player = CyclePicker.open(folder / "policy.safetensors", branch=run["branch"],
                          sha256=run["sha256"])
test = Inputs.read(data, "test")
state = test.hidden[0] if player.branch == "joint" else None
choice = player.choose(test.requests[0], hidden=state)
print(choice.code, choice.probabilities)
```

The five probabilities describe where the model would play. They do not estimate a probability of physical success. For the [PettingZoo environment](../examples/drive/README.md#pick-from-five-proposals-over-a-full-cycle) pass a single player's initial view to `player.act(view, hidden=state)`. Match the state to the exact request ID in the reset information. The return value is a zero-based index in this view.
