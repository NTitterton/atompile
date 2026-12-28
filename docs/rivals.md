# Can a learned tester find weaknesses in a running machine?

A designer chooses the teeth, shaft spacing, axial offset and initial register for an S8–H16 transmission. A tester can vary the installation, running speed and load. After checking four launches, the designer gets to repair the machine. Both players can learn from the results. At the end we have to commit to **one permanent build** per run. No further repairs are available during evaluation.

The [earlier joint game](joint-design.md) had four known tests for any proposed assembly. Direct optimization could evaluate the worst of those four exactly. Here there are five continuous disturbances and eight starting teeth. Picking a particularly difficult combination requires a prediction. Every launch runs the [same atomistic contact calculation](motion.md#work-and-admissibility) on the proposed geometry, with a driven input and freely rotating output. Both gears remain rigid.

## One round in the workshop

1. Start with six machines from the [plan](../configs/rivals.json). These include an intact pair, choices motivated by the [earlier GPT-OSS suggestions](joint-design.md#choose-the-edits-before-testing) and two combinations previously studied on a [different follower](motion.md#fresh-crossover-study). Each keeps its own sequence of repairs.
2. For each current machine draw 32 fresh installation offers. A tester sees the machine geometry and proposed conditions. It must choose an offer **before** running the simulator. Three control arms select uniformly. The learned tester mixes its current probabilities with 25% uniform sampling.
3. Run the parent forward and backward at operating speed and again from rest in each direction. Keep installation, starting tooth, magnitude of the load and pitch time fixed across these four cases.
4. Give the designer the parent, the four tests and their outcomes. Sample four repairs independently. Each proposes two complete cuts out of 44 valid options per rotor, two shifts and a change of register. Replace exposed bonds with hydrogen and recompute the inertia. Simulate all four proposals on the same installation. The highest score advances. Ties favor the parent, then the earliest proposal.
5. Update the learning players and repeat. Each lineage now has a different machine to test. The observation contains the current machine and its measurements. Older trials affect it through the retained geometry and any changes to the networks.

| Quantity | Distribution or limit |
| --- | --- |
| Shaft spacing | 79–83.6 Å, plus a uniform error of ±0.23 Å |
| Axial shift | ±6.9 Å, plus a uniform error of ±0.92 Å |
| Register | 16 legal follower indices |
| Starting tooth | Uniform on the eight driver teeth, offset the follower to preserve registration |
| Viscous load at nominal speed | 650–1,200 pN nm, uniform magnitude |
| Drive period per tooth | 32–52 ps, uniform |
| Interaction diameter multiplier | 0.99–1.01, uniform |
| Bearing reaction | At most 8 nN |
| Travel | One output turn of 16 pitches, plus the extra half pitch of time required when accelerating from rest |

Independent draws define the reference distribution. There is no extra credit for choosing a slower duty. Only the tester selects the disturbance. A 24-case timing pilot with separate random numbers saw different pass flags in seven cases between four pitches at 20 fs and 16 pitches at 5 fs. Both duration and step size changed in that pilot. Use the whole turn throughout training.

## What is trained?

The [repair network](../src/nanollm/rival/policy.py) has 13,368 parameters. It encodes the four measurements separately, pools their means and maxima, and combines these with the current machine. A pair of queries scores the legal cuts against keys learned from [atomic descriptors](../src/nanollm/rival/features.py). The descriptors include repeated row deletions, inertia, atom count, outer radius and changes in the number of C and H atoms near the rim at three axial positions. A separate output gives probabilities for transverse and axial increments and relative tooth index. Add Gaussian offsets with standard deviations 0.055 and 0.125 Å to the two increments. Clip to the allowed mounting range. All proposals mix in the local mutation rule so uncommon cuts remain possible.

Start with **2,400 worked examples** from [Joint Design training](../reports/joint-train.json.gz). For each of 160 requests, teach repairs from each of 15 candidates toward the best of those 15 under the training score. Round shifts to the nearest allowed increments. The 15 examples on a request share a target. Ten passes of cross entropy give the common supervised initialization. Neither validation nor evaluation data from that experiment enter the update. GPT-OSS contributed to the earlier starting designs and examples. Its parameters stay fixed throughout this study.

The 1,256-parameter tester scores each offer using its errors and the current build. The designer gets one return per repair. The tester gets the negative mean return of the four repairs. This zero-sum payoff concerns the children, including ones that do not advance. Optimize both policies by REINFORCE. Subtract the other three returns in the same lineage as a mean baseline for each designer action. For the tester, use the mean of the other five independent lineages in the same round. Regularize the designer toward the supervised probabilities and give both policies an entropy bonus. The promotion decision affects the next round. Gradients apply to the current round alone.

| Arm | Repair proposal | Installation choice |
| --- | --- | --- |
| `local` | Independent mutations favoring unchanged cuts and small shifts | Uniform |
| `frozen` | Supervised model with no subsequent weight updates | Uniform |
| `direct` | Supervision followed by policy gradients | Uniform |
| `league` | Same designer learning rule | Opposing policy trained on the current population |

Each arm runs 48 rounds × 6 lineages × 5 machines × 4 launches per seed. Count aborts against the same budget. With four arms and three seeds that is **69,120 training launches** at 20 fs. The three uniform arms see the same installations within a seed. The learned arm sees the same menus. A shared stream of random quantiles and jitters samples actions at each round. Even local search can retain successes across rounds.

## Which candidates survived training?

The [complete replay of all twelve fits](../reports/rivals-candidates.json) recovered **72 distinct final machines**. With the six original machines there are 78 candidates for the shared validation panel. The simulator took 2,216,653,448 integration steps, including partial launches that stopped early. Of 3,456 decisions, 2,419 replaced the previous machine. Promotion uses the shaped training score.

| Strategy | Training launches that passed out of 17,280 | Replacements out of 864 |
| --- | ---: | ---: |
| Local moves | 6,602 | 619 |
| Frozen supervised network | 8,787 | 584 |
| Learning with uniform installations | 10,110 | 625 |
| Learning with a trained tester | 8,504 | 591 |

The last two rows do not face identical disturbances. A good tester can reduce training passes by selecting harder installations. A poor designer can also reduce them. To tell the difference we must use the same new installations and fix each design in advance.

## What counts as improvement?

Measure work delivered to the load divided by positive drive work plus any drop in stored energy. Give zero for a collision, slip, unseated gear, inaccurate work balance, overloading, insufficient clearance or tracking failure. Use [the existing thresholds](../src/nanollm/gears/turn_live.py). On each installation take half the mean credited fraction and half the minimum over four launches. Add 0.05 times the mean [simulator utility](../src/nanollm/gears/kinetic.py) only while teaching and training, to give a signal when every design fails.

- **Validation** runs the six final builds in each arm and seed and the six originals on 24 new installations at 10 fs. Select a single build by mean unshaped score in each group, resolving ties in list order. Record the winners, original reference and challenge panel before opening evaluation.
- **Primary evaluation** compares `league` with `direct` at 5 fs on 192 common new installations. Average the difference across the three paired seeds within each installation. Take the mean and the 5th and 95th percentiles from 8,192 bootstrap resamples of whole installations. Report each seed, passes, delivery, the other two controls, the validation-selected original and results with intact teeth restored at the selected mountings. Also report energy delivered where both designs pass so an increase in coverage can be distinguished from more efficient work transfer.
- **Sensitivity** uses the first 24 installations at 2.5 fs and the first 32 for three full output turns at 5 fs. A further 48 installations use fresh menus of 32 offers. Score each menu with the three final testers, each seeing its own selected build. Choose the highest average centered log probability. Run every player on that same panel. It represents deliberate stress selection, separate from the primary distribution.

The intervals describe variation in installations, conditional on these learned policies and this pair. Both players can exploit errors in the coarse rigid-body simulation. A pass has no implication for chemical stability, wear or fabrication.

## Train and replay

From the checkout, install the training extra and [compile the contact kernels](../AGENTS.md#checks). Use CPU Torch with one thread per operator and parallelize only the direct launches. Run whole seeds on one host to preserve matched comparisons.

```sh
export PYTHONPATH="$PWD/src" CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python scripts/rival/train.py --seeds 121376 --arms league --workers 4 --rounds 1
python scripts/rival/train.py --workers 4
python scripts/rival/train.py --verify
```

Training verifies completed rounds as it restarts. The [replay](../src/nanollm/rival/league.py) checks the inputs, sampled offers, conditional repairs, all work balances and verdicts, policy gradients, promotions and final arrays. It reads saved measurements without rerunning the integrator. Use `--verify --portable` on another host to start from the recorded supervised weights and allow small differences in intermediate probabilities. Sampled actions must agree exactly. The full round records and model arrays live under `runs/rivals/training`.

## Commit and test one build per run

The [evaluation script](../scripts/rival/evaluate.py) replays all 12 fits from their saved starting weights. It checks the training budgets and requires matched runtime and simulation sources within each seed. Assemble all three seed directories on the host that will choose the final machines. Run validation, commit the selections and record the hash printed by `select`. The deployment choice includes the two tooth edits and all three mounting parameters.

```sh
python scripts/rival/evaluate.py catalog
python scripts/rival/evaluate.py validation --workers 4
python scripts/rival/evaluate.py select
```

Use the recorded SHA-256 for `SEAL` in the remaining stages. If two players arrive at the same design, run it once per installation. Restore both rotors to their original teeth on the exact same axes for each selected machine. Each record stores an entire installation. Split work by installation with `--offset` and `--stop`, using nonoverlapping half-open ranges on different hosts. Workers share no writable records between hosts.

```sh
for stage in test refine endurance challenge
do
  python scripts/rival/evaluate.py "$stage" --sha256 "$SEAL" --workers 4
  python scripts/rival/evaluate.py "$stage" --sha256 "$SEAL" --verify
done
```

Use the same host for repeated measurements of an installation wherever possible. The trajectory records include source and library hashes. Differences between architectures can affect sensitive turns even with the same source and timestep.

### Verify three turns at the exact step

The [motion integrator](../src/nanollm/gears/dynamics.py) accelerates the driver over the first pitch when starting from rest. To get 48 pitches of motion in total, it sets the end time to `pitch * 48 + 0.5 * pitch`. The original checker used `pitch * 48.5`. These two expressions are mathematically equal. In double precision they can round differently.

The second endurance installation stopped at this check. At 37.11442855377401 ps per pitch, the integrator used 0.004999999402400043 ps per step and the original checker expected 0.004999999402400044 ps. The difference is one unit in the last place. It affects the cold starts on Rivals indices 1, 9, 11 and 29, and on [Fixed Gears](permanent.md) indices 10, 20 and 28. The step counts agree for every installation.

The [endurance reader](../src/nanollm/rival/endurance.py) checks the recorded step **exactly** against the integrator's order of operations. It rejects a changed step count. Only after this check does it use a temporary copy with the factored interval for the existing installation and work tests. Raw records and published time steps retain the value used for motion. The integration, time budget, panel, comparison and acceptance rules are unchanged. The original single-turn check still runs for the other panels.

The [regression test](../tests/test_endurance_grid.py) simulates the affected installation, exercises both verifiers and inspects the resulting archive rows. Replacing the integrator’s actual value by the adjacent floating-point value in either direction must fail.

### What survived validation?

All 78 candidates completed the [selection procedure](../reports/rivals-selection.json) on the same 24 installations, for 7,488 launches. Each cell below gives the best average unshaped score among six candidates. The best original build scored **0.5155**. The numbers here determined the selections.

| Seed | Local | Frozen | Direct | League |
| ---: | ---: | ---: | ---: | ---: |
| 121376 | 0.4646 | 0.5889 | 0.5658 | 0.6032 |
| 584492 | 0.4167 | 0.5617 | 0.5357 | 0.6116 |
| 725903 | 0.5615 | 0.5148 | 0.6198 | 0.6183 |

Every frozen, direct and league run selected the **same two cuts**, driver 0 and follower 59. Their mountings differ. The three league runs selected spacings between 81.34 and 81.57 Å and axial offsets between −5.81 and −5.44 Å. Two direct runs put the follower on the positive side instead. A difference between these policies on the primary test would reflect a choice of mounting at fixed tooth geometry.

There are 13 different selections including the reference. Restoring both sets of teeth gives 13 more machines. We committed these selections and all 48 challenge installations with SHA-256 `b1e9bad34e16afdfde6aca26d92e57a7361d15efcbcc11eb8af0f205b10e67c4` before testing.

## Did learning the tester help?

**Yes for completing a turn.** All three league winners passed more installations in all four starts than their paired direct winners. With the same training budget, league passed all starts in **455/576** seed and installation pairs (79.0%), compared with **386/576** (67.0%) for direct. This is a test of the small geometry networks, separate from the [GPT-OSS repair study](repair-training.md#did-self-play-improve-repairs).

Each designer had to pick one permanent installation geometry before seeing these 192 tests. All six league and direct winners used cuts 000/059. The two groups placed the same teeth differently. The [registered comparison](../reports/rivals.json) gives league a **+0.06079** advantage in score, with a 90% paired interval of **[+0.04391, +0.07766]**. Averaging over the three seeds at each installation, league won 114 and lost 78. The score differences by seed were +0.05673, +0.10084 and +0.02479. The interval resamples installations. It cannot describe the full variation across new training runs or other gear families.

| Validation winner | Launches passed | Passed all four | Mean score | Mean score with original teeth restored |
| --- | ---: | ---: | ---: | ---: |
| Best opening | 590/768 | 110/192 | 0.46671 | 0.01538 |
| Local mutation | 1,706/2,304 | 298/576 | 0.41887 | 0.00549 |
| Frozen designer | 1,902/2,304 | 356/576 | 0.49234 | 0.00324 |
| Direct, uniform tests | 1,974/2,304 | 386/576 | 0.52337 | 0.00700 |
| League, learned tests | 2,126/2,304 | 455/576 | 0.58416 | 0.00095 |

### Where did the extra score come from?

The league machines passed **279** launches that direct missed. Direct passed **127** that league missed. The largest common problem was clearance, with 159 flagged launches for league and 275 for direct. The two groups exceeded the support limit 59 and 127 times, and missed the phase requirement 2 and 43 times. A launch can have several flags.

On the **1,847 shared passes**, the two groups did almost the same work. The league builds needed slightly more energy. These totals compare the same starting modes, loads and directions within each seed. Conditioning on joint success excludes all 406 launches with different verdicts.

| On shared passes | Useful work, eV | Energy supplied, eV | Work / supply | Mean of individual fractions |
| --- | ---: | ---: | ---: | ---: |
| Direct | 79,191.29 | 114,239.11 | 69.32% | 68.97% |
| League | 79,182.56 | 114,879.41 | 68.93% | 68.59% |

Restoring the intact teeth without moving the shafts left the league machines with only 6/2,304 moving passes. At rest the [flexible calculation](static-load.md#did-the-cut-help-the-teeth-hold-torque) favored intact teeth on these same mountings under its own errors and loads. Surviving motion in the rigid simulator and holding a stationary torque after deformation are different requirements.

### Did that advantage last?

| Panel | Direct passes | League passes | League minus direct score | Paired 90% interval |
| --- | ---: | ---: | ---: | ---: |
| First 24 installations, 2.5 fs | 245/288 | 264/288 | +0.05631 | [+0.00158, +0.11469] |
| First 32, three turns | 291/384 | 317/384 | +0.03447 | [−0.02092, +0.09047] |
| 48 chosen challenges | 279/576 | 383/576 | +0.10024 | [+0.06502, +0.13455] |

Halving the step changed 5 of 288 league verdicts and 8 of 288 direct verdicts. Extending to three turns cost 33 and 45 passes respectively. Two of the three league seeds scored lower than direct in the longer test. The average advantage there remains uncertain.

The learned testers favored short pitch times and light loads. On their chosen panel, the mean pitch time was 33.78 ps and the mean load was 733 pN nm. Direct passed all four starts in 19/144 assignments and league in 39/144. This test deliberately uses the learned opponents. It measures a different distribution from the primary comparison.

The four panels required 30,784 launches and 4,489,694,743 integration steps. These counts exclude training and validation.

## Check a comparison

Once every part of the panel is present on one host, use the seal from selection. The [analysis](../src/nanollm/rival/results.py) reconstructs the training returns, challenger probabilities, promoted edits and evaluation contrasts. The raw trajectory step count covers direct computations even when one installed machine represents several named policies. Policy averages give all three seeds equal weight regardless of shared designs.

```sh
python scripts/rival/measure.py --sha256 "$SEAL"
python scripts/rival/measure.py --sha256 "$SEAL" --verify
```

Read `primary` for the test score. The `common` field in each comparison keeps launches where both machines passed. There, `average` weights each such launch equally and `fraction` divides total delivered work by total supplied work. `left_only` and `right_only` count passes lost by the other machine. A higher credited fraction can come entirely from covering additional cases. Check all three measures before describing a gain in energy transfer.

## Read and replay the release

The [dataset builder](../scripts/rival/package.py) and [reader](../src/nanollm/rival/archive.py) are ready for the completed run. They use two separate folders. The dataset contains all training and evaluation decisions and the 88 edited rotors. The [model folder](../cards/rival-policies.md) stores every seed's starting parameters and the trained players in one SafeTensors file. Both folders are required to reproduce the updates, while the [imitation examples](repair-training.md#where-the-labels-come-from) and individual launches can be read using just the dataset.

```sh
python scripts/rival/package.py build
python scripts/rival/package.py audit --dataset-sha256 "$DATA" --model-sha256 "$MODEL"
python scripts/rival/package.py audit --dataset-sha256 "$DATA" --model-sha256 "$MODEL" --verify
```

Use the two printed hashes as `DATA` and `MODEL`. The audit rebuilds the original directory in a temporary folder. It reconstructs each checkpoint, replays every sampled command against the measured trajectories, verifies the validation choices, recalculates the transfer metrics and checks the resulting tables against the archive. No model inference service is involved.

To recover a permanent copy, choose a new directory. The following commands restore every round and replay the policy updates on the current machine.

```sh
python scripts/rival/package.py recover --root runs/recovered-rivals --dataset-sha256 "$DATA" --model-sha256 "$MODEL"
python scripts/rival/train.py --root runs/recovered-rivals/training --verify --portable
```

### Inspect a launch from the coordinates

A `launches` row includes the drawing IDs, the starting driver tooth, actual shaft locations and initial tracking error. The [reader](../src/nanollm/rival/drawings.py) rebuilds the atom positions of a seated launch from the public tables alone. Failures before seating have no initial pose.

```python
from atompile.snapshot import Snapshot
from nanollm.rival.drawings import Drawings

db = Snapshot("artifacts/experiments/rivals")
rotors = Drawings.open(db)
batch = next(db.batches("launches", "train"))
row = next(r for r in batch.to_pylist() if r["status"] != "unseated")
driver, follower = rotors.pose(row)
print(row["id"], row["case"], driver.xyz.shape, follower.xyz.shape)
print(row["failed"], row["credit"])
```

Use `id` and `candidate` to join against `replies`. Candidate zero is the unmodified parent for that decision, including any earlier repairs. The discrete command and the perturbed machine are both recorded. The normalized errors in `installation` perturb the final machine again during the four launches. These are three different points in a repair and should be kept distinct when learning from the traces.

#### Was the saved teacher action enough?

`decisions.output` gives the discrete instruction. In `replies` the corresponding command and the actual promoted assembly can differ by the continuous displacement. The [separate label replay](repair-training.md#can-the-model-reproduce-the-winning-move) tests the instruction itself on the original machine and installation. `targets` gives one row per decision, `target_launches` the four graded starts, and `target_records` the extra simulator evidence. A matching control keeps its original measurements. This means summing the lengths of the two launch tables would double-count some simulations.

```python
from datasets import load_dataset
from statistics import fmean

def read_table(name):
    return load_dataset("nicktitterton/atompile", name, revision="rivals",
                        split="validation", streaming=True)

gains = []
for decision, check in zip(read_table("decisions"), read_table("targets"), strict=True):
    assert check["id"] == decision["id"] and check["command"] == decision["output"]
    gains.append(check["score"] - check["parent_score"])
print(len(gains), fmean(gains))
```

After recovery, `python scripts/rival/label_report.py --root runs/recovered-rivals --verify` checks the paired scores and controls against the published summary. It does not launch new simulations.

The [full command check](repair-training.md#what-survived-without-the-random-shift) covers all 3,456 decisions. On the training split, **1,147** commands improved the unshaped score, **935** tied and **222** reduced it. The generated repair set below groups repeated prompts before deciding which commands to keep.

## Train on changes that worked as written

The [repair-set command](../src/atompile/repair_set.py) prepares two conversational JSON Lines files on a CPU. It needs the Rivals manifest, the two training tables `decisions` and `targets` and four files from `provenance/`. The latter are `layout.json`, `rivals.json`, `catalog.json` and `Diamond_Machine_Parts.LICENSE`. Use the exact Rivals manifest SHA-256 printed at packaging as `DATASET`.

```sh
atompile repair-set artifacts/experiments/rivals runs/repair-lessons --sha256 "$DATASET"
```

For the public release you can skip downloading the full motion traces. From a checkout with the Hub extra installed, request only the two training tables. The [partial downloader](../scripts/download_tables.py) also includes the definitions of the legal commands, the catalog and the notices. Both manifests must agree on every selected file. After download the verification and export work offline. Choose a new output folder if you previously ran the command above.

```sh
python scripts/download_tables.py rivals --table decisions train --table targets train --plan
python scripts/download_tables.py rivals --table decisions train --table targets train
python scripts/download_tables.py rivals --table decisions train --table targets train --verify
DATASET=$(python -c 'import json; print(json.load(open("reports/experiments.json"))["snapshots"]["rivals"]["sha256"])')
atompile repair-set artifacts/tables/rivals runs/lessons --sha256 "$DATASET"
```

Each group starts with a measured original and one or more commands tested without the random shifts from search. The reader matches IDs across shards and groups repeated prompt text only when the precise installation, original design, diagnosis and original score agree. It checks every command against the recorded build. To leave a machine unchanged, repeat its cut codes with zero increments. That answer shares the same fault diagnosis as each proposed change.

| Output | Use |
| --- | --- |
| `supervised.jsonl` | One `prompt` and `completion` for the best strictly improving repair per group |
| `preferences.jsonl` | A `prompt` and its `chosen` and `rejected` answers. The best and worst measured outcomes must differ. If every change hurts, the preferred answer keeps the original |
| `measurements.jsonl` | Join on `id` to see the source decisions, score for each option, hold code and inclusion flags. Keep out of model inputs |
| `selection.json` | Source revision, counts, selection rule and checksums |

The two training files overlap. A single command can appear in both. Ties at either end prefer holding, then the numerically lowest edit. Set `--min-gain 0.01` to require a difference greater than one percentage point in the corresponding comparison. These scores come from four rigid launches at 20 fs. They are sensitive to the time step. No validation or test shards are read. The [registered GPT-OSS experiment](repair-training.md#where-the-labels-come-from) uses the original targets, including the commands that lose their advantage without the extra shifts.

### How many examples survive?

On the complete training split the 2,304 decisions describe 2,217 distinct prompts. At the default threshold, 1,108 prompts have at least one command that strictly improves on holding. There are 1,323 within-prompt preference pairs. Holding wins 215 pairs and loses 1,106. The remaining two pairs compare two edits. Each pair compares a best and worst observed command, including the option to hold.

The [matched supervision study](repair-credit.md#which-decisions-contribute-to-the-gradient) instead counts individual decisions before grouping by prompt. It keeps 1,147 commands with a strict gain. Its later preference run uses new replies drawn during self-play. Those comparisons have different parent machines and a different eligibility test.

### Train on both GPT-OSS leagues

Use `--with-self-play` to add [Repairs](https://huggingface.co/datasets/nicktitterton/atompile/tree/repairs) and [Repair Episodes](https://huggingface.co/datasets/nicktitterton/atompile/tree/repair-episodes) to the original Rivals lessons. These commands use only training tables. They need **4,963,187 bytes** from a clean download, including manifests and source notices. Use a build containing [the three pinned revisions](../reports/repair-pool.json) and install the [Hub dependencies](../RELEASE.md#download-selected-tables) for the first three commands. The export runs offline without Torch or a GPU.

```sh
atompile download rivals --table decisions train --table targets train --limit-mb 6
atompile download repairs --table decisions train --table replies train --limit-mb 6
atompile download repair-episodes --table decisions train --table replies train --limit-mb 6
atompile repair-set artifacts/tables/rivals runs/combined --with-self-play
cmp runs/combined/selection.json reports/repair-pool.json
```

The [exporter](../src/atompile/repair_pool.py) looks for `repairs` and `repair-episodes` beside `rivals`. It checks each manifest against the installed guide and verifies the shards as it reads them. The first 24 decisions and 96 replies of the reset run have to match the other league. Count these records once. **Fourteen more prompts recur after the leagues diverge.** The exporter combines their proposals when the full installation, opening build, diagnosis and opening score agree. It rejects inconsistent grades for the same command.

**Only the five geometry fields cause the measured outcome.** For each sampled reply, use the measured parent diagnosis as the first field in the training answer. Keep the two cuts and three mounting actions unchanged. The six fields must still reconstruct the measured build. This corrects the diagnosis on 1,300 of 2,208 new proposals before grouping. The `observations` array in `measurements.jsonl` preserves every original answer, source ID and candidate number. Use those originals to study diagnosis accuracy. The export uses the physical grade, without the extra training reward. It includes a measured hold in each group.

| Training examples | Distinct prompts | Supervised improvements | Preference pairs |
| --- | ---: | ---: | ---: |
| Rivals | 2,217 | 1,108 | 1,323 |
| Two additional leagues | 538 | 197 | 341 |
| Combined | 2,755 | 1,305 | 1,664 |
| Combined with `--min-gain 0.01` | 2,755 | 1,116 | 1,404 |

The default preferences favor holding on 359 prompts and favor an edit over holding on 1,229. The other 76 compare two edits. The supervised and preference files overlap. Use `id` to join them with the measurements and keep related trajectories together. See the [split audit](data.md#which-repair-examples-can-be-combined). These are new training examples for reuse. The original published models did not train from this combined export.

## Ask a trained tester for an installation

The [example](../scripts/rival/demo.py) tests the most likely installation from a new random menu, tries one greedy edit, and compares the measured launch groups. The output contains the six-field code, with the observed diagnosis supplied by the simulator. Use `--uniform` to take the first installation from the same menu. Neither command modifies the weights.

```sh
python scripts/rival/demo.py --sha256 "$MODEL" --opening 0 --trial 761593 --prompt
python scripts/rival/demo.py --sha256 "$MODEL" --opening 0 --trial 761593 --uniform
```

## Stress a transmission at a fixed duty

Suppose a motor has to deliver 925 pN nm at 42 ps per tooth. Can the learned opponents pick a difficult installation **at those settings**? The [fixed-duty command](../scripts/rival/challenge.py) takes any valid [repair request](repairs.md#make-two-edits-on-a-cpu). It keeps your machine, load and speed. It draws 32 new sets of mounting errors, starting teeth and interaction diameter multipliers. The corresponding values in the old installation are discarded.

```sh
python scripts/rival/challenge.py runs/menu --sha256 "$MODEL" --trial 761593 \
    --request examples/briefs/repair.json
python scripts/rival/challenge.py runs/menu --sha256 "$MODEL" --trial 761593 \
    --request examples/briefs/repair.json --verify
```

The three trained testers all see **your** machine. Each assigns a probability to every option without running it. We center the log probabilities within each tester and average across testers. The largest score wins, with ties going to the earliest option. The first draw stays in the comparison even if it wins. Selection is a hypothesis about difficulty. The only way to check it is to measure the designs.

| File in `runs/menu` | What you get |
| --- | --- |
| `menu.json` | Physical settings for all 32 offers, three probability vectors, ranking scores, zero-based winner and model digest |
| `selected.json` | Repair request for the testers’ choice |
| `uniform.json` | Repair request for the first draw, independent of the ranking |

For a paired comparison, use the same commands on both requests. These are the [hand edits](repairs.md#make-two-edits-on-a-cpu), including the original diagnoses. Mechanical proposals remain valid when the diagnosis is wrong.

```sh
for choice in selected uniform
do
  nanollm repair "runs/hand-$choice" --request "runs/menu/$choice.json" \
      --edits 005000059005007000 000000059003003000 --refine
done
```

You can also pass either request to the [GPT-OSS designer](repair-training.md#export-and-load-the-adapter) or reset the [Gymnasium environment](repairs.md#train-another-policy) on that installation. Generate the menu once and use the resulting files for every method. For repeated trials, vary the seed and use a new output directory. Reusing one selected installation while iterating on a design makes it part of training.

### What happened at 925 pN nm?

The [three fitted testers](../reports/rivals-candidates.json) chose slot 6. With the original teeth and mounting, both that installation and slot 0 failed all four starts. After the two hand edits, **the first random installation was harder**. It lost one launch to the support limit.

| Installation | Span error | Axial error | Attempt 1 | Attempt 2 | Winner at 5 fs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Testers’ choice | +0.170 Å | −0.873 Å | 4/4 | 4/4 | Edit 2, score 0.66529 |
| Uniform draw | +0.017 Å | +0.868 Å | 3/4 | 3/4 | Edit 1, score 0.22294 |

The cold reverse start of the uniform winner reached 9.06 nN at 5 fs against an 8 nN limit. With a failed start the worst term in the grade falls to zero. [Read all 32 measured launches](../reports/fixed-duty.json), comprising four starts for each opening and proposal at 20 fs plus the same four starts for the winners at 5 fs. The testers saw only the opening machine when choosing the installation. This one menu illustrates how the comparison works. Use the separate challenge panel to evaluate the trained policies.
