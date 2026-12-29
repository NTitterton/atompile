# Choosing a mounting for one installation

The [first selector](drive-selector.md) had to pick one machine for **four** installations. Its 382 training menus shared just 36 different sets of operating conditions. What could a designer do with 1,536 independent training installations and a chance to adjust the shafts once at installation time?

In [Shims](../configs/shims.json) the designer knows the starting tooth, mounting errors, pitch time, load and contact scale before assembly. It picks the adjustment once. The same build must then survive eight starts. A second GPT-OSS-120B policy tries to predict a start that will fail. Neither sees the other's move in advance.

On 256 unseen installations, [self-play scored below supervision](#did-self-play-improve-the-mounting). Correcting the mounting using measured errors helped one design. The correction requires information that the earlier selector lacked.

[Inspect the games](../examples/assembly/shims.html) · [Try a mounting on CPU](#choose-a-mounting-for-a-new-installation) · [AtomPile Shims](https://huggingface.co/datasets/nicktitterton/atompile/tree/shims) · [GPT-OSS players](https://huggingface.co/nicktitterton/nanollm/tree/shim-players)

## What the installer can change

Use the same two rotors for every option. S8 is intact and H16 uses [row mask 963](two-drives.md#how-much-can-the-teeth-change). The three original mountings come from [Two Drives validation](two-drives.md#which-machines-survived-validation). We took the three pre-existing designs with these teeth before reading the blind results. Keep the tooth register fixed within each row.

| Fixed option | Corrected option | Source | Spacing, Å | Axial offset, Å | Register |
| --- | --- | --- | ---: | ---: | ---: |
| A | D | Opening | 82.10 | −2.00 | 0 |
| B | E | Model | 81.50 | −5.75 | 5 |
| C | F | Known | 81.60 | −4.75 | 6 |

Round the measured spacing error to the nearest 0.05 Å and the axial error to the nearest 0.2 Å. Subtract those amounts from the nominal mounting to get D, E or F. For example, a +0.13 Å spacing error and −0.34 Å axial error would change A to D at **81.95 Å and −1.60 Å**. The actual installation still adds the original errors. The resulting positions would be 82.08 Å and −1.94 Å.

This requires an accurate estimate of the two systematic biases. The allowed increments are simulation settings. They do not establish that one can build or fit real spacers to these tolerances.

## What both players learn

The designer chooses A through F. The tester chooses a digit. Under prescribed speed, 0 and 1 are forward and reverse in motion, 2 and 3 forward and reverse from rest. Under steady torque, 4 through 7 follow the same order.

The designer gains half a point if **all eight** starts pass, plus half a point if the tester's chosen start passes. The tester gets the negative. With a uniform tester this gives exactly [the earlier joint score](two-drives.md#what-counts-as-a-win) in expectation. The reported score tests all eight starts equally, regardless of what the learned tester chooses.

Train on the best actions by that joint score for four passes. Keep a supervised copy. Make two more copies and train both for another six passes. One faces a uniform tester, the other a second adapter on the same GPT-OSS-120B backbone. Its initial probabilities are uniform because we subtract the original model's logits for the eight digits. Use the whole six-by-eight outcome table for exact policy gradients. Start from scratch with three seeds. The [study settings](../configs/shims.json) fix the optimizer, regularization, controls and comparison.

Before measuring test outcomes, commit all the decisions. The primary comparison is **self-play minus supervision** at 5 fs. Average the three differences for each installation before bootstrapping whole installations in pairs. Compare with choices from the unmodified model, a uniform tester during training, the strongest fixed and corrected options in training, the 32 nearest training settings, uniform random actions and hindsight. Also check the expected result of randomly reassigning the same choices across installations. A reassigned action D, E or F uses the receiving installation's errors.

## What can any of the six mountings achieve?

The [training run](../reports/shims-train.json) measured 1,536 installations at up to 20 fs per step. The six choices give 9,216 assignments. At 23 installations the correction rounded to zero on both axes, so the solver ran 9,147 distinct machine and installation pairs, each with eight starts. That took **73,176 launches and 2,461,368,138 integration steps** on the Spark.

| Possible outcome in training | Installations | Implication for a tester |
| --- | ---: | --- |
| At least one mounting passes every start | 339 | Some choice scores 1 against any tester. |
| Each start passes somewhere, but no mounting passes them all | 439 | Randomizing can protect a designer against a simultaneous move. Once the tester knows the mounting, it can force a failure. |
| At least one start defeats all six mountings | 758 | Even a designer that sees that start in advance cannot fix it here. |

At **631** of those 758 installations, reversing from rest under torque defeated every mounting. Even perfect foresight would let an installer pass all eight starts on only **22.1%** of this training panel. A player allowed to change teeth might have other options.

| Mounting | Speed passes / 6,144 | Torque passes / 6,144 | All eight / 1,536 | Mean joint score | Sole best |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | 5,076 | 2,923 | 139 | 0.37073 | 89 |
| B | 5,598 | 2,762 | 80 | 0.36621 | 101 |
| C | 5,409 | 2,418 | 73 | 0.34224 | 54 |
| D | 5,139 | 2,963 | 140 | 0.37524 | 80 |
| E | 5,981 | 3,062 | 114 | **0.40507** | 254 |
| F | 5,439 | 2,262 | 75 | 0.33777 | 39 |

The [plan](../configs/shims.json) selects A as the fixed control and E as the best correction and the best overall by mean score. D passed every start more often than E, but E passed 941 more individual starts. Picking the best mounting at each site with the benefit of hindsight would score 0.50936.

Of the 1,536 installations, 617 had a single best letter, 732 had ties among two to five letters and 187 had the same joint score for every choice. Supervision used the 1,349 with unequal scores. The later reward updates used all 1,536. Equal scores can conceal quite different ways to fail.

To check the three groups above with the [training reader](#use-the-training-games), use the verified release folder and its manifest digest.

```python
import numpy as np
from atompile import shim_game

bits = np.asarray([r["passed"] for r in shim_game.training(folder, sha256=release)], dtype=bool)
complete = bits.all(axis=2).any(axis=1)
covered = bits.any(axis=1)
print(complete.sum(), (~complete & covered.all(axis=1)).sum(), (~covered.all(axis=1)).sum())
print((~covered).sum(axis=0))
```

## What did GPT-OSS learn on the training games?

Across three seeds, the supervised designer chose E on **4,603 of 4,608** training decisions. Six more passes with equal weight on all eight starts made that 4,608. Self-play chose E on 3,746, A on 669 and D on 193. The unmodified designer chose A everywhere except for 16 choices of D in a single pass through the training set.

| Seed | Supervised score | Uniform tester score | Self-play score | All eight under self-play / 1,536 | Mean tester probability on start 7 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2731503 | 0.40507 | 0.40507 | 0.40120 | 128 | 83.27% |
| 2731504 | 0.40495 | 0.40507 | 0.39551 | 111 | 84.58% |
| 2731505 | 0.40507 | 0.40507 | 0.40210 | 124 | 83.17% |

Both controls passed every start on 114 installations per seed. Self-play sometimes traded away individual passes to gain complete installations. The tester's most likely move on **every training example** in every seed was 7, reverse from rest under steady torque. Its distribution over starts still matters for the gradient. A single difficult launch can dominate that distribution. To find out if the designer actually learned which sites need different mountings, compare the choices to the same mix of letters reassigned across installations.

### How large was the fit?

- The [cached input](../src/nanollm/workshop/shim_prefix.py) contained 532,028 tokens in 1,536 distinct questions. The longest was 347 tokens. Computing block inputs once on the Spark took 673 seconds.
- The [fit](../reports/shims-fit.json) covered **24,759,168 prompt tokens** across the three seeds, counting repeated examples and counting a simultaneous move only once. The optimizer used 340 supervised steps per seed and 576 steps in each reward branch. Each branch used the full table of 48 outcomes for each of its 9,216 training games per seed.
- The 12 adapters each change 331,776 parameters. The final-block fit and scoring on training inputs took 374 seconds and used a peak of 10.05 GB of PyTorch GPU allocations. These times exclude the simulator, data collection and verification. The [CPU audit](../src/nanollm/workshop/shim_audit.py) recovered the recorded means from the training trace to within $3.6\times10^{-8}$.

These scores use the same 20 fs games that trained the models. The primary comparison uses the choices fixed in advance for new settings at 5 fs.

## What did the designers choose before simulation?

After publishing the [training records](https://github.com/NTitterton/atompile/commit/3897631806251e913ea5912f8158b0a720965f72), we scored the 256 new installations without measuring outcomes. We committed [all choices and logits](../reports/shims-choices.json) with SHA-256 `d1fa6a83e51dc2879bcf77bc44e13cb1e81fddceb7ca991e8009507dc38d6f60`. These same choices apply to the two repeat panels.

**Supervision, reward training against a uniform tester and the best training correction all chose E everywhere.** Those controls make identical physical predictions here. All three testers put the most weight on start 7 for every installation.

| Self-play seed | A | D | E | Other letters | Different with all final queries |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2731503 | 32 | 30 | 194 | 0 | 0 |
| 2731504 | 47 | 4 | 205 | 0 | 2 |
| 2731505 | 50 | 2 | 204 | 0 | 3 |

At 160 sites all three self-play designers chose E too. Exactly one deviated at 47 sites, two at 29 and all three at 20. Thus **96 installations** can contribute a nonzero difference from supervision. Keep all 256 in the primary estimate. The fixed rule always chose A. The original GPT-OSS model chose A at 252 and D at four. The 32-neighbor rule chose A through F on 48, 16, 8, 41, 129 and 14 installations respectively.

The [second calculation](#reproduce-the-two-player-fit) changed five of 768 self-play choices, each a different physical mounting. For seed 2731504 it changed E to A on site 15 and E to D on 204. For seed 2731505 it changed A to E on 31, 39 and 215. At site 31 the A minus E logit difference moved from +0.079 to −0.712. Even a clear margin in one calculation can change when the numerical path differs. We keep the original last-query choices. The other designers and the testers gave the same top actions under both calculations.

### Why did site 31 change by so much?

An [additional calculation](../reports/shim-precision.json) after the [choices were fixed](https://github.com/NTitterton/atompile/commit/6ebec764f04e1f30d4a1d56952169ac629a43827) used no simulated test outcomes. It recovered every A–F score under both recorded calculations for all nine trained designers. We kept the first 35 blocks and their input batches unchanged. The reference uses the last query in block 36 and 16 prompts per batch.

| Change in the last block | Different expert sets / 2,304 | Fourth and fifth tied in at least one calculation among changes | Different choices | Still different after matching the expert sets |
| --- | ---: | ---: | ---: | ---: |
| All queries, eight prompts per batch | 21 | 20 | 5 | 4 |
| Last query, one prompt at a time | 23 | 21 | 4 | 4 |

The final layer routes each token to four experts. For seed 2731505 at site 31, both recorded calculations produced the **same vector after attention**. The reference used experts 111, 98, 51 and 88. With all queries, the fourth and fifth experts tied and expert 80 replaced 88. Substituting the second set of experts in the reference calculation moved the choice from A to E and cut the largest absolute difference across the six logits from **0.718 to 0.0084**. The control with the reference sets restored every score exactly.

The other four recorded reversals occurred without changing the expert set for the deciding token. Likewise, processing one prompt at a time in the last block changed the answers for seed 2731504 at site 204 and seed 2731505 at sites 68, 73 and 238 without changing their sets. This second check holds the input to block 36 fixed. A complete one-prompt pass can also change earlier activations.

To repeat on the recorded stack, [prepare the test prefix](#reproduce-the-two-player-fit) and load the exported players. The [diagnostic](../scripts/workshop/check_shim_precision.py) checks hashes and exact logits before comparing rankings. The deployment record remains the source for every policy decision used in scoring.

```sh
python scripts/workshop/check_shim_precision.py --cache "$PREFIX/test" \
    --release artifacts/experiments/shim-players --verify
```

## Did self-play improve the mounting?

**No.** On 256 held-out installations, self-play scored **0.41089** and supervision scored **0.42285**. The difference was **−0.01196**, with a paired 90% interval of −0.02124 to −0.00326. Relative to supervision the mean score across seeds rose on 12 installations, fell on 40 and tied on 204. The result includes all predictions [committed before the simulations](https://github.com/NTitterton/atompile/commit/6ebec764f04e1f30d4a1d56952169ac629a43827).

| Decision | Mean score | Passed all eight starts out of 256 |
| --- | ---: | ---: |
| 32 nearest training installations | 0.42969 | 27 |
| Supervision, training against a uniform tester, or always E | 0.42285 | 23 |
| Self-play | 0.41089 | 21, 22, 20 |
| Unmodified GPT-OSS | 0.37769 | 18 |
| Best fixed mounting in training, A | 0.37744 | 18 |
| Choose with knowledge of every outcome | 0.51733 | 58 |

**What helped mechanically?** E keeps B's register and corrects the two shaft errors. It raised the score from 0.37280 to 0.42285, a gain of 0.05005 (0.03003 to 0.07031). Ten installations passed every start with B, compared with 23 with E. The same correction changed A's score by −0.00220 and C's by −0.01538, both intervals spanning zero. The improvement depends on the underlying mounting. A fixed rule for selecting E still **uses the two measured errors**.

**What did the players learn?** Reverse from rest under torque was the tester's first choice on every installation in every seed. With self-play designs, that start passed 25.39% of the time. A uniformly drawn start passed 73.97% of the time. The tester found a difficult start that an installer could also specify directly. Self-play's score relative to randomly reassigning its own letters across sites was −0.00210 (−0.00956 to +0.00499). These data give little evidence that the designer matched those letters to their installations.

**How much room is there for a better policy?** Only 58 sites have a mounting that passes all eight starts. At 89 more, each start can pass with some mounting but none passes all eight. On the remaining 109, at least one start defeats all six choices. Reverse from rest under torque does so on 95 sites. Beating this limit requires changing what the designer can build or how the gear starts.

The 32-neighbor rule scored 0.00684 above E (−0.01172 to +0.02588). It won on 24 sites, lost on 26 and tied on 206. Its apparent advantage over E is uncertain. Self-play scored 0.01880 below this rule (−0.03678 to −0.00098). The [complete results](../reports/shims.json) include all six letters, seed counts, both drive types, the second attention calculation and the expected score of uniform action selection. Intervals hold the three fits fixed and resample the 256 installations 8,192 times. Comparisons beyond self-play against supervision are secondary.

### What survives a second run?

Compare the same deployments before and after each change. The [repeat analysis](../src/atompile/shim_results.py) below uses only the two public test tables. It measures the self-play score minus supervision, with the difference across seeds averaged within each installation.

| Change | Sites | Original gap on these sites | Gap after change | Shift in gap (90% interval) |
| --- | ---: | ---: | ---: | ---: |
| 5 to 2.5 fs maximum step | 32 | +0.01302 | +0.01367 | +0.00065 (−0.00195 to +0.00391) |
| 16 to 48 pitches | 48 | −0.01259 | −0.02821 | −0.01563 (−0.03863 to +0.00087) |

The 32-site subset already favored self-play at the original step. Comparing its finer result with the main 256-site result would confuse a change of sites with a change of solver settings. The longer run widens the gap in favor of E, although the interval on that change includes zero. Five installations passed all eight starts in each self-play seed on that run. E passed six and the lookup rule passed eight.

On the **same 32 sites** with all three measurements, self-play passed every start in every panel at site 8 for every seed, plus site 25 for the last seed. E never did. The lookup rule did at sites 21 and 25, and A at sites 8, 21 and 25. These examples were identified after evaluation.

Across all physical starts in the 32-site comparison, [21 of 768 speed decisions and 62 of 768 torque decisions changed](../reports/shim-sensitivity.json) at the finer step. The torque count fell by only two as 32 passes were lost and 30 gained. The late speed check failed in 48 of the 62 reversals and was the sole failed check in 23. The median absolute change in late speed among those 62 was 3.91 percentage points of target. A small change in a policy comparison can coexist with uncertain labels on individual machines.

```sh
atompile shims --download --repeats
atompile shims --site 8 --policy league
atompile shims --site 8 --panel endurance --policy supervised
```

`--repeats --json` adds the number of sites in each feasibility group, unavoidable failures by start and the paired change in each comparison. All site numbers are zero-based.

### Three installations you can replay

All examples use the same 15,792 atoms and 23,880 bonds. At a given site only the shaft positions and register change. The first site illustrates a tie. The other two show why different policies chose the same letter for different reasons. We picked the latter two after inspecting the results. These examples illustrate the test, and the full sample determines the comparison.

- **Site 0.** Self-play chose E. Reverse from rest under torque exceeded the 8 nN limit (9.64 nN) and the minimum spacing fell to 0.67694 contact diameters. The lookup rule chose D, which passed this challenge but reached 10.14 nN going forward from rest. Both passed seven starts.
- **Site 8.** All self-play seeds chose A, which passed all eight starts in all three panels. Supervision and lookup chose E. In reverse under torque with the gears already moving, E averaged 87.42% of requested speed over pitches 8–16, below the 90% cutoff. On the 48-pitch repeat it averaged 91.73% over pitches 24–48 and passed. These are separate trajectories with separately rounded step counts.
- **Site 21.** The same three self-play policies chose E. Its peak reaction of 7.88 nN in forward motion from rest met the limit, but minimum spacing of 0.67461 contact diameters fell below 0.68. Lookup chose A, which passed all eight starts on all three panels.

To compare the two choices at site 8, use a checkout with the Hub extra and a C11 compiler. The same `request.json` can be used at several durations. Use a new directory or file for each output.

```sh
atompile shims --download --site 8 --policy league --request a.json
atompile shims --site 8 --policy supervised --request e.json
nanollm drives runs/short-a --request a.json
nanollm drives runs/short-e --request e.json
nanollm drives runs/long-e --request e.json --panel endurance
nanollm pose runs/short-e runs/closest-e --drive torque --case warm_reverse --at closest
```

Open `drives.html` in each run directory. The [pose command](two-drives.md#inspect-a-passing-and-a-failing-start) exports the closest pair and surrounding structure in `pair.mol`, with a separate list of original atom indices. We repeated the six above deployments at 16 pitches and both site 8 choices at 48 pitches on the Spark. All 64 verdicts, failure lists, peak reaction values and brake work values matched their stored measurements exactly.

## Will a single request get the same answer as a batch?

The [last-layer check](#why-did-site-31-change-by-so-much) kept the prompt representation fixed. We also observed different logits when scoring site 0 end to end in a single request. To measure this in the released system, run the [batch comparison](../scripts/workshop/check_shim_batches.py). It keeps the same words, padding, weights, test order, decoder settings and last-token query.

| Name | Prompts at a time in blocks 1–35 | Prompts at a time in block 36 |
| --- | ---: | ---: |
| `published` | 8 | 16 |
| `last` | 8 | 1 |
| `prefix` | 1 | 16 |
| `single` | 1 | 1 |

`predict` recomputes the prefixes and crosses them with both batch sizes in the final block. It checks every original logit before reporting changes. The long run reuses a block's weights across inputs. Each call in `single` processes one fixed-width prompt. The GPU step needs the original inference stack, source checkout, release bundle and pinned GPT-OSS base. Only `score` needs the two public game and decision tables.

```sh
python scripts/workshop/check_shim_batches.py predict --out batches.json
python scripts/workshop/check_shim_batches.py score --download \
  --predictions batches.json --out batch-scores.json
```

This is a deployment check after evaluation. None of these alternative choices replace the committed decisions, enter training or determine which model to publish.

### What changed in single-request serving?

**The original run reproduced exactly at its original batch sizes.** We ran all four paths twice on the Spark and verified the [prediction record](../reports/shim-batches.json). The end-to-end single-request path also matched the separate call on site 0, including the base model's eight digit scores and every score from the first self-play pair.

| Path | Self-play changes / 768 | Affected sites / 256 | Self-play score | Supervision score | Difference (paired 90% interval) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `published` | 0 | 0 | 0.41089 | 0.42285 | −0.01196 (−0.02124 to −0.00326) |
| `last` | 4 | 4 | 0.41073 | 0.42285 | −0.01213 (−0.02148 to −0.00342) |
| `prefix` | 153 | 101 | 0.41431 | 0.42204 | −0.00773 (−0.01457 to −0.00146) |
| `single` | **158** | **101** | 0.41390 | 0.42204 | −0.00814 (−0.01481 to −0.00203) |

The [scores](../reports/shim-batch-scores.json) reuse the same physical tests for every calculation. A change counts one different action at one installation in one seed. All 158 changes in single-request self-play were different physical machines. Of the 768 site and seed pairs, eight lost an all-eight pass and nine gained one. The self-play score shifted by +0.00301 (90% interval −0.00464 to +0.01050). The three self-play seeds passed every start at 22, 21 and 21 installations in single-request serving.

The unmodified model changed five answers out of 256. Supervision changed one in 768, losing one all-eight pass. Uniform-tester training and the learned tester kept every choice. Self-play scored below supervision in all four calculations. The intervals resample installations, holding the batch calculation and the fitted players fixed.

Most sensitivity appeared when changing how many prompts went through the **first 35 blocks** at once. The crossing alone cannot identify the arithmetic operation responsible. To reproduce a particular decision use the recorded batch sizes or the saved scores. For [Rebuild](rebuild.md#how-will-we-tell-whether-learning-helped) the deployment plan uses one prompt at a time in all 36 blocks.

To reproduce the four score comparisons on CPU with the release files from this checkout, run

```sh
python scripts/workshop/check_shim_batches.py score --download --verify
```

### Where do the batches first differ?

A [follow-up trace](../reports/shim-prefix.json) compared the first eight Shims requests through the first 35 blocks. It counts a position as changed if **any** component of its vector differs. These counts detect numerical differences well before deciding which letter to emit.

| Change to the original batch | Real positions checked | After attention in block 1 | Different sets of experts in block 1 | After block 1 |
| --- | ---: | ---: | ---: | ---: |
| Reverse the eight rows, then align them again | 2,771 | 0 | 0 | 0 |
| Replace the padding after each prompt with the token A | 2,771 | 0 | 0 | 316 |
| Keep the first prompt, replace the other seven with later prompts | 346 | 0 | 0 | 32 |
| Keep the first prompt, repeat it in all seven other slots | 346 | 0 | 0 | 48 |
| Process each prompt individually | 2,771 | 2,771 | 48 | 2,771 |

Reversing the batch left real positions identical at all 35 blocks. Replacing the padding changed every real position by the eighth block. Processing a single prompt already gave a different result at the first attention calculation. By block 35, 849 positions had different expert sets between the single and original batches. Feeding each isolated block the original batched inputs reduced that last count to 35. Earlier differences propagate through subsequent blocks.

**Why can a masked token matter?** In this implementation, attention masks out future positions. The feed-forward step still routes the padding through experts. An expert is a small neural network applied to a subset of tokens. The implementation processes tokens for each expert together. Changing the assignment of other tokens changes the work grouped into those matrix products.

We ran a [separate intervention on the first block](../reports/shim-dispatch.json). The expert inputs, assignments and mixture weights of the 2,771 real positions were identical in both versions immediately before the experts ran. We exchanged the assignments at the 301 padding positions while holding their hidden values and mixture weights fixed.

- Changing **only the padding assignments** reproduced the other version's expert output exactly on every real position. It accounted for all 316 changed positions and all 58,582 changed components after the residual connection. The norm of that change was 0.0246% of the original block output norm.
- Changing **only values and mixture weights** at those positions while holding all expert assignments fixed changed no real output.
- Omitting the padding from that expert calculation made the two versions agree. This produced another numerical result, differing at 174 positions from the original padded calculation.

The result localizes one effect to expert grouping on this hardware. It does not explain the difference in attention when batch size changes or establish that another implementation behaves the same way. A fixed prompt width, padding token and batch size all matter for replay. No true answer was used as padding. We did not change the published Shims implementation.

Both scripts require the same GPU stack and model revision as the batch check. Both reports reproduced on a second run on the Spark.

```sh
python scripts/workshop/probe_shim_prefix.py --verify
python scripts/workshop/shim_dispatch.py --verify
```

## Run the mechanical panels

The [schedule](../src/nanollm/workshop/shims.py) checks both independent draws against each other and the [earlier installation lists](../src/nanollm/workshop/two_drives.py). The repeats keep their original decisions and use the first 32 and 48 test installations. Each design at each site requires eight launches. When the rounded correction is zero in both directions the two corresponding action letters share the same measurements.

| Panel | Installations | Pitches | Maximum step, fs | Distinct builds across panel | Launches verified |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train | 1,536 | 16 | 20 | 342 | 73,176 |
| Test | 256 | 16 | 5 | 255 | 12,264 |
| Refine | 32 | 16 | 2.5 | 87 | 1,536 |
| Endurance | 48 | 48 | 5 | 117 | 2,304 |

Use the [training checkout with built kernels](../AGENTS.md#checks) and the published Two Drives selection. The runner writes one checked receipt per installation. It resumes at the first missing receipt on the same build. Verification reconstructs the assigned designs and pass decisions and checks the scalar mechanics. It does not reintegrate the trajectory.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/workshop/shims.py plan
python scripts/workshop/shims.py train --workers 4
python scripts/workshop/shims.py train --verify
```

The training run and its resolution check use the same original verifier. For the 48-pitch repeat, use the [corrected cold-start check](two-drives.md#why-two-verifier-versions-appear-in-the-receipts). The solver, scoring and planned number of steps are unchanged. A single panel must use the same code throughout.

After committing the predictions, set `SHIMS` to the SHA-256 of `reports/shims-choices.json`.

```sh
for panel in test refine endurance
do
  python scripts/workshop/shims.py "$panel" --sha256 "$SHIMS" --workers 4
  python scripts/workshop/shims.py "$panel" --sha256 "$SHIMS" --verify
done
```

## Reproduce the two-player fit

Start in a [GPU training checkout](training.md#execution). `PREFIX` below is a private, empty directory on fast storage or a memory filesystem. It needs about 4 GB in addition to the free space reserve. Keep each panel in its own new subdirectory. These states are temporary and depend on both the base weights and the exact software. The CPU verification path does not need them.

```sh
python scripts/workshop/shim_prefix.py train "$PREFIX/train"
python scripts/workshop/shim_prefix.py train "$PREFIX/train" --verify
python scripts/workshop/check_shim_players.py "$PREFIX/train"
```

The [prefix builder](../src/nanollm/workshop/shim_prefix.py) has no access to simulation outcomes through its inputs. It can run while the mechanical training set is being produced. The optional [player check](../scripts/workshop/check_shim_players.py) uses 32 training prompts with random success indicators. It checks the real projections and optimizers, reloads all four adapters, recomputes both players' objectives on CPU and discards the check weights. Do not score those weights on test.

After the entire training panel passes verification, train all three seeds. The final epoch of each branch is the deployment candidate for that seed. No tuning or model selection uses test outcomes. The GPU limit for this step is 32 GiB of PyTorch allocations, with a separate 12 GB host memory reserve. The CPU verification step requires the tokenizer, the training records and the saved model files. It does not rerun backpropagation.

```sh
python scripts/workshop/shim_players.py fit --cache "$PREFIX/train"
python scripts/workshop/shim_players.py fit --verify
```

Publish the training receipt and the fit report. Then compute the test inputs and the decisions, without launching the test machines.

```sh
python scripts/workshop/shim_prefix.py test "$PREFIX/test"
python scripts/workshop/shim_prefix.py test "$PREFIX/test" --verify
python scripts/workshop/shim_players.py predict --cache "$PREFIX/test"
python scripts/workshop/shim_players.py commit
python scripts/workshop/shim_players.py commit --verify
```

Publish the decision report, then run the [three physical panels](#run-the-mechanical-panels). Use the same decision hash for scoring.

```sh
python scripts/workshop/shim_players.py measure --choices "$SHIMS"
python scripts/workshop/shim_players.py measure --choices "$SHIMS" --verify
```

On a shared machine with vLLM on port 8000, add `--guard-service` to the GPU calls. `--reserve-gb` refers to the filesystem that holds the command's outputs. For the study we used 750 decimal GB on disk and a separate reserve on the Spark's memory filesystem.

### What the players see

The same [prompt](../src/nanollm/workshop/shim_prefix.py) lists the six nominal mountings after correction and the remaining installation conditions. It gives the original errors, which are added to each listed mounting in the solver. The text rounds spacing and axial error to five decimals, pitch time to three, load to two and contact scale to five. It prints nominal positions to two decimals. The solver uses full precision for the errors.

Both players use the same frozen first 35 blocks of [GPT-OSS-120B](https://huggingface.co/openai/gpt-oss-120b/tree/b5c939de8f754692c1647ca79fbf85e8c1e70f8a). Each has **331,776 separate trainable parameters** in the last attention block. Keys and values cover the complete prompt. Only the final query is needed to score the next token. All legal codes occupy single tokens. We also calculate every query in the last block on the test prompts as a numerical sensitivity check. The last-query choices always determine the primary comparison.

The [trainer](../src/nanollm/workshop/shim_fit.py) uses exact expectations over 48 action pairs per installation. If $p$ is the probability of each mounting, $q$ is the probability of each start and $M$ is the matrix of payoffs, the expected score is $p^T Mq$. The designer maximizes this value with a penalty of 0.025 times its KL divergence from the supervised designer. The tester minimizes this value plus 0.05 times its KL divergence from uniform. Each loss holds the other player's probabilities fixed. Gradients for both players are computed before either optimizer takes a step.

The [CPU check](../src/nanollm/workshop/shim_audit.py) recovers the presentations, teacher distributions, expected scores and penalties from the recorded logits. It checks the common first batch in both branches. The deployment record preserves the absolute tester and base logits. Subtract in float32 before taking the argmax over the eight start tokens. Use the six letter scores directly for the designer.

The [analysis](../src/nanollm/workshop/shim_match.py) compares the choices with identical physical outcomes. The nearest-neighbor rule uses squared Euclidean distance on the five normalized continuous settings and breaks distance ties in training order. It ignores the starting tooth. For all choices, ties go to the first maximum. The bootstrap draws entire installations so the matched seeds, eight starts and all choices stay together.

## What can an opponent exploit?

Consider `train.0000`, the first installation in training order. The spacing bias is +0.03373 Å and the axial bias −0.90256 Å. Each cell shows whether that start passed at the 20 fs training setting. A, B and C are the fixed mountings. D, E and F apply the same measured correction to them.

| Mounting | Speed 0 | 1 | 2 | 3 | Torque 4 | 5 | 6 | 7 | Score with uniform starts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 1 | 1 | 1 | 1 | 0 | 0 | 0 | 0 | 0.2500 |
| B | 1 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0.1250 |
| C | 1 | 1 | 1 | 1 | 1 | 0 | 0 | 0 | 0.3125 |
| D | 1 | 1 | 0 | 1 | 1 | 1 | 0 | 1 | 0.3750 |
| E | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 0 | 0.4375 |
| F | 1 | 1 | 1 | 1 | 1 | 0 | 1 | 0 | 0.3750 |

**E wins against uniform starts.** But a tester facing E every time can always pick 7, reverse from rest under torque. Only D passes 7. D fails 2 and 6, which E passes.

**A fair coin between D and E guarantees at least 0.25 expected reward** against a tester who cannot see the draw. Every column has a pass in D or E and passing the selected start pays half a point. Conversely, if the tester chooses equally between 6 and 7, every row fails at least one of those starts. Since no row passes all eight, no designer can guarantee more than 0.25. This proves the value of this simultaneous game given the table. A mixture cannot make one installed machine pass all eight.

The [matrix reader](../src/atompile/shim_game.py) includes a linear program for this hindsight check. It returns one optimal strategy for each side and checks both guarantees. It uses measured outcomes unavailable to the deployed model. Different solvers can return different optimal mixtures.

## Use the training games

The [AtomPile export](../src/nanollm/workshop/shim_archive.py) puts a full training game in one row of `games/train`. With the [base reader](data.md#install-just-the-reader) and a verified edition, the following uses no neural network or compiler. Set `folder` to the dataset folder and `release` to the SHA-256 of its archive manifest.

```python
from atompile import shim_game

row = next(shim_game.training(folder, sha256=release))
assert row["id"] == "train.0000"
matrix = shim_game.matrix(row)
designer, tester, value = shim_game.equilibrium(row)
print(row["prompt"])
print(matrix.mean(axis=1))
print(designer, tester, value)
```

Each action letter has its own row, including when two actions describe the same machine. `candidate` maps those letters to the physical measurements. Join on both `id` and `candidate`, then select `drive` and `case`. Candidate numbers start again at zero for each installation. The `rotors/geometry` table contains the two **finished** atomic graphs. Do not apply a second cut. Use the matching rotor, tooth register and starting tooth when placing them.

### Play a simultaneous game

Install the `rl` extra. The [PettingZoo environment](../src/nanollm/workshop/shim_env.py) accepts only the training table. Here the designer picks E and the tester picks its one failing start.

```python
import json
from pathlib import Path
from nanollm.workshop.shim_env import DESIGNER, TESTER, ShimDuel

env = ShimDuel(folder, sha256=release)
try:
    obs, info = env.reset(options={"id": "train.0000"})
    print(info[DESIGNER]["prompt"])
    _, reward, done, _, result = env.step({DESIGNER: 4, TESTER: 7})
    assert reward[DESIGNER] == 0 and done[DESIGNER]
    with Path("shim-e.json").open("x") as f:
        json.dump(result[DESIGNER]["request"], f)
finally:
    env.close()
```

Use `env.reset(seed=17)` to sample a game. The observation for each player includes `site` with starting tooth divided by seven followed by normalized spacing, axial, load, pitch and diameter errors. The `machines` array has six rows with nominal spacing and axial positions scaled to [−1, 1] and register divided by 15. Both get the same prompt. The action index chooses a letter or digit from `info[player]["actions"]`. Readings become available only after both players commit.

To check the chosen mounting again at up to 5 fs, run `nanollm drives artifacts/verify-e --request shim-e.json` with a C compiler. Open `drives.html` in the output folder. This is a new simulation. The training record uses 20 fs.

### Build or check the dataset

Keep the choice digest in `SHIMS`. Set `RELEASE` to the digest printed by the builder. The audit reads the compressed receipts, checks all physical assignments, recreates the prompt and table columns and compares the policy summaries. It does not need the model checkpoint.

```sh
python scripts/workshop/pack_shims.py build --choices "$SHIMS"
python scripts/workshop/pack_shims.py audit --sha256 "$RELEASE"
python scripts/workshop/pack_shims.py audit --sha256 "$RELEASE" --verify
```

### Does the example survive a smaller timestep?

After inspecting the first training game we ran `nanollm drives` on **all six choices** for that one installation, changing the maximum step from 20 to 5 fs. The replay preserved the six installation requests at full precision. The prescribed-speed verdicts agreed on all 24 starts. The torque verdicts changed on eight of 24.

| Mounting | Torque starts passed at 20 fs | At 5 fs |
| --- | --- | --- |
| A | None | 4 |
| B | None | None |
| C | 4 | None |
| D | 4, 5, 7 | 4 |
| E | 4, 5, 6 | 4, 6 |
| F | 4, 6 | 5 |

E was still best against uniform starts. Its joint score fell from 0.4375 to 0.375. **At 5 fs no mounting passes 7.** A tester picking 7 every time holds the designer to zero even if the designer randomizes. For D, reverse from rest under torque now fails the late-speed and support checks. This one example motivates a separate label check. It cannot measure the frequency of such reversals.

## Are the training verdicts stable at 5 fs?

The [separate resolution check](../configs/shim-resolution.json) was designed after seeing the reversal in the first example. It uses training installations **4 through 131**. The first four had been used to test the release pipeline and are excluded. We compared the proposed inputs and simulator build with the originals before launching the finer simulations. No input comes from the held-out panels.

Keep the same six choices, commands and operating conditions. Repeat each distinct physical build at a 5 fs step limit. Two of the 128 installations have identical fixed and corrected positions. That gives 6,096 new starts, one for each start and distinct physical machine at a site. For the policy comparison each of the six actions still gets equal weight. The question is how often the torque pass decision changes. Report a paired 90% interval over 8,192 bootstrap samples of whole installations.

As additional checks, compare the sets of highest-scoring letters and calculate the expected score at 5 fs of an action chosen from the 20 fs winners, giving ties equal weight. Its shortfall from the maximum at 5 fs measures the cost of trusting the coarser ordering. The value of the game uses hindsight at each timestep. Even a 5 fs calculation can change under further refinement.

```sh
python scripts/workshop/shim_resolution.py --workers 4
python scripts/workshop/shim_resolution.py --verify
```

The new measurements go into a separate `resolution` split. Join `resolution.0004` to `train.0004` by site number, then match the candidate, drive and start. Never concatenate these splits to obtain more independent installations. The [training code](../src/nanollm/workshop/shim_fit.py) uses only the original 20 fs records.

### What changed when we reduced the step?

**The aggregate torque pass count moved by just five, while 421 individual decisions changed.** The [paired measurements](../reports/shim-resolution.json) give every letter equal weight, including the two sites where each corrected letter duplicates its fixed counterpart. Lost and gained count changes from 20 to 5 fs. The intervals are paired 90% bootstrap intervals over installations.

| Verdict | Passed at 20 fs | Passed at 5 fs | Lost | Gained | Fraction changed |
| --- | ---: | ---: | ---: | ---: | ---: |
| Torque | 1,285 / 3,072 | 1,290 / 3,072 | 208 | 213 | 13.70% (11.98–15.46%) |
| Speed | 2,683 / 3,072 | 2,679 / 3,072 | 59 | 55 | 3.71% (2.67–4.85%) |
| All eight starts | 39 / 768 | 41 / 768 | 6 | 8 | 1.82% (1.04–2.73%) |

Counting each physical start just once gives 416 changes among 3,048 torque starts and 114 among 3,048 prescribed-speed starts. All the changed runs reached the end. In 321 of the 416 changed torque starts the failing run missed the late-speed requirement. In 147 it missed only that requirement. The [breakdown](#inspect-individual-starts) allows a run to fail several tests.

The set of best letters changed at 70 of 128 installations. Ties are frequent, and **19 installations had no winning letter in common**. With ties broken uniformly, a winner at 20 fs was still a winner at 5 fs 72.54% of the time. Choosing this way cost 0.0428 points on average (0.0309–0.0555) relative to the best choice with hindsight at 5 fs, which scored 0.5034.

A designer who knew the results in advance could guarantee a positive payoff against any tester in 58 games at 20 fs and 61 at 5 fs. Six lost that property and nine gained it. This check measures sensitivity to the solver settings on training cases. Both settings approximate a rigid machine. We kept all original training labels and the separate 5 fs test as planned.

The [longer and finer training repeats](mounting-repeats.md) use the same training IDs. Choosing a winner at 5 fs [cost 0.01619 points at 1.25 fs](mounting-repeats.md#what-changed-at-a-smaller-step) compared with picking the best after seeing that run. A simple [second attempt](mounting-repeats.md#did-the-benefit-survive-refinement) helped over 16 pitches. The longer comparison was sensitive to step size. These measurements remain separate from the supervised and self-play fits.

## Choose a mounting for a new installation

The [CPU lookup](../src/atompile/shim_lookup.py) uses the same training rule as the 32-neighbor comparison. It can suggest a mounting from your measurements without the base model or any test results. Install the package with the `hub` extra. Run in a fresh directory.

```sh
atompile suggest-shim --download --demo --request local.json
atompile suggest-shim --input local.json --method best --request global.json
nanollm drives runs/local --request local.json
nanollm drives runs/global --request global.json
```

The demo uses a starting tooth of 0, a spacing error of +0.13 Å, an axial error of −0.34 Å, a 925 pN nm load and 42 ps per pitch. The nearest 32 installations recommend D. The best letter across all training installations is E. `--method fixed` considers only A–C and `--method adjusted` only D–F. `--json` gives the six historical mean scores, the selected request and, for the local rule, the 32 training IDs and squared distances. These means describe the training cases. Test the actual installation before relying on the choice.

For your own case pass `--input` with this JSON shape. You can also give a complete `nanollm drives` request. The lookup ignores its choice of machine, preserves its installation and checks that any normalized fields agree. Use just the six physical inputs when editing.

```json
{
  "start": 0,
  "span_error_angstrom": 0.13,
  "axial_error_angstrom": -0.34,
  "load_pn_nm": 925,
  "pitch_ps": 42,
  "sigma_multiplier": 1.0
}
```

The [installation range](../configs/rivals.json) covers teeth 0–7, spacing error ±0.23 Å, axial error ±0.92 Å, load 650–1,200 pN nm, pitch time 32–52 ps and contact scale 0.99–1.01. The rule compares the five continuous coordinates after normalizing by their respective half-ranges. It preserves the starting tooth for simulation. An exact tie goes to the first letter.

On the demo, D and E each passed seven starts in fresh 5 fs simulations. D exceeded the reaction limit going forward from rest under torque (8.35 nN). E exceeded it in reverse from rest (11.17 nN) and violated clearance on the same start. The first self-play designer chose E, and its tester selected reverse from rest under torque. For this exact comparison use `--request local.json` with the adapter command below. Its own `--demo` flag draws a different installation.

## Check the policy results without a model

The [standalone reader](../src/atompile/shim_results.py) uses two tables per comparison from the Shims release. Install the [base package](../README.md#run-the-gears-on-your-cpu) and the `hub` extra for downloads. A local copy also works offline without that extra. For a checkout without a Shims entry in `atompile find`, first build or download the release with an updated guide.

```sh
atompile shims --download
atompile shims --panel refine
atompile shims --panel endurance --json
atompile shims --site 0 --request installation.json
nanollm drives runs/installation --request installation.json
atompile shims --resolution --download
```

The first command reads `games/test` and `decisions/test`. It checks choices against logits, joins them to the measured outcomes, and requires repeats to keep the same input and decision. For each policy it shows the score and the number of installations passing all eight starts in each of the three runs. Controls that use no training seed have the same count in all three columns. Intervals resample installations after averaging seed differences. `oracle` uses hindsight. `uniform` gives each letter the same probability, including duplicates.

Use `--site` for one six-by-eight grid and the tester's choice. The optional `--request` file contains a complete machine and installation for the [CPU simulator](two-drives.md#change-the-teeth-or-mounting). It defaults to the first seed and self-play designer. Try `--policy supervised` with the same `--site` and `--seed` for comparison. For a longer or finer repeat, give **both** commands the same `--panel` argument. The file preserves the physical inputs, while the panel controls the step limit and duration.

The final command reads only `games/train` and `games/resolution`. It reports how often each drive's pass labels changed at the finer step, counting letters and distinct physical builds separately. It also computes the average score lost by choosing a 20 fs winner, giving each tied winner equal probability.

### Inspect individual starts

[Open the game viewer](../examples/assembly/shims.html) from a local checkout. It combines all 336 evaluation games and the 128 paired training games at both resolutions. Each row gives one mounting. Each cell gives the pass decision for a single start. Select a cell to see the failed checks, the coordinates and the original outcome for a repeat. On evaluation games the three designer buttons show the chosen mounting against the same tester. The tester always acts without seeing the designer's move.

The [sensitivity script](../scripts/workshop/shim_sensitivity.py) asks which checks were violated when changing the step limit changed a verdict. This is a descriptive follow-up. It counts each distinct machine at each installation once. `any_failure` counts every failed check, so one changed start can appear several times. `only_failure` counts starts with exactly one failed check. Differences in physical readings cover changed verdicts where both runs completed. A failure category describes the recorded symptom. It does not identify the cause of the divergence.

These commands retrieve the four small game and decision tables and three measurement tables, then build the inspection page locally. Run inside the source checkout.

```sh
atompile shims --download
atompile shims --resolution --download
python scripts/workshop/shim_sensitivity.py --download --verify reports/shim-sensitivity.json
python scripts/workshop/shim_view.py
python scripts/workshop/shim_view.py --verify
```

A saved request uses the selected machine and full-precision installation. The [drive command](two-drives.md#change-the-teeth-or-mounting) can repeat all eight starts. For a 20 fs training example it runs the corresponding 5 fs comparison.

### Measure energy on the same starts

The joint score rewards passing starts. The reported work credit combines two different quantities. Under prescribed speed it uses delivery divided by supply. Under torque it compares delivery to work at the ideal speed and caps the ratio at one. A credit of one therefore means something different on each drive.

We added a [separate energy comparison](../scripts/workshop/shim_work.py) after the training panel and before measuring any test outcomes. The original comparison and decisions stay fixed. Compare self-play to supervision first, then to training with a uniform tester, the best letter in training, nearest neighbors, the best fixed letter and the base model.

For each drive, match the installation, direction, starting speed and training seed. Count joint passes, then divide total brake work by total supply on those passes. Supply is positive input work plus any decrease in stored mechanical energy. The same physical launch can enter for several seeds. A deterministic rule uses the same answer against every seed. Report the eligible seed and start combinations and number of contributing installations. Keep all seeds and starts at one site together in each of 8,192 bootstrap draws. For the 90% interval, use the 5th and 95th percentiles of the paired differences of fractions. Count draws with no common passes and leave their ratios undefined.

Each comparison has its own subset. A high delivered fraction on an easy subset can coexist with many failures elsewhere. Read the pass counts and work totals together. The code below uses only the test split of `games`, `decisions` and `measurements` after the public release.

```sh
python scripts/workshop/shim_work.py --download --verify reports/shim-work.json
```

### Did it deliver more work per unit supplied?

The [matched energy report](../reports/shim-work.json) compares self-play with E, the choice shared by supervision and uniform-tester training. Fractions divide total work delivered to the brake by total energy supplied on the same passing seed and start combinations.

| Drive | Common passes / 3,072 | Sites | Self-play | E | Difference in percentage points (90% interval) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Prescribed speed | 2,912 | 256 | 68.683% | 70.155% | −1.471 (−1.766 to −1.193) |
| Steady torque | 1,544 | 210 | 99.088% | 99.101% | −0.013 (−0.024 to −0.001) |

At prescribed speed self-play delivered 0.33% more brake work but required 2.48% more supply. The torque difference was very small. When comparing self-play to the 32-neighbor rule, self-play delivered a larger fraction at prescribed speed (+1.350 points across 2,892 common passes) and a smaller fraction under torque (−0.036 points across 1,388). The lookup rule had more installations pass all eight starts. Selecting for passes alone can miss costs in the drive system.

All values describe a rigid simulation. In particular, the high torque fractions cover starts that both machines completed successfully. A real motor, bearings, material losses and control electronics would require additional measurements.

## Pick a mounting with a trained adapter

The [player](../src/nanollm/workshop/shim_player.py) reads the conditions once. The designer predicts the letter and the tester predicts a likely failure on the same prompt. For a recorded choice use a training checkout with the published decision report. This path reads no GPT-OSS weights.

```sh
python scripts/workshop/select_shim.py artifacts/recorded-shim --recorded 0
nanollm drives artifacts/retry-shim --request artifacts/recorded-shim/request.json
```

A new prediction requires the pinned checkpoint and the [verified adapter bundle](../src/nanollm/workshop/shim_package.py). The first seed, 2731503, always supplies the default self-play weights at the root of the bundle. This choice precedes the training results. All reported comparisons include **all three** seeds.

```sh
python scripts/download_experiments.py shim-players
python scripts/workshop/select_shim.py artifacts/shim-demo --demo
python scripts/workshop/select_shim.py artifacts/shim-control \
  --request artifacts/shim-demo/request.json --policy supervised --seed 2731504
```

Use `--seed` to choose 2731503, 2731504 or 2731505 and `--policy` to choose `league`, `direct`, `supervised` or `base`. The tester is always the corresponding seed's final self-play opponent. The letter can come from any of those four designers. Both predictions are simultaneous. The tester does not inspect the selected mounting. Neither call measures a pass. `choice.json` records both calculations and `request.json` gives the primary choice to the simulator.

For your own installation, pass a [drive request](two-drives.md#change-the-teeth-or-mounting). Only the installation is used. The six machines are derived from the same three fixed bases as in training. Remove the optional `normalized` array before editing physical inputs. The batch dimensions for a single prediction differ from those for the formal test. They can cause numerical changes. Use `--recorded` to reproduce the published answers.

### Check all twelve adapters

Use the published choice hash in `SHIMS`, the Shims archive manifest digest in `RELEASE` and the adapter manifest digest printed by the exporter in `PLAYERS`. The audit requires the tokenization files and PEFT. It checks all 12 adapters and rebuilds the policy objectives and outcomes from `games/train`, `games/test` and the recorded model scores. It loads the target modules without allocating a full copy of the base parameters.

```sh
python scripts/workshop/export_shims.py build --choices "$SHIMS" --manifest "$RELEASE"
python scripts/workshop/export_shims.py audit --model-sha256 "$PLAYERS"
python scripts/workshop/export_shims.py audit --model-sha256 "$PLAYERS" --verify
```

### Repeat every prediction from the base model

[The full replay](../scripts/workshop/replay_shim_players.py) starts from the pinned base weights and the exported bundle. It builds the 256 prompts again, runs the first 35 blocks and checks the digest of the activations in memory. It then loads all twelve adapters into the final block one at a time. Each pass compares every logit and every action with the committed scores. This includes the frozen model and the second attention calculation.

```sh
python scripts/workshop/replay_shim_players.py --model-sha256 "$PLAYERS"
```

A [fresh GPU replay](../reports/shim-replay.json) on the Spark matched the hidden-state digest and all 23,552 logits and 3,328 decisions in **each** calculation. An independent run on the same host verified the report. In a one-prompt call on test site 0 the predictions still selected E and 7, but their logits differed from the recorded batch. The output for a single input can be sensitive even when the batch replay is exact.

This check targets the recorded numerical stack, batch sizes and GPU. A different stack can change one score without changing the chosen letter. The check reports a mismatch in that case too. You do not need cached activations, training logs or the original simulation directories for this step.
