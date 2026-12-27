# Can a change to the teeth rescue an installation?

Only **one of 320 requests** for the S8–H16 pair in [Full Turns](full-turns.md#which-failures-could-a-better-policy-fix) had an intact mounting that worked in all four conditions. In 310 requests at least one condition defeated every mounting. The other nine could pass each condition separately, at different positions. Among 112 requests at the end of the original ordering, none had a common solution. These [counts](../reports/turn-limits-test.json) motivated the choice of pair.

Try a different shape where the teeth meet. Let a designer choose a cut and an installation together, then let a second player try to break that design. Keep the original limits on force, tracking, clearance and energy balance. A slower machine or a larger support would change the question.

**Scope.** This [experiment](../configs/joint-design.json) revisits known requests with freshly perturbed installations. We have already seen what the stock gears did under the original conditions. The new outcomes concern one gear pair. The teeth are rigid and the drive follows a prescribed motion. No chemical stability or manufacturability claim follows from these simulations.

## What changed on the 112 reserved requests?

**Changing the H16 teeth helped substantially. A fixed cut did as well as the learned choice.** No intact proposal passed all four launches. Ten installations did with an edited follower. In 38 of the 112 requests even the selected edit failed every condition.

The [precommitted comparison](../reports/joint-lock.json) was the suggested-menu self-play choice against the intact option. The score increased by **0.11201**, with a paired 90% interval of **0.09581 to 0.12933**. There were 74 improvements, 37 ties and one loss. The score combines coverage and delivered work, so this difference cannot be read as an efficiency gain on already functioning machines.

| Decision on the same 112 requests | Mean score | Mean credited work | Launches passed / 448 | All four / 112 |
| --- | ---: | ---: | ---: | ---: |
| Original teeth, learned mounting | 0.00936 | 1.87% | 16 | 0 |
| Suggested menu, supervised | 0.11700 | 19.08% | 147 | 9 |
| Suggested menu, direct reward | 0.12137 | 19.38% | 149 | 10 |
| Suggested menu, self-play | 0.12137 | 19.38% | 149 | 10 |
| Same self-play without the extra prompt state in the final choice | 0.12137 | 19.38% | 149 | 10 |
| Use cut 059 throughout, choose the mounting per request | **0.12262** | **19.63%** | **154** | **10** |
| Matched menu, self-play | 0.01493 | 2.99% | 21 | 0 |
| Choose after seeing all eight suggested-menu outcomes | 0.14004 | 22.52% | 175 | 11 |

[Measured comparisons](../reports/joint-design.json) · [One row per decision](../reports/joint-design.csv) · [5 fs launches](../reports/joint-test.json.gz) · [2.5 fs launches](../reports/joint-refine.json.gz)

### Which part of the design mattered?

- **The cut.** In 97 requests the policy kept S8 intact and removed both flanks, upper and lower rows on H16. That is program 1, cut 059. It removes 928 sites and adds 320 H caps. In the remaining 15 requests it chose program 6, cut 060, which removes the tip and diagonal rows as well. Putting the original teeth back on the chosen mounting reduced passes from 149 to 15. Keeping the edits and restoring the intact proposal's mounting retained 133 passes and six complete requests. The estimated score benefit of the new mounting with the same teeth was 0.01797 with a paired interval of −0.00340 to 0.03966.
- **The candidates.** Among the eight suggested-menu proposals, at least one could pass every launch in 11 requests. Among the eight matched proposals, none could. Self-play on the suggested menu beat its counterpart on the matched menu by 0.10644, with a paired interval of 0.09017 to 0.12397. That compares two specific menus on one gear pair. The earlier model proposed the edits before this test. No discovery on a new rotor family is implied.
- **The policy.** Direct training and self-play made exactly the same 112 choices, down to the mounting code. Removing the extra GPT-OSS state at the final choice also left all 112 unchanged. The supervised choice differed just once. Always taking the first suggestion, 059, coincided with the fixed edit selected on training. Self-play scored 0.00124 lower than this fixed rule, with an interval from −0.00423 to 0.00162. A simple always-059 control belongs in subsequent experiments.

### Why run the full simulation?

The [early screen on reserved cases](../reports/joint-screen-test.json) predicted only **one of 12** successful assemblies among the 1,680 initial proposals. Another five predicted successes failed. Across 6,720 launches it found 144 passes, missed 317 and predicted 189 additional passes that failed. The estimates are useful for proposing candidates but unreliable as acceptance decisions.

Across 1,180 distinct refinement launches for 16 requests, changing the step from 5 fs to 2.5 fs reversed **16 pass flags**. At the selected assemblies the count changed from 21 to 24 of 64, while fixed 059 went from 22 to 26. The intact option passed one at either resolution. The favorable comparison with the original teeth survives this check. We should be cautious about small differences between good edits.

## Choose the edits before testing

Use the earlier [GPT-OSS assembly adapter](synthesis.md#can-the-designer-improve-a-fixed-installation). It ranked eight edits at each of two positions on the first three prompts in each of eight operating conditions. Give the first choice eight points, the second seven, down to one. Pool all 48 lists. Break ties by the two edit numbers. Every list began with the intact part. Keep that option and the next seven in the [pooled order](../reports/joint-menu.json). The most popular edit appeared on 44 lists. It removes recurring rows from the 16-tooth follower. After replacing lost bonds with hydrogen it saves 608 sites.

| Rank after intact | Edited gear | GPT-OSS cut | Points | Control cut |
| ---: | --- | ---: | ---: | ---: |
| 1 | Follower | 59 | 253 | 38 |
| 2 | Follower | 57 | 155 | 6 |
| 3 | Follower | 17 | 114 | 35 |
| 4 | Follower | 52 | 92 | 3 |
| 5 | Driver | 45 | 87 | 59 |
| 6 | Follower | 60 | 80 | 51 |
| 7 | Driver | 54 | 77 | 13 |

The control set also includes the intact part. For each new edit, order the remaining candidates by a seeded hash and take the first that changes the same side. Sample without replacement, excluding the seven suggestions. This matches the number of edits and the affected gear. The number of atoms removed may differ. Both sets reuse the original [deletion and capping rules](../src/nanollm/gears/carve.py). See the [menu builder](../src/nanollm/gears/joint.py) for the exact tally.

## Propose the whole machine

For each of these 15 pairs, scan all 25 axis spacings, 13 offsets along the shaft, three tooth indices, 192 input angles and 49 tracking errors. This measures energy, three force components, two torques and two minimum distances at **137,592,000 stationary poses**. Use the original coordinate system even if a cut changes the gear radius. Use the edited follower’s own inertia for the [interpolated approximation](fast-turns.md).

Each set gives eight pairs × 75 positions. The frozen [motion.direct selector](fast-turns.md#try-the-language-and-motion-model) proposes a single position per pair using the original printed observation, its GPT-OSS-120B state and all 300 motion estimates for that pair. Only the estimated motions change with the edits. The language model originally saw a stock pair and an XYZ placement task. It has no direct textual description of a new cut. The second policy chooses between the eight assembled machines. It receives their geometry, cuts, estimated motions and the request. Neither player observes the new installation errors.

Independently, pick the highest estimated mean work fraction over the original 75 intact options and over all 600 options in each set. Count failed estimates as zero. Resolve equal scores in catalog order and then XYZ order. These are physical search controls. They can use placements the first selector discarded.

## Measure the real choices in the simulator

Keep whole prompts together in their [original ordering](full-turns.md#build-or-check-a-local-snapshot). Within each signed load and pitch period take positions 1–20 for training, 21–26 for validation, and all remaining positions for evaluation. This gives **160, 48 and 112** installations. Only training requests supplied the edit lists. Full Turns studied the original stock launches for all three groups. The new perturbations and outcomes are separate.

Add one hidden error vector per request, shared by all designs and all four conditions. The seed and scales are in the protocol. Draw signed integer deviations by hashing the seed, prompt ID and parameter name, separated by zero bytes. Reduce the digest modulo twice the bound plus one and subtract the bound.

| Parameter | Range | Application |
| --- | ---: | --- |
| Spacing | ±0.040 Å | Add to each test position |
| Axial offset | ±0.180 Å | Add along the shaft |
| Load | ±2% | Multiply the signed test load |
| Interaction diameter | ±0.1% | Multiply the test scale |

Use the [nominal, closer, farther and cold reverse tests](../configs/robust.json), including overloads and speed changes. Run 16 pitches at 5 fs, or stop at loss of mesh or collision. Count any failure as zero. The test suite measures resisted motion, including conditions outside the wording of the short trial. Rerun every candidate and search control at positions 27 and 28 in each operating group with a 2.5 fs step. Repeated physical settings in a request share a simulation.

## Train a designer and a tester

For each installation let `d` be the four credited fractions of work delivered by one design. Score it by averaging the mean and the minimum of `d`. The designer receives half the mean plus half the value in the condition picked by the tester. The tester gets its negative. The simultaneous game lets a tester put extra weight on one weak condition. A pure choice facing its worst tester earns exactly the evaluation score.

1. Fit a supervised selector to the best design in each training request, splitting a tie equally. Start from the saved GPT-OSS state. Only the small chooser is trainable in this experiment.
2. Train two continuations from the selected supervised checkpoint. One directly optimizes the score against the worst condition. The other plays sampled rounds against a learning tester and earlier opponents. The tester sees the same menus and no simulation grades when choosing. Give the two continuations the same number of designer decisions.
3. Train a second self-play chooser without the prompt state. All choosers inherit the same first-stage proposals, so this comparison isolates the extra state in the final decision.
4. Repeat on both sets of edits with three seeds. Select checkpoints by validation score, preferring the earliest maximum. Average design probabilities across seeds and take the first maximum. Freeze the test decisions before starting the direct evaluation.

## What counts as an improvement?

The primary result is the change in score from the intact option to the self-play choice among GPT-OSS suggestions. This combines extra design freedom, the larger search and the trained choice. Compare self-play to supervision and to direct reward on the very same proposals before attributing a gain to the opponent. Compare the two equally sized menus to assess the edit suggestions. Also report all four passes, individual launches, average credited delivery, a fixed edit chosen on training, the most frequently suggested cut and the strongest result available among the eight proposals in hindsight.

Use 8,192 paired bootstrap samples within signed load and pitch period. Keep the four conditions and every competing design together. Use the 5th and 95th percentiles. The intervals concern installation sampling on this pair. They exclude uncertainty over different gears or retraining. For the selected machine also test two variants on the same installation. Restore the original teeth at the new mounting, and retain the chosen teeth at the original policy’s mounting. These diagnostic swaps help distinguish the effects of changing shape and position.

## Recreate the contact scans

From the checkout, install the project requirements and build the contact kernels as in the [main guide](../README.md). The first command is optional. It checks the pooled votes against the two original metadata files in a local copy of AtomPile v1. The menu and CAD needed for the measurements already ship with the project.

```sh
python scripts/joint_scans.py --source artifacts/snapshots/v1/atompile
python scripts/joint_scans.py --workers 4
python scripts/joint_scans.py --verify
```

The [sampler](../scripts/joint_scans.py) writes 1,125 arrays under `runs/joint/scans`, about 4.4 GB in total. Several invocations can share the same directory on one host. Each worker checks a digest before reusing existing work. Verify once all workers have stopped.

### Did the original contacts repeat?

The Mac and Spark gave identical [audit reports](../reports/joint-stock.json) comparing the frozen AtomPile v1 scan to the new Spark scan of the same intact gears. Across **73,382,400** stored numbers, 42 differed by one or two float32 increments. The changes affected four energies, 28 force components and ten torques. Neither minimum distance changed. The audit records the location, both readings and both array hashes at each of the three tooth indices.

| Comparison | Changed | Total |
| --- | ---: | ---: |
| Stationary readings | 42 | 73,382,400 |
| Predicted motions with any changed reading | 18 | 15,180 |
| Estimated passes on requested mountings | 0 | 96,000 |
| Estimated credited work on those mountings | 0 | 96,000 |
| Positions chosen by highest mean estimate | 0 | 320 |
| Positions chosen by the motion and GPT-OSS policy | 1 | 320 |

Each of the 320 requests uses 75 positions under four conditions. These grades reuse the approximate motions above. The learned selector also consumes features from failed motions. One changed choice came at **request 247** in the S8–H16 order, position 26 in the group with −810 pN nm load and 18 ps per pitch. The original selector picked `410` and the repeat picked `311`. This request is in validation. None of the training or test first choices changed. Equal predicted grades alone would have missed this difference.

Keep the intact forecast fixed at the v1 readings as specified before the second scan. The [forecast calculation](../scripts/joint_forecast.py) checks the independent repeat first, then reconstructs the original grid using the sparse record, verifies its digest and reproduces every original forecast. For programs 1–14 use the new scans directly. This preserves an established baseline and leaves a small difference in how the two sets of inputs were generated. The audit concerns numerical reproducibility of one pair. It gives no general bound on the sensitivity of a different edit.

Run `python scripts/joint_stock.py --verify` with a local copy of the original v1 `gear_fields/test` shards and the new scan folder. With the [new fields alone](#read-the-edited-atom-positions), the forecast verifier can also reconstruct and check the original S8–H16 grid.

## Rebuild the candidate lists

The [forecast script](../scripts/joint_forecast.py) integrates five operating conditions at each grid position and signed load. Two are alternatives for the nominal speed. Only the applicable one joins the remaining three tests in a given request. This makes 15,180 approximate motions per program. The first 15,180 must reproduce the original estimates for intact S8–H16. Use the completed scan directory for the first two commands.

```sh
python scripts/joint_forecast.py forecast
python scripts/joint_forecast.py forecast --verify
python scripts/joint_forecast.py select
python scripts/joint_forecast.py select --verify
```

Each proposal is a program number and the corresponding three-digit position. Index zero is the intact pair, 1–7 are the earlier suggestions, 8–14 the controls. The forecast table includes the original driver and follower cut numbers as separate columns. The `codes` in the placement record follow program order. The three `best` pairs give the highest estimated mean work on the intact, suggested and control menus respectively.

## Check the screen before trusting it

An approximate simulation can fail in two different ways. It can rule out an assembly that would have worked, or it can recommend a design that fails on contact. A correct estimate that some mounting works is less useful if it points to the wrong one.

Before simulating the new installations, count how many positions the approximation expects to work in all four conditions. Count again after reducing the 75 positions to one proposal per program. The learned choice uses the estimated motion, but its objective includes partial delivery. It may prefer a different position from the one expected to pass all four.

After the test, compare forecasts with direct outcomes on **all 15 proposals per reserved request**. Include designs that no final policy preferred. Count the intact program once, giving 1,680 proposed assemblies and 6,720 launches. Study one launch, all four at the same assembly and the existence of some four-pass design in a menu. In the last comparison, check whether the two methods identified at least one *common* design. Report failures in both directions and the signed forecast bias in credited delivery. Use equal weight per request, program and stress.

The screen sees nominal placements. The measured drives include hidden installation deviations. The disagreement includes that extra uncertainty and any approximation error. Neither these diagnostics nor the measurements on unselected programs enter the first-stage fit.

Use the [screen checker](../scripts/joint_screen.py) after the forecast and mounting commands above. The first command uses no launch outcomes. Reserve `--test` for the final measurement archive.

```sh
python scripts/joint_screen.py
python scripts/joint_screen.py --verify
python scripts/joint_screen.py --test
python scripts/joint_screen.py --test --verify
```

### What did the approximation predict?

The Spark evaluated [227,700 approximate motions](../reports/joint-forecasts.json) in 649,660,158 integration steps. Both computers reproduced the [4,800 mounting decisions](../reports/joint-mounts.json), including the decisions with very small probability margins. The minimum gap between the highest two probabilities was 3.50 × 10⁻⁷ on the Mac and 3.82 × 10⁻⁷ on the Spark. The decision check requires agreement on the winning position.

**Only 26 of 360,000 request, edit and position combinations** were predicted to pass all four stresses. Every one used the first GPT-OSS suggestion, cut 59 on the follower. It removes 928 atoms from six recurring rows and adds 320 hydrogen caps. The pair then has 15,792 sites, down from 16,400. One motion estimate can contribute to many grades on overlapping grids.

| Requests | Combinations | Predicted four-pass combinations | Requests with at least one | Still available among the 15 proposals |
| --- | ---: | ---: | ---: | ---: |
| Train, 160 | 180,000 | 13 | 8 | 6 |
| Validation, 48 | 54,000 | 2 | 2 | 2 |
| Test, 112 | 126,000 | 11 | 7 | 6 |

The [screen report](../reports/joint-screen.json) uses no direct launch outcomes. The identical intact option appears in both menus and counts once here. Across the 320 requests, the highest estimated mean credit in the suggested menu chose program 1 on 213 requests. This concentration makes the fixed first edit a particularly important control. It also means an apparently large difference between the two menus could depend on a single drawing.

## Read the edited atom positions

[Download Edited Fields](https://huggingface.co/datasets/nicktitterton/atompile/tree/edited-fields) as a separate AtomPile edition. It contains **137,592,000 stationary poses**, 227,700 motion estimates, the exact atom positions and the bonds for the 15 pairs. Each estimate combines several stationary measurements. A completed estimate can still miss a design limit.

**Use the distance columns before fitting forces.** The [audit](../reports/edited-fields-audit.json) counted 35,176,298 poses (25.57%) with minimum separation below 0.5 Å. In these collisions the interaction routine uses a floor on distance to keep the arithmetic finite. The reported distances themselves remain uncapped. For collision detection keep these examples. To study ordinary contacts, exclude rows with `distance_a < 0.5` first and set a separate limit on `r_over_sigma` appropriate to the task. Even a pair above the distance floor can be deep in the repulsive regime.

Fetch only the drawings and one field shard to try this example, about 88.5 MB including the notices and manifests. Row 9,172,800 is the first pose of program 1. `--take 1` selects the shard that contains it, which has 3,057,600 rows.

```sh
python scripts/download_tables.py edited-fields --table programs train --table sites train --table bonds train
python scripts/download_tables.py edited-fields --table fields train --offset 9172800 --take 1
```

Use the [Edited Fields reader](../src/nanollm/gears/edited_fields.py) on a copy of the dataset. The three reference tables contain all 16 drawings, including both intact rotors. This example reconstructs one installation with the first suggested cut and recomputes its contact energy using a neighbor search. The reader holds the drawings in memory and streams the measurements one row group at a time.

```python
import json
from pathlib import Path

import numpy as np
from atompile import rotors
from atompile.snapshot import Snapshot
from nanollm.gears.edited_fields import Drawings

pin = json.loads(Path("reports/edited-fields.json").read_bytes())["sha256"]
db = Snapshot("artifacts/tables/edited-fields", sha256=pin)
parts = Drawings(db)
rows = db.batches("fields", "train", offset=9_172_800, take=1)
pose = next(rows).to_pylist()[0]
assert pose["program"] == 1
a, b = parts.place(pose)
pairs = rotors.contacts(a, b)
print(len(a), len(b), len(pairs["contact_index"]))
np.testing.assert_allclose(pairs["energy_ev"].sum(), pose["energy_ev"], rtol=1e-5, atol=1e-5)
```

This example produced 4,518 driver atoms, 11,274 follower atoms and 14,929 interacting pairs from the public download. See the [card](../cards/edited-fields.md) for the two coordinate systems, the distinction between clearance and contact diameters, and the split by edit. Use `fields.slabs` to recover arrays with shape `(13, 192, 49, 8)` in axial offset, drive angle, tracking error and observable order. Each program has three starting indices and 25 shaft spacings.

### Recreate the measurements from the dataset

The [checker](../scripts/check_edited_fields.py) compares the drawings against the cut recipes and every forecast against the registered table. It reconstructs each original scan file in memory, checks the SHA-256, and evaluates the moment balance at every point. On three poses per file it sums forces and torques over atom pairs from a SciPy neighbor search. These sums use a second implementation of the same interaction, so agreement addresses numerical consistency, without testing the physical model itself.

The full [audit](../reports/edited-fields-audit.json) recovered all 1,125 arrays bit for bit on the Mac after measurement on the Spark. It repeated the independent sums on 3,375 poses. The maximum scaled moment residual over the entire grid was 5.85 × 10⁻⁸, below the 2 × 10⁻⁶ limit.

For this check fetch the whole edition. Pass a **new** output directory to `--recover` for a 4.4 GB copy of the original arrays. Omit the option to verify without writing the arrays. The last command also needs the C compiler and the forecast table.

```sh
python scripts/download_experiments.py edited-fields
FIELD_DIR=artifacts/experiments/edited-fields
FIELD_SHA=$(python -c 'import json; print(json.load(open("reports/edited-fields.json"))["sha256"])')
python scripts/check_edited_fields.py "$FIELD_DIR" --sha256 "$FIELD_SHA" --recover runs/rebuilt-scans
python scripts/joint_forecast.py forecast --root runs/rebuilt-scans --verify
```

To assemble a fresh copy after making and verifying the scans and forecasts, use `python scripts/edited_fields_package.py` with unused output paths. [Packaging](../scripts/edited_fields_package.py) checks for unchanged float32 bits after Parquet compression. It stores the **fresh** intact field. See the repeat calculation above before comparing intact motion estimates.

### Predict without reading outcomes

Use the completed forecast table and receipt. The [reader](../src/nanollm/gears/joint_motion.py) checks every grid address and the original mask for absent readings. Fetching and replaying the recorded states requires no GPU.

```python
import json
from pathlib import Path
from nanollm.gears import joint_motion

pin = json.loads(Path("reports/joint-forecasts.json").read_bytes())["sha256"]
forecasts = joint_motion.Bank.open(joint_motion.TABLE, sha256=pin)
rows, states = joint_motion.questions()
prompts = [row["prompt"] for row in rows[:8]]
moves, search, margin = joint_motion.propose(forecasts, prompts, states[:8])
print([joint_motion.ta.CODES[i] for i in moves[0]])
print("Estimated best program and placement index", search[0].tolist())
```

### Grade the physical launches

From the checkout, use a single simulator build per stage. A plain stage command prints its size and schedule. Each job keeps all four trials for one assembly on one request. A second invocation on the same computer can share the queue. A finished measurement worker may have skipped jobs still held by others. Wait for all workers before verification.

```sh
for stage in train validation
do
    python scripts/joint_launch.py "$stage" --workers 4
    python scripts/joint_launch.py "$stage" --verify
    python scripts/joint_launch.py "$stage" --read
done
```

The [launcher](../scripts/joint_launch.py) records a hash of the source and solver build, the exact perturbations and all results, including failures. Verification packs the measurements into one compressed JSON file per stage. Use `--read` on another computer to recheck geometry, the initial conditions, energy balance, limits and work credit. The `test` and `refine` stages additionally require the frozen predictions, including all control programs.

## Reproduce the chooser training

Use the [train environment](training.md) and the verified training and validation archives above. These commands train small networks on observations from GPT-OSS-120B. The backbone, its recorded 2,880-dimensional states, the previous assembly adapter and all first-stage selectors stay fixed. The new weights are downstream policy networks. They cannot generate unrestricted structures.

```sh
python scripts/joint_fit.py fit
python scripts/joint_fit.py fit --verify
python scripts/joint_fit.py fit --repeat
python scripts/joint_fit.py seal
python scripts/joint_fit.py seal --verify
```

The [fitter](../scripts/joint_fit.py) can only load the two development stages. Verification checks the training statistics and runs the selected weights again. Repeating retrains from scratch and checks every parameter on the same host. Sealing commits to each player's program number on the 112 test requests. Each number selects the pair of edits **and** the fixed first-stage position for that pair. Test measurements include all 15 first-stage choices, the three physical searches and the two swaps. When several choices specify the same machine, measure it once for that request.

### Observations

The [input code](../src/nanollm/gears/joint_picker.py) reads 33 request features and centers the GPT-OSS prompt state using only training observations. Divide all channels by their common root mean square after centering. For each candidate give both players 102 additional numbers.

| Input | Width | Contents |
| --- | ---: | --- |
| Tooth changes | 30 | For each rotor, an edit flag, ten row indicators, site loss in thousands, caps divided by 500, fractional change in moment of inertia and radius change in Å |
| Mounting | 8 | Spacing relative to original radii, axial shift, nonlinear terms and tooth index flags |
| Approximate motion | 60 | The [same 15 readings](fast-turns.md#what-is-being-compared) for each of four conditions |
| Estimated result | 4 | Mean, minimum, score and pass fraction |

The [designer](../src/nanollm/posttrain/joint_policy.py) shares one scoring function across all eight candidates. Moving an option within the list moves its score with it. A 32-channel request representation conditions 64 channels per candidate. A second 32-channel layer produces one logit per option. The tester pools means and maxima before predicting four condition logits. Reordering the candidates preserves its output. The extra chooser without a prompt state still gets all physical features, and its first-stage proposals were made with GPT-OSS.

### Budget and opponents

Run seeds 711, 1699 and 4021 separately on each edit set. Draw minibatches of 48 training requests with replacement. Every 60 updates evaluate the pure first choice on 48 validation requests and retain the earliest maximum of the mean score. Use AdamW with weight decay 0.01 and clip gradient norms at one.

- Use 240 supervised steps at learning rate 0.001. Equal best choices split the target probability, including cases where no option works.
- Start both continuations at the best supervised checkpoint. Sample eight choices per request for 360 updates at learning rate 0.0003. For direct reward, supply half the mean and half the minimum from the four recorded returns. For self-play, use the stress chosen by the tester instead of the minimum.
- Share four rounds per request between the two current policies. In four more rounds each current player faces a draw from the past population of the opponent. Average the saved distributions equally, starting with the supervised designer and uniform tester, and adding the current opponents every 60 updates. Update the tester at learning rate 0.001.
- Apply REINFORCE with the other seven samples for the same request as the baseline. Use entropy weight 0.01 and penalize KL divergence from the supervised designer at 0.02. The tester receives only the entropy bonus and its negative game reward.
- Repeat supervision and self-play without the second-stage prompt state. Across the two edit sets and all seeds the protocol specifies 138,240 supervised presentations, 829,440 direct reward decisions and 2,488,320 sampled games including historical opponents. These reuse the measured payoffs.

Compare the models on the same first-stage choices. The predicted-work control chooses the highest estimated score, resolving ties at seven decimals in favor of the earlier option. The fixed control chooses one program for every request by its measured mean training score. It still uses the request's proposed position for that program. Test decisions average probabilities over the three fitted seeds, round to ten decimals and use the first maximum.

### Which decisions changed before the test?

The [training run](../reports/joint-fit.json) used 9,600 training launches and 2,880 validation launches. The Mac reproduced all six fits from their seeds. The Spark then loaded those weights and independently reproduced the [1,792 decisions](../reports/joint-lock.json) for the 112 reserved requests. The table gives average **validation** utility for one choice per request. Failures receive zero credit.

| Chooser | GPT-OSS suggestions | Matched edits |
| --- | ---: | ---: |
| Intact | 0.86% | 0.86% |
| First edit | 16.59% | 1.25% |
| Fixed edit chosen on training | 16.59% | 1.49% |
| Best predicted score | 14.83% | 0.45% |
| Supervised | 16.03% | 1.50% |
| Direct reward | 16.30% | 1.72% |
| Self-play | 16.08% | 1.55% |
| Self-play without the second prompt state | 16.08% | 1.80% |

On the suggestion menu the tester-trained designer, the direct-reward designer and the designer without the second prompt state made **the same 112 decisions**. Each chose program 1 on 97 requests and program 6 on 15. The supervised designer differed once. With matched edits, direct reward differed from self-play six times and removing the second prompt state changed 48 decisions.

These counts already limit what we can learn from the direct measurements. Any improvement over the intact pair in the suggestion menu is shared by three methods. The 15 disagreements with the fixed first edit isolate the contribution of changing the edit with the request. The first-stage selector is shared throughout.

For a single fixed design, direct reward uses the minimum against all four stresses exactly. Sampling a tester changes how much weight each stress receives during learning. The opponent can change generalization through this weighting. It cannot expose another stress outside the four measured here.

## Compare the frozen decisions

After measuring and verifying `test` and `refine`, run `python scripts/joint_results.py` and repeat with `--verify`. The [analysis](../scripts/joint_results.py) keeps all the options for one installation in the same bootstrap draw. In each comparison the reported difference is the value for the game choice minus the value for the named alternative. The first set of comparisons uses the suggestions. The `matched` section uses the game choice from the other seven edits and its own controls.

- `complete` counts requests where all four motions pass, and `passed` counts individual successes. For differences, compare fractions. The work credited on a failed launch is zero. Common-pass delivery has a changing denominator and is descriptive only.
- `hindsight` chooses the highest score among the eight proposed assemblies after inspecting their measured outcomes. `available` counts common solutions among those eight. Neither search exhausts the 600 combinations of edit and position.
- `restore_teeth` returns to the intact pair at the chosen mounting. `restore_mount` moves the chosen teeth to the intact proposal's mounting. Each swap uses the same four hidden errors. The three `best` controls choose from all available positions by **approximate** mean work before seeing a direct outcome.
- The CSV gives the code, program number, four pass flags, four credited fractions and score per decision. The request index starts at one within S8–H16. Several rows may refer to a single experiment. For the refinement check count each distinct installation, program, code and condition once.

## Ask for an edited assembly

Use `nanollm joint` after installing the core package. No Torch or GPU is needed for the 320 saved S8–H16 observations. The selector replays the first-stage placement network against the estimated motions of all 15 programs. It then evaluates the joint designer and tester for the eight programs in one menu. The test outcomes are never inputs to this command.

In a source checkout, all three files are already present. With a wheel, run `nanollm joint fetch` once. It downloads up to 19,135,573 bytes from [a pinned GitHub revision](https://github.com/NTitterton/atompile/tree/965ac521d6537108a71360159c1e84a4d9c283ad) to `$XDG_CACHE_HOME/nanollm/joint` (default `~/.cache/nanollm/joint`). Each file is checked for byte length and SHA-256 before use. To supply the two policies yourself, use `fetch --table-only` and pass `--weights` to the commands below. The selection and simulation commands always work offline once the inputs are present.

```sh
nanollm joint fetch
nanollm joint fetch --verify
nanollm joint choose --index 1
nanollm joint choose --index 1 --library matched --policy direct
nanollm joint choose --index 1 --policy league --out suggested.json
nanollm joint simulate runs/edited-demo --index 1 --draw 480 --against intact --workers 2
```

Use an **S8–H16 index** from 1 to 320 in the original order for this pair. The whole Full Turns set uses a different 1–960 index. For a new S8–H16 request, supply `--state observation.safetensors` in place of `--index`, using the [recording guide](fast-turns.md#use-one-prompt-on-another-computer). The first-stage policy requires a GPT-OSS observation even when the final selector is `no_state`. Replaying an observation does not re-encode the text.

| Option | Decision |
| --- | --- |
| `league` | Self-play designer on this menu, the default |
| `direct`, `supervised`, `no_state` | Three fitted comparisons using the same first-stage proposals |
| `intact`, `first_edit`, `fixed` | Uncut teeth, first edit, or best training program by measured average |
| `estimated` | Best estimated score among the eight proposals |
| `search`, `search_intact` | Best approximate mean delivery over all 600 or 75 positions |

Use `--seed` for a single chooser fit. Without it, the chooser averages the three action distributions. The first-stage selector always uses the original ensemble. The `probabilities` in each proposal are probabilities of selecting that design. They are not predicted probabilities of passing. `stress` gives the learned tester distributions. An estimated score of zero may mean that no candidate survived a screening criterion.

### Check a proposal under load

The [direct simulator](../src/nanollm/gears/joint_live.py) builds a private copy of its kernels with a C11 compiler. It recomputes the initial two-pitch observation from the original uncut machine before testing either design. A mismatch with the language observation stops the run.

- `--draw` takes an unsigned 32-bit integer to make a new reproducible installation, shared by both players. Omitting it uses the study's deviations for that prompt. `--refine` adds the 2.5 fs integrations. Repeated choices share measurements.
- `--against` takes the same names as `--policy`. To propose your own comparison, replace `--against intact` with `--manual 1 220` for program 1 at the central trial position. Manual choices can use any of the 15 programs.
- The new folder contains `decision.json` and `measurements.json`. Each seated nominal launch gives a `pose.xyz` and a `pose.npz` with atomic numbers, positions in Å, zero-based bonds, driver count and starting pose. Folder names contain the program number followed by the XYZ code. The nominal pose includes installation error. A machine can seat and still fail in operation.

On a clean wheel install on the Mac, the first example selected program 1 with XYZ code 201, installing 15,792 atoms at 81.10 Å spacing and −4.00 Å axial shift. Draw 480 produced one successful launch out of four at 5 fs (5.26% utility) and zero successes for the intact pair at 401. Eight trajectories were needed. The measured result is for one installation. Repeated runs on that installation do not replace the paired test or validate a material.

## Play the joint design game

This [dataset](../cards/joint-design.md) uses two small tables for the game. The `requests` table has the printed task, language-model state, menu of mountings and features of the candidates. The matching `payoffs` table holds four measured grades per candidate. `Requests.open` works with no payoff files on disk. `Game.open` reads the two tables only for the requested split. Keep all test data closed until after committing your choices.

For an installation, the tester can put half the weight on its chosen stress, with the remaining half shared equally among all four. A designer choosing a single assembly earns the four-condition evaluation score when the tester picks the costliest failure. The tester gets the negative of that payoff. This simultaneous one-step game can also be used to learn randomized strategies.

```python
import json
from pathlib import Path
import numpy as np
from nanollm.gears.joint_game import Game

root = Path("artifacts/experiments/joint-design")
pin = json.loads(Path("reports/joint-dataset.json").read_bytes())["sha256"]
game = Game.open(root, sha256=pin)
payoffs = game.matrices("suggested")
assert payoffs.shape == (160, 8, 4)
intact = np.zeros(len(game), dtype=int)
print("Intact on training installations", game.score(intact))
print("First cut against reverse", game.play(0, 1, 3))
```

`play` uses local zero-based actions. Action 0 always selects the intact pair. For actions 1–7, the suggested menu uses the same program number. The matched menu adds seven. The mount code belongs to this request and can change when the same program is used in a different installation. `score` accepts a vector of **global** program numbers, one per request. It always evaluates a fixed design against its worst pure condition.

### Train a policy against a tester

Install the RL extra. The [PettingZoo environment](../src/nanollm/joint_duel.py) gives both players a copy of the same inputs, including an eight-row candidate matrix. The `programs` and `codes` arrays identify the corresponding cuts and mountings. The tester chooses 0 for nominal, 1 for near, 2 for far or 3 for reverse. Rewards and the four measured credits appear only after both moves.

```python
from nanollm.joint_duel import DesignerEnv, JointDuel

duel = JointDuel(game, menu="matched")
view, info = duel.reset(seed=63, options={"index": 0})
print(info["designer"]["prompt"])
print(view["designer"]["programs"], view["designer"]["codes"])
_, rewards, done, _, detail = duel.step({"designer": 1, "tester": 3})
print(rewards, detail["designer"])

env = DesignerEnv(duel)
obs, _ = env.reset(seed=63)
next_obs, reward, ended, truncated, info = env.step(0)
print(reward, info["case"])
```

The Gymnasium wrapper draws the tester's move before observing the action. It uses a uniform distribution by default. For a fixed opponent, pass `tester=probabilities` to `DesignerEnv` with one four-way probability vector per request. Use the two-player interface to update both opponents during training. For high throughput, `game.matrices()` gives all designer and tester payoffs in one call. Repeated plays reuse the same physical labels.

### Reconstruct a launch

Choose the installed coordinates from `launches`. Those positions already include the errors and stress offsets. The first three tables with drawings are shared across all splits. A failed seating attempt has no initial pose.

```python
from atompile.snapshot import Snapshot
from nanollm.gears.edited_fields import Drawings
from nanollm.gears.joint_archive import pose

db = Snapshot(root, sha256=pin)
drawings = Drawings(db)
starts = db.batches("launches", "train")
row = next(r for batch in starts for r in batch.to_pylist() if r["status"] != "unseated")
driver, follower = pose(drawings, row)
print(row["program"], row["code"], row["case"], len(driver), len(follower))
```

### Build and check the game tables

After training and the final direct simulations, use the [package builder](../scripts/joint_package.py). It requires the completed Edited Fields receipt. The [audit](../scripts/check_joint.py) reconstructs all launch summaries and validates the measurement hashes. It then recomputes the utility against every tester action, reloads the learned policies from the checkout and checks the decisions committed before evaluation.

```sh
python scripts/joint_package.py
GAME_DIR=artifacts/experiments/joint-design
GAME_SHA=$(python -c 'import json; print(json.load(open("reports/joint-dataset.json"))["sha256"])')
python scripts/check_joint.py "$GAME_DIR" --sha256 "$GAME_SHA"
```
