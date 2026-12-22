# Can a change to the teeth rescue an installation?

Only **one of 320 requests** for the S8–H16 pair in [Full Turns](full-turns.md#which-failures-could-a-better-policy-fix) had an intact mounting that worked in all four conditions. In 310 requests at least one condition defeated every mounting. The other nine could pass each condition separately, at different positions. Among 112 requests at the end of the original ordering, none had a common solution. These [counts](../reports/turn-limits-test.json) motivated the choice of pair.

Try a different shape where the teeth meet. Let a designer choose a cut and an installation together, then let a second player try to break that design. Keep the original limits on force, tracking, clearance and energy balance. A slower machine or a larger support would change the question.

**Scope.** This [experiment](../configs/joint-design.json) revisits known requests with freshly perturbed installations. We have already seen what the stock gears did under the original conditions. The new outcomes concern one gear pair. The teeth are rigid and the drive follows a prescribed motion. No chemical stability or manufacturability claim follows from these simulations.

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

## Rebuild the candidate lists

The [forecast script](../scripts/joint_forecast.py) integrates five operating conditions at each grid position and signed load. Two are alternatives for the nominal speed. Only the applicable one joins the remaining three tests in a given request. This makes 15,180 approximate motions per program. The first 15,180 must reproduce the original estimates for intact S8–H16. Use the completed scan directory for the first two commands.

```sh
python scripts/joint_forecast.py forecast
python scripts/joint_forecast.py forecast --verify
python scripts/joint_forecast.py select
python scripts/joint_forecast.py select --verify
```

Each proposal is a program number and the corresponding three-digit position. Index zero is the intact pair, 1–7 are the earlier suggestions, 8–14 the controls. The forecast table includes the original driver and follower cut numbers as separate columns. The `codes` in the placement record follow program order. The three `best` pairs give the highest estimated mean work on the intact, suggested and control menus respectively.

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
