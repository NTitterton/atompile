# Which repairs should a language model imitate?

**Question.** If we know what happened when someone executed a six-token command exactly, is that a better way to choose training examples than keeping the same number at random?

[The original fit](repair-training.md#what-did-the-supervised-model-learn) missed a simple hold rule on validation exact matches. In the [label audit](repair-training.md#what-survived-without-the-random-shift), 1,147 of 2,304 training commands raised the physical score when executed without the exploration noise. Those observations motivated this [follow-up protocol](../configs/repair-credit.json). We defined it after the first live training round and before consulting any transfer score. It shares the original deployment panel. The [paired results](#did-filtering-help-after-remounting) compare the same machines.

## Which decisions contribute to the gradient?

Both new models start with the same frozen GPT-OSS-120B and the same initial LoRA factors as the [original supervised model](../reports/repair-supervised.json). The diagnosis sees all 2,304 training examples. The five mechanical fields get credit on 1,147 of them.

- **Gain** uses every command whose measured unshaped score exceeded its parent's on the original installation. Hold the four launches and installation errors fixed for the comparison.
- **Random** matches the number of such examples separately within each combination of trajectory seed, strategy and first fault. Rank all decisions in the group by a fixed hash of their IDs and take the required count. Some useful edits naturally occur in both groups.

For each retained command multiply the loss on each of the five edit fields by 2,304 / 1,147. For every other command multiply those five losses by zero. Keep the diagnosis loss untouched. Sum and divide by six times the full batch size. This preserves the total weight assigned to the mechanical fields over one epoch. Use the same permutation, optimizer, prompt cache and 360 updates in both fits. Take the final checkpoint of each. Neither the labels nor the results for validation seed 725903 enter those decisions.

### Repeat the choice of examples

The two [training lists](../reports/repair-credit-masks.json.gz) share 621 examples. Their identifiers join to the `id` column in the Rivals `decisions` and `targets` training tables. The data-only check reads the latter, including every decision that did not receive credit. Pass the pinned Rivals manifest digest.

```sh
python scripts/workshop/masks.py --verify --dataset-sha256 "$RIVALS"
```

To reproduce the [optimizer run](../src/nanollm/workshop/filtered.py), keep the [original two sets of cached states](repair-training.md#prepare-and-supervise) and the [command trials](repair-training.md#can-the-model-reproduce-the-winning-move). The first command below checks every decision directly against the measured trajectories. The second checks cached labels against the exact commands and uses the two lists to weight the loss. Add `--guard-service` when sharing the Spark with a running local inference server. Repeat the fit command to resume.

```sh
python scripts/workshop/masks.py --verify
python scripts/workshop/filter.py
python scripts/workshop/filter.py --verify
```

The final command verifies the selected factors and checks the counts, optimizer steps and original checkpoint for each run. It does not recompute gradients.

## Can self-play improve a filtered model?

For a third policy, start with **Gain** and learn from the [original live matches](repair-training.md#run-live-self-play). For each of the 288 parent decisions, form at most one pair of sampled proposals.

1. Require identical diagnosis tokens. All proposals in a group saw the same physical measurements.
2. Compare the four-start score, without shaping. Pick the largest gap of at least 0.01, breaking ties by the earliest winner then earliest loser. Skip a group with no such pair.
3. Use [direct preference optimization](https://arxiv.org/abs/2305.18290) on the five edit fields. The reference is a frozen copy of Gain. For each proposal, subtract its reference log probability from its current log probability, summing over its five conditional choices. Subtract the loser's sum from the winner's sum to obtain `d`. Minimize `softplus(−0.1 d)`, averaged over pairs in that round.

Reuse the exact frozen activations for the sampled prefixes. Take one gradient step per nonempty round in chronological order, repeat three times and keep the final policy. Regularization, learning rates and norm clipping for AdamW match the online run. This tests whether the **Preference** policy learns from replaying a previous model's encounters. It adds no physical launches during training.

### Reproduce preference training

The [implementation](../src/nanollm/workshop/preferences.py) compares proposals only within one prompt and one fault code. A different sampled diagnosis can change the entire continuation. A wrong diagnosis can still occur on both sides of a pair. The logged reply IDs give the round and lineage. Candidate numbers run from one through four. The likelihood uses the actual frozen prompt and extension states recorded at the time of sampling.

After the 24 rounds of live training and both filtered fits, use the original training environment. Repeating the fit checks the saved point and resumes after the last completed update.

```sh
python scripts/workshop/preferences.py pairs
python scripts/workshop/preferences.py pairs --verify
python scripts/workshop/preferences.py fit
python scripts/workshop/preferences.py fit --verify
```

The two verifiers check the measured pair list, parent policy, training receipts and the identities of saved checkpoints. To repeat the pairing from the published `repairs` data alone, use `python scripts/workshop/preferences.py pairs --verify --dataset-sha256 "$DATASET"`. This opens only the four columns `id`, `candidate`, `code` and `grade` of the `replies` training split. To inspect an individual comparison, match both `id` and `candidate` to the four measurements in `launches`.

The [99 qualifying pairs](../reports/repair-pairs.json.gz) span all 24 rounds. The median winning margin was 0.1723 on the unshaped score. The first eight rounds contributed 49 pairs, the middle eight 28 and the last eight 22. These are selected differences between replies on training installations. They do not estimate the benefit of training on the replies.

## How did the fits differ?

Both masked runs finished 360 updates. Each used 1,901,815 training tokens in each of five passes. Every pass kept 1,147 of the 2,304 commands for the five edit losses. Both started at 3.8264 nats per field on the same validation seed. The last epoch was fixed in advance.

| Final validation results out of 1,152 | All labels | Random | Gain |
| --- | ---: | ---: | ---: |
| Mean loss in nats per field | 1.1688 | 1.1876 | 1.3359 |
| Correct diagnosis | 686 | 690 | 666 |
| All six fields correct | 230 | 233 | 117 |

See [the original fit](../reports/repair-supervised.json), [Random](../reports/repair-random-fit.json) and [Gain](../reports/repair-gain-fit.json). Each field saw the preceding **target** numbers. The largest difference in individual field accuracy between the two masked fits was the tooth register, 847 correct for Random and 674 for Gain. Repeating the register is common among the training winners. The original model made [227 of its 230 exact matches](repair-training.md#how-many-exact-matches-actually-change-the-machine) on commands that did nothing.

The [preference run](../reports/repair-preference-fit.json) completed 72 further updates, one per training round in each of three passes. Averaging the logged losses by pair gives 0.6635, 0.5890 and 0.5790. Each pass contains the same 99 pairs. These are training losses recorded before the corresponding update. To compare the quality of the designs, measure the assemblies on separate installations.

### Check productive commands separately

We added this diagnostic after observing the validation counts above. Use the original validation inputs with the three new adapters. Each saved prediction covers all six positions with the preceding labels supplied. The [analysis](../scripts/workshop/imitation.py) checks both masked runs against their original epoch records. It separates commands by whether they changed the parent and, when changed, by the outcome of the actual command without jitter.

```sh
python scripts/workshop/imitation.py predict --credit --guard-service
python scripts/workshop/imitation.py measure --credit
python scripts/workshop/imitation.py verify --credit
```

Only the first command runs on the GPU. To check the grouping and results with the public files alone, use `verify --credit --dataset-sha256 "$RIVALS" --model-sha256 "$MODEL"` with the Rivals dataset and the Repair Credit model. The public check reads saved conditional predictions.

### How many useful edits did the models reproduce?

**None of Preference's 222 exact matches changed the machine.** On the 549 commands that actually raised the score, Preference got all five geometry fields right three times with the correct diagnosis supplied. In each case it missed the diagnosis when asked to predict it. [Conditional predictions](../reports/repair-credit-imitation.json.gz) and [grouped counts](../reports/repair-credit-imitation.json) cover all 1,152 validation rows.

| Validation check | Random | Gain | Preference |
| --- | ---: | ---: | ---: |
| Correct diagnosis, out of 1,152 | 690 | 666 | 511 |
| All six fields on unchanged builds, out of 442 | 230 | 115 | 222 |
| All six fields on improving edits, out of 549 | 3 | 2 | 0 |
| All five edit fields on improving edits, out of 549 | 4 | 2 | 3 |
| Mean loss on improving edits, nats per field | 1.6043 | 1.5326 | 4.9127 |
| Mean loss on all commands, nats per field | 1.1876 | 1.3359 | 3.4432 |

No policy exactly matched any of the 41 ties or 120 changed designs that scored worse. Filtering reduced the mean loss on useful edits slightly compared with Random, but did little for exact commands. After preference training even the loss for the diagnosis alone rose from 1.023 to 4.602 nats. The pair objective omits that field. The attention and output updates are shared across positions.

These counts measure agreement with a single recorded action given its preceding labels. A designer could find a different solution. See the [transfer results](#did-filtering-help-after-remounting) for what the machines actually did.

## What decides the comparison?

**Primary contrast** is Gain minus Random on transfer to new installation errors. Use the [same two attempts](repair-training.md#compare-successive-edits), 96 sessions, controller, unshaped score and resampling procedure. Keep all three policies in each batch. Always try the second change on the first proposal. Commit the best measured build at 20 fs from each session before launching any checks at 5 fs. Check the original installation separately.

Compare Preference with Gain, Gain with the original supervised checkpoint, and Preference with both the original self-play policy and the fixed engineering rule. Report the common successful launches separately to distinguish energy delivery from coverage. The [untouched comparison](../configs/repair-training.json) remains the primary study of live self-play. No choice of epoch, example weight or deployment rule in either study uses the transfer measurements.

## Repeat the deployment test

The [runner](../scripts/workshop/credit_test.py) reuses the existing controller, trial batching, prompts, continuous installation errors and measurement checks. Its three internal slots are `base → random`, `sft → gain` and `league → preference`. Those names on the left preserve the original dispatch order. The deployment report uses the policy names on the right, and includes the exact factor hashes.

```sh
python scripts/workshop/credit_test.py fit --resident --workers 4
python scripts/workshop/credit_test.py fit --verify
python scripts/workshop/credit_test.py select
python scripts/workshop/credit_test.py select --verify
```

Use `--resident` only on a free GPU. The default streams one layer at a time. Commit the selection before using its printed digest as `FILTERED`. Use the original [120B](repair-training.md#compare-successive-edits) and [control](repairs.md#local-inference-and-replay) digests for `REFERENCE` and `CONTROLS`. The same host and numerical build must perform the tests. The final [analysis](../src/nanollm/workshop/credit_test.py) requires identical measurements whenever two studies deploy the same machine under the same conditions.

```sh
python scripts/workshop/credit_test.py test --sha256 "$FILTERED" --workers 4
python scripts/workshop/credit_test.py test --sha256 "$FILTERED" --verify
python scripts/workshop/credit_test.py measure --sha256 "$FILTERED" \
    --reference-sha256 "$REFERENCE" --control-sha256 "$CONTROLS"
python scripts/workshop/credit_test.py measure --sha256 "$FILTERED" \
    --reference-sha256 "$REFERENCE" --control-sha256 "$CONTROLS" --verify
```

### Did the selected builds change?

Only **Gain** changed the starting tooth register. Before the fine tests, the three [sets of committed designs](../reports/repair-credit-selection.json) showed a large difference in how the policies used their two attempts.

| Kept design after the 20 fs tests | Random | Gain | Preference |
| --- | ---: | ---: | ---: |
| Opening | 59 | 47 | 63 |
| Change the cuts alone | 37 | 23 | 33 |
| Change the register and cuts | 0 | 15 | 0 |
| Change the register while keeping the cuts | 0 | 11 | 0 |
| Distinct builds among 96 installations | 10 | 19 | 10 |

Every retained edit used cuts 000 and 059. Of the 26 changes to the starting register, 21 went back one tooth and five went back two teeth, modulo 16. One machine also moved along the axis by 0.25 Å. None changed the distance between shafts. Random and Preference agreed on 88 of 96 deployments. Gain agreed with Random on 68 and Preference on 62. The register faces a fresh starting tooth error in transfer.

```sh
FILTERED=6af90cde3c2339e7df61324fb63c1c493c13a8b772e63f05af5972e445f1ca99
```

### Did filtering help after remounting?

**No clear improvement.** In the [paired comparison](../reports/repair-credit.json), Gain averaged 0.00942 less than Random on transfer. The 90% interval from resampling whole installations within each opening was [−0.02156, +0.00160]. On the original installation it averaged 0.00346 more [−0.00474, +0.01218]. These intervals describe variation in the 96 installations, conditional on the fitted models.

| How the model was trained | Original score | Passes / 384 | Transfer score | Passes / 384 | All four after transfer / 96 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Random | 0.48434 | 316 | 0.43621 | 292 | 55 |
| Gain | 0.48780 | 319 | 0.42679 | 290 | 52 |
| Preference | 0.47557 | 304 | 0.43308 | 287 | 55 |
| Original supervision | 0.47022 | 304 | 0.42273 | 281 | 54 |
| Original supervision and self-play | 0.49281 | 317 | 0.43893 | 294 | 55 |
| Fixed engineering rule | 0.54552 | 344 | 0.46206 | 308 | 58 |

An installation passing three launches can score much worse than one passing all four. The worst-start term falls to zero. **Gain beat Random on 18 installations and lost on 10**, yet a few large losses outweighed its wins. The other 68 used identical builds. Both passed 283 common launches. The mean delivered fraction on these was 65.83% for Gain and 65.59% for Random. Seven passed only with Gain and nine only with Random.

The three largest losses for Gain all involved a cold start. Sessions use the zero-based indices in the [choice file](../reports/repair-credit-selection.json). In sessions 27 and 79, only the starting register differed between the two policies. Both used 000/059. In session 15, Gain kept driver cut 028 while Random chose the intact driver.

| Session | Failed start with Gain | Gain score | Random score | What failed |
| --- | --- | ---: | ---: | --- |
| 27 | Cold forward | 0.26056 | 0.66511 | Bearing reaction 8.38 vs 7.57 nN at register 15 vs 0 |
| 15 | Cold forward | 0.23275 | 0.58359 | Clearance with driver 028 |
| 79 | Cold reverse | 0.21665 | 0.54801 | Bearing reaction 8.40 vs 7.28 nN at register 14 vs 0 |

These three cases explain the largest losses within this sample. They were inspected after scoring. In all 22 cases where just the register differed, Gain passed 86 of 88 launches versus 83 for Random before remounting. Afterwards those counts were 75 and 78. For instance, in session 27 a one-tooth change moved the reaction above the 8 nN limit.

**Preference training** changed the selected design in 34 of 96 sessions relative to Gain. Its transfer score rose by 0.00629 [−0.01381, +0.02730] despite three fewer successful launches. Relative to the original self-play policy, the estimate was −0.00585 [−0.02820, +0.01793]. The [99 preference pairs](#can-self-play-improve-a-filtered-model) supported a lower training loss. The measured difference in performance after remounting remains uncertain.

Use the [evaluation tables](#replay-the-released-comparisons) to locate the three largest losses without any model weights. The same `id` links each deployment to four trials.

```python
from datasets import load_dataset

def stream(config):
    return load_dataset("nicktitterton/atompile", config, revision="edit-credit",
                        split="test", streaming=True)

scores = {(r["index"], r["policy"]): r["grade"] for r in stream("deployed")
          if r["panel"] == "transfer"}
worst = sorted(range(96), key=lambda i: scores[i, "gain"] - scores[i, "random"])[:3]
assert worst == [27, 15, 79]
ids = {f"transfer.{i:03}.gain" for i in worst}
for trial in stream("trials"):
    if trial["id"] in ids and not trial["admissible"]:
        print(trial["id"], trial["case"], trial["failed"])
```

## Export one adapter per policy

The [exporter](../src/nanollm/workshop/credit_publication.py) keeps three independent sets of factors. Gain is the primary treatment, so it goes in the root. Use the matching policy name to read either subdirectory. The preference adapter already includes its supervised updates.

```sh
python scripts/workshop/export.py build --credit --selection-sha256 "$FILTERED"
python scripts/workshop/export.py audit --credit --model-sha256 "$MODEL"
python scripts/workshop/hf_probe.py --credit --model-sha256 "$MODEL"
```

Use the digest printed by the first command for `MODEL`. The two checks run without loading the base weights. Repeat them with `--verify` to check an existing audit. For an actual request use the [same setup](repair-training.md#export-and-load-the-adapter) and provide a policy explicitly.

```sh
python scripts/workshop/design.py runs/credit-example --policy gain --model-sha256 "$MODEL" --refine
```

For the [Transformers interface](repair-training.md#use-an-existing-transformers-model) supply the complete `repair-credit` directory, its manifest hash and one of `gain`, `random` or `preference`. The [model card](../cards/repair-credit.md) also shows how to replay the recorded actions on a CPU.

To inspect the motion of this example, export the same session on the computer that ran it. Compare the attempted edits as well as the machine the controller kept. Use `--model-sha256` only for live predictions. For a replay from `example.json`, supply the session folder and omit the model hash.

```sh
python scripts/workshop/replay.py runs/credit-example --model-sha256 "$MODEL" \
    --out runs/credit-example.html
```

### Check the three exports

Use the following digest for the [exported model](../reports/repair-credit-export.json). It covers all three policies, 20 files and 175,140,068 bytes. Each adapter has 851,776 trained values. Both hosts recovered the exact trained factors. The largest absolute difference on the [PEFT projection checks](../reports/repair-credit-peft.json) was 5.96 × 10⁻⁸. Both also recovered the same [token sequences](../reports/repair-credit-transformers.json) for the example prompts.

```sh
MODEL=ac2393291987914a39937d16e9c03ebc6c07c2e2ad2d8682ae513b7214607e54
nanollm repair runs/preference-example --example artifacts/experiments/repair-credit/example.json \
    --policy preference --refine
```

On the example, Preference diagnosed a pass instead of a clearance failure. It changed the follower to cut 059 anyway. The second command left that build unchanged. On a CPU, the wheel recovered one of four launches with the fixed commands, earning 0.07723 on the original step and 0.07758 on the finer one. Gain and Random diagnosed clearance correctly and proposed the same mechanical changes. This is the first session of the comparison, so keep it out of any training data.

## Replay the released comparisons

The [Edit Credit dataset](../cards/edit-credit.md) keeps the 2,304 training prompts, exact commands and both labels. It also keeps every group of four replies from 288 live decisions. Leave the last five fields out of the supervised loss on masked rows. For preference learning, filter to `eligible`. Check the [optimizer](../src/nanollm/workshop/preferences.py) before using a generic preference trainer. Its probability calculation masks illegal numbers independently at each position.

The comparison uses the same 96 sessions for five policies. Three policies see the measurements. The two [ablations](repair-training.md#do-the-readings-change-the-repair) use the original GPT-OSS adapters and receive no measurements. The controller can always see the scores. Keep records with the same session index together, including their references in Repairs. These are held-out tests.

The [builder](../scripts/workshop/pack_credit.py) needs the original runs, selection hashes and the two data snapshots. Supply the digest of the [Rivals dataset](rivals.md#read-and-replay-the-release) as `RIVALS` and [Repairs](repair-training.md#replay-the-data-without-a-gpu) as `REPAIRS`. Use the committed blind selection as `BLIND`. Use the printed dataset digest as `CREDIT`.

```sh
python scripts/workshop/pack_credit.py build --rivals-sha256 "$RIVALS" \
    --repairs-sha256 "$REPAIRS" --selection-sha256 "$FILTERED" --blind-sha256 "$BLIND"
python scripts/workshop/pack_credit.py audit --sha256 "$CREDIT"
python scripts/workshop/pack_credit.py audit --sha256 "$CREDIT" --verify
```

For the last two commands use just the three datasets and the matching checkout in a CPU training environment. The [replay](../src/nanollm/workshop/credit_archive.py) checks the two parent manifests, reconstructs the edit masks and preferences, then verifies the prompts, six conditional predictions, selected geometries, repeated measurements and paired analysis from the original receipts. No base weights, training states or new simulator runs are needed. The training tables themselves can be used independently.
