# Training GPT-OSS-120B to repair a failed transmission

A designer should be able to **see a failure, change the machine and try again**. [Earlier adapters](training.md) generally answered each prompt with one move ID. Here GPT-OSS writes [six consecutive tokens](repairs.md#six-numbers-for-a-repair). Together they name the first failed check, both tooth cuts and the three changes to the mounting. After a real turn in the simulator we can return the measurements and request another edit.

After supervision and self-play the model passed [294 of 384 launches](#did-self-play-improve-repairs) under fresh installation errors. A fixed rule passed 308. The [training plan](../configs/repair-training.json) specifies the split, update budget, simulator and primary comparison. The public [v1 adapters](https://huggingface.co/nicktitterton/nanollm) remain a separate release.

## Where the labels come from

The [continuous stress experiment](rivals.md) preserves the parent, the opponent's installation, four launches per machine, four attempted edits and the winner of each round. Turn each such decision into one example. Recreate the Gaussian shifts in the measurement receipts and check the actual installed geometry. Teach the discrete command before its random shift. A winning parent supplies a hold command. Diagnosis uses just the parent, before any repairs.

| Use | Trajectory seeds | Decisions |
| --- | --- | ---: |
| Fit | 121376 and 584492 | 2,304 |
| Select the supervised epoch | 725903 | 1,152 |
| Evaluate new two-step sessions | First 16 full cycles of the [separate repairs plan](../configs/repairs.json) | 96 sessions per model |

Keep all four strategies and all six lineages within each source seed in the same split. Several strategies share stresses and sometimes the same parent. These examples have dependencies, including common initial designs. A trajectory split tests new repairs in the same family. The 95B comparison provides controls only. No model answers from that comparison enter training.

### Can the model reproduce the winning move?

In Rivals the simulator tries each sampled command **plus** a small random displacement in the shaft mounting. The winner also depends on that displacement. The supervised answer contains the six discrete tokens alone. An excellent imitation of those tokens could still produce a different machine.

The [label audit](../configs/rivals-targets.json) tests the commanded build. Return to each measured parent and apply the selected command with no additional displacement. Keep the original installation, including its errors. Reuse the four parent or winner launches when the command produces that exact machine. For any new geometry, run all four starts on the original host. Each check stops there, so its outcome cannot change any later observation.

Measure the change in unshaped score over the parent across all 1,152 validation examples and compare with the measured reward of the original winner under the same unshaped rule. The winner was chosen from five candidates by shaped reward. These paired scores describe the teaching signal. They do not estimate performance on new installations. We planned the check after seeing aggregate promotion and pass counts, before fitting this adapter. The check cannot change the labels, epoch selection or test decisions.

```sh
python scripts/rival/targets.py --seeds 121376 584492 --workers 2
python scripts/rival/targets.py --seeds 725903 --workers 2
python scripts/rival/targets.py --verify
```

Use the first two commands on their respective training hosts. After collecting both `runs/rivals/targets` and `runs/rivals/training` on one computer, verify the combined records with the third command. For each command, the [replay](../src/nanollm/rival/targets.py) checks the diagnosis, parent, installation and signed simulation grades against the training archive.

Once the controls finish, run the [summary](../src/nanollm/rival/label_report.py) on the complete set.

```sh
python scripts/rival/label_report.py
python scripts/rival/label_report.py --verify
```

In the report, `retained_fraction` uses only decisions where the installed winner scored strictly above its parent. It counts how often the command alone also scored above the same parent. `credit_change_on_shared` compares delivery only on starts both the parent and command passed. The training and validation breakdown includes exact prompt, parent and installation overlap. Two simple controls repeat the most common whole reply or the most common token for each field in training. A third assumes all four starts pass and holds the current design. All three predict without seeing the winning target. Imitation accuracy and improved engineering performance answer different questions.

### What survived without the random shift?

Both hosts checked all [3,456 paired labels](../reports/rivals-targets.json). We ran another 8,672 launches for the commands that gave previously unmeasured geometries. The four starts use the original 20 fs step and training conditions.

| Validation action | Score | Better than parent | Worse than parent | Passed starts out of 4,608 |
| --- | ---: | ---: | ---: | ---: |
| Keep the parent | 0.3629 | 0 | 0 | 2,984 |
| Install the winner including its shift | 0.4851 | 757 | 17 | 3,768 |
| Execute only its six-token command | 0.4448 | 549 | 120 | 3,532 |

**Only 537 of the 757 improvements survived.** Another 12 appeared only after removing the shift. The command changed the parent geometry on 710 of 1,152 decisions. For the other 442, the label may still contain useful diagnostic information. Across 2,820 launches where both parent and command passed, mean credited delivery rose by 0.83 percentage points. The training split retained 1,132 of 1,512 improvements. This is a test of the available labels on the original installations.

The validation trajectories shared no exact prompts or installation vectors with training, although six parent builds recur. The supervised checkpoint [matched 230 targets](#what-did-the-supervised-model-learn), more than repeating the most common answer (221) or independently picking the most common value of each field (72). **Predicting pass and holding the parent scored 273.** The trained model diagnosed 686 cases correctly, compared with 511 for that rule. An exact match does not tell us how much energy reaches the load.

A [follow-up comparison](repair-credit.md) asks whether filtering for measured improvement beats keeping the same number of training commands at random. It leaves the original models and evaluation rules unchanged.

## What the model can change

Run the pinned [GPT-OSS-120B checkpoint](https://huggingface.co/openai/gpt-oss-120b/tree/b5c939de8f754692c1647ca79fbf85e8c1e70f8a) with its native MXFP4 experts. Train rank-32 LoRA on the query, key, value and output projections in the final block and rank-64 LoRA on the rows for 000 through 060 in the output matrix. Together this gives **851,776 trainable parameters**. The input embedding and all 36 original layers retain their weights. Every legal number is a single vocabulary token. Each field is conditioned on all previous fields.

[The final block](../src/nanollm/workshop/head.py) computes keys and values for the entire prompt. Only the six answer positions need queries, because later operations in that block apply independently to each token. The first prediction uses the last prompt position. The last uses the fifth answer token. Update attention through the expert calculation, preserving the router and the learned attention sinks.

The [memory-bounded loader](../src/nanollm/workshop/blocks.py) stages the frozen prefix one block at a time, expands 16 of the 128 experts at once and recomputes expert products during backpropagation. The [incremental path](../src/nanollm/workshop/stream.py) stores keys and values before repeating attention heads and inserts the new token at the actual prompt length. A per-process allocator limit applies to Torch. The host also needs memory for CUDA, Python, data and the file cache.

## What would count as progress?

1. Fit by conditional cross entropy, then choose the best of five supervised epochs on the validation seed.
2. Starting with that adapter, give an opposing neural policy 32 fresh installations per machine. It predicts which one will be hard. Run a full output turn from rest and at speed in both directions. Sample four independent six-token repairs given those readings. Test all four on that same installation, update both policies, promote the best of the five machines and repeat. The budget is 24 rounds × 12 lineages × 5 machines × 4 launches, **5,760 launches**. There is no continuous mutation noise in this stage.
3. Fix the last trained adapter. Compare untouched GPT-OSS, imitation and live self-play with two greedy edits each. Commit to one machine after each session. Use the same selection and transfer rules as [the local inference comparison](repairs.md#decisions-made-before-testing). The primary estimate is the paired improvement over imitation under fresh mounting, diameter and starting tooth errors. Check the simple controls even if that difference is positive.

The question concerns one rigid gear pair. A valid six-token reply demonstrates adherence to a grammar. Whether it repairs a machine requires independent motion tests. Better scores could reflect more successful launches even if efficiency on the launches both machines complete is unchanged.

## Prepare and supervise

Use the [GPU environment](training.md#execution), the pinned local checkpoint, the [contact kernels](../AGENTS.md#checks) and the completed [Rivals training records](rivals.md#train-and-replay). The cache reconstructs every sampled move and every promotion before tokenization. Group each whole seed and strategy together. You can cache a finished group while the others are still running.

```sh
export PYTHONPATH="$PWD/src" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 USE_HUB_KERNELS=0 TOKENIZERS_PARALLELISM=false
export PYTORCH_ALLOC_CONF=expandable_segments:True
python scripts/workshop/cache.py --seeds 121376 --arms league
python scripts/workshop/cache.py
python scripts/workshop/cache.py --verify
python scripts/workshop/supervise.py
python scripts/workshop/supervise.py --verify
```

On a shared Spark with vLLM on loopback port 8000 add `--guard-service` to each GPU command. The process checks for other requests every half second during computation and waits while the server is busy. It never configures or stops the service. The Torch allocator cap is 3,840 MiB. The host needs at least 6 GB in reserve in addition to process memory. Use `--reserve-gb` for the disk reserve. The CUDA environment requires the Python header files matching the installed interpreter. Point `CPATH` at them if they are outside the system include directory.

[Each cache file](../src/nanollm/workshop/cache.py) covers up to 144 decisions. Two prompts at a time go to the GPU. Keep the activation buffer in host memory and reuse it at each layer. Write the final buffer, lengths, input IDs and target values as SafeTensors. The verification step checks hashes, regenerated examples and exact token sequences. It does not recompute the frozen states. Treat the cached states as local intermediates. The [supervised optimizer](../src/nanollm/workshop/supervised.py) saves the weights and AdamW buffers every 12 steps as well as at every epoch boundary. Run the command again to resume. The separate verification command checks the chosen epoch and saved factors.

### What did the supervised model learn?

We selected **epoch 5** by the lowest mean loss per token on the validation seed. The [training record](../reports/repair-supervised.json) includes all 360 updates in its epoch totals and a hash for each checkpoint. The frozen prefix processed 2,853,510 input tokens once. The trainable block then saw the same 1,901,815 training tokens in each epoch.

| Epoch | Validation loss in nats | Correct first diagnosis | All six correct |
| --- | ---: | ---: | ---: |
| 0 | 3.8264 | 267 | 0 |
| 1 | 1.3031 | 557 | 229 |
| 2 | 1.2079 | 659 | 229 |
| 3 | 1.1904 | 675 | 222 |
| 4 | 1.1775 | 674 | 226 |
| 5 | 1.1688 | 686 | 230 |

Every count is out of 1,152. The fault uses only the prompt. Each later prediction receives the correct preceding tokens. The final column counts cases where all six top choices matched the target. Exact matches leveled off after one epoch even while probability estimates improved. An unchanged parent can be a correct answer.

### How many exact matches actually change the machine?

After seeing the supervised totals, we added a [diagnostic](../src/nanollm/workshop/imitation.py) for all three checkpoints. It groups the validation targets by the effect of the command alone on the parent's unshaped score. Separate commands that leave the physical build unchanged from edits that change geometry but tie in score. Use the correct prefix to score each token, including the five repair fields given the correct diagnosis. Never execute the list of six conditional guesses after a mistake. Later guesses then use a different history than a live decoder would.

After self-play, run these commands in the original training environment with the supervised cache. The first requires CUDA. The other two replay the checked labels and require the [command trials](#can-the-model-reproduce-the-winning-move). The analysis also checks that all individual field counts, exact match counts and losses agree with the original validation passes for the base and supervised policies.

```sh
python scripts/workshop/imitation.py predict --guard-service
python scripts/workshop/imitation.py measure
python scripts/workshop/imitation.py verify
```

With the public `rivals` and `repair` snapshots, add `--dataset-sha256 "$RIVALS" --model-sha256 "$MODEL"` to the last command to repeat the join and scoring without the training directories. This check uses the saved predictions. Compare the [two-edit sessions](#compare-successive-edits) to judge the model with its own prefixes and its own simulator feedback.

**Almost every exact match left the machine unchanged.** Of 230 supervised matches, 227 reproduced a command that returned the parent geometry. Self-play reproduced fewer of those labels, while matching two more beneficial repairs. [The per-field results](../reports/repair-imitation.json) and [conditional predictions](../reports/repair-imitation.json.gz) are available for all 1,152 decisions.

| Correct prediction | Original | Supervised | After self-play |
| --- | ---: | ---: | ---: |
| Diagnosis on all 1,152 prompts | 267 | 686 | 633 |
| All six, 442 unchanged machines | 0 | 227 | 153 |
| All six, 549 improvements | 0 | 3 | 5 |
| All six, 41 ties after a change | 0 | 0 | 0 |
| All six, 120 score losses | 0 | 0 | 0 |
| Five edits given the correct diagnosis, 549 improvements | 0 | 4 | 6 |

Even given all preceding target tokens, the supervised model reproduced the axial movement on 150 of 549 improvements and the span on 196. It got the follower right on 482. For self-play these counts were 152, 197 and 471. The mounting commands remain difficult. More than one repair could work, so exact agreement with an earlier search is a limited measure of the ability to solve the task.

## Run live self-play

Run from the same checkout as the supervised fit. The league command opens the chosen checkpoint and refuses a short rehearsal. It only generates a new round after replaying any saved rounds. Pass `--rounds 1` to stop after the first update and run without that option to continue.

```sh
python scripts/workshop/play.py --workers 4
python scripts/workshop/play.py --verify
python scripts/workshop/play.py --verify --check-gradients
```

The [generator](../src/nanollm/workshop/generate.py) stores each conditional distribution before the update. Four replies share the same prompt, with independent draws for every field. [Training](../src/nanollm/workshop/onpolicy.py) reuses the prefix and five incremental hidden states exactly as sampled. Each repair receives its own simulator reward minus the mean of the other three. The loss sums the six actions, then averages over 48 replies. It includes KL divergence to the supervised model at the visited prefixes, an entropy bonus and the known first failure label. The tester learns from the negative mean over each group of four replies.

Each [checkpoint](../src/nanollm/workshop/contest.py) commits the parent and child measurements, the draws, both models, the designer optimizer and a hash of the preceding round. The tester optimizer is recovered by replay. The ordinary CPU check verifies the selections, probabilities used for the draws, work and failure grades, promotions, file digests and tester updates. To check the designer gradients as well, use the third command with CUDA on the original platform. It reruns the last layer and compares the updated adapter and AdamW state to the saved tensors. Neither check repeats the first 35 blocks or integrates new trajectories.

### Can the whole model stay on the GPU?

On a free Spark, the [resident loader](../src/nanollm/workshop/resident.py) keeps the native MXFP4 tensors in GPU memory across all 36 layers and six answer positions. A new attention module receives each adapter so an update to one policy cannot change the other policies. Neither path expands the full mixture of experts to 16 bits. Use the [exclusive runner](../scripts/workshop/resident.py) only on an available GPU. It defaults to a 76 GiB allocator cap and checks for 8 GB of host memory in reserve.

After two streaming rounds we repeated the first 48 replies from the same 12 inputs and seed with the complete model resident. **Every sampled field, conditional probability and saved activation agreed exactly.** We resumed from the second round. To reproduce this check, use the first command after at least one streaming round. Omit `--compare-first` to start fresh.

```sh
python scripts/workshop/resident.py play --compare-first --workers 4
python scripts/workshop/resident.py replay
python scripts/workshop/resident.py compare --workers 4
python scripts/workshop/resident.py blind
```

The two last commands perform just the parts that need the language model. Continue with `fit --verify` and `select` below, then the [withheld readings comparison](#do-the-readings-change-the-repair). The checks, archive and deployment protocol are the same for both memory layouts.

### How much did the four replies differ?

[Follow one of the twelve machines](data.md#follow-all-24-rounds-of-self-play) through the proposals, including the rejected commands.

**The model explored fewer alternatives as training progressed.** In the last eight rounds it proposed four distinct builds on none of 96 decisions. It used an intact driver and cut 059 on the follower on 375 of 384 replies. All 12 [final machines](../reports/repair-league.json) had that pair of cuts, at 12 different mountings.

Each row covers 96 parents and 384 replies. Count distinct machines after applying the edit, including clipping and wrapping. Four different diagnoses can still produce just one machine. The score spread compares the four replies, excluding the parent. Improvements compare the machine retained after the round with its parent on that same installation, using scores **without** the utility bonus.

| Rounds | All four built the same machine | All four built different machines | At least two cuts tried | Score spread ≥ 0.01 | Improvements |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1–8 | 23 | 28 | 39 | 61 | 31 |
| 9–16 | 47 | 3 | 14 | 39 | 19 |
| 17–24 | 63 | 0 | 7 | 27 | 10 |
| All | 133 | 31 | 60 | 127 | 60 |

In 133 decisions each reply earned the same shaped reward as the other three. That cancels the simulator term in the designer's policy gradient. The diagnosis, entropy and KL terms still apply. In another nine decisions shaping distinguished proposals that tied on the unshaped score. [Inspect the counts](../reports/repair-contrast.json) or see the [99 within-diagnosis preferences](repair-credit.md#reproduce-preference-training).

The simulator took 187,100,367 integration steps across 5,760 launches. Of 1,152 proposals, 273 changed the geometry. The game retained 64 changes. Sixty raised the unshaped score, three tied and one lost. On average the parent scored 0.40031, a sampled proposal 0.37277 and the retained machine 0.43557. Always taking the best unshaped score from the same five builds would have yielded 0.43560. These gains include selecting on the current installation. The parents and opposing tester both change, so a declining gain during training alone cannot tell us whether the final policy works on new installations.

We reproduced all 24 updates from saved activations on the Spark, including the adapter weights and optimizer buffers, and replayed the decisions on a second CPU architecture. The largest absolute difference between sampling and the update's recomputed probability was 1.20 × 10⁻⁷ or less. The resident training process reported a peak of 64.12 GB in the Torch allocator.

For the [same analysis](../scripts/workshop/contrast.py) on CPU, run either command. The first uses local training records and the second requires only the two training tables from the [Repairs snapshot](#replay-the-data-without-a-gpu) and the checkout. Neither command opens the deployment tables.

```sh
python scripts/workshop/contrast.py --verify
python scripts/workshop/contrast.py --verify --dataset-sha256 "$DATASET"
```

## Compare successive edits

Each of 96 new installations gets four initial launches. Share the readings between all three models. An edit that leaves the geometry unchanged still uses an attempt. After both attempts, keep the highest unshaped score of the three builds and break ties toward the earlier build. Run in fixed groups of eight installations, each containing three policies. Use `--offset` and `--stop` at batch boundaries, counted from zero. The first two commands decode, then replay from saved probabilities on CPU. Adding `--regenerate` to `fit --verify` repeats the actual GPU model calls and checks the distributions.

```sh
python scripts/workshop/compare.py fit --workers 4
python scripts/workshop/compare.py fit --verify
python scripts/workshop/compare.py select
python scripts/workshop/compare.py select --verify
```

Publish the deployment file and set `SEAL` to the printed hash before starting either 5 fs panel. Set `CONTROLS` to the independent selection hash from the [95B and control arms](repairs.md). Each experiment runs the unmodified opening on both panels. The joint analysis expects the two runs to agree exactly wherever they tested an identical build. Run both studies on the same simulator build.

```sh
python scripts/workshop/compare.py test --sha256 "$SEAL" --workers 4
python scripts/workshop/compare.py test --sha256 "$SEAL" --verify
python scripts/workshop/compare.py measure --sha256 "$SEAL" --control-sha256 "$CONTROLS"
python scripts/workshop/compare.py measure --sha256 "$SEAL" --control-sha256 "$CONTROLS" --verify
```

[The analysis](../src/nanollm/workshop/compare.py) draws 8,192 matched bootstrap samples, preserving all six starting designs with 16 installations each. Read `primary` for the transfer score difference and the 5th and 95th percentiles. Look at `shared` for energy transfer on the launches both competitors passed. The sensitivity section reports how often halving twice from 20 to 5 fs changed a verdict, with the chosen installation fixed. The comparison with the 95B run is descriptive. The two language models have different training, prompts, tokenizers and decoding rules.
The [static check on the first three cycles of six openings](static-load.md#can-the-language-models-repair-hold-the-load) takes the saved decisions to an all-atom solver. It checks torque balance at rest on the corresponding fresh installations. These measurements cannot change the deployed choices.

### Which designs were selected?

Both hosts reconstructed the [committed selections](../reports/repair-training-selection.json) from 576 proposed edits at 20 fs. The unmodified model changed six of 96 machines. The supervised model changed 33 and the self-play model changed 37. **Every change kept by either trained policy used the intact driver and cut 059, leaving shaft span, axial setting and tooth register unchanged.**

The two trained policies agreed on 88 of 96 installations. They both kept the opening 57 times and both switched to the same new machine 31 times. In six more cases only self-play switched, and in two only supervision did. Only these eight differences can contribute to the paired transfer score. We repeated the integration at 5 fs for both panels.

```sh
SEAL=8775532cffaf66f5593b60027d751a8a37e8d814ef0715a997eacccf4800f187
CONTROLS=eb9b700832f3136ca84000c5cad213abc3d40fad773fe47ee5f097a68a0bd326
```

### Did self-play improve repairs?

**The trained model recovered more launches than the original GPT-OSS. The extra benefit of self-play over supervised training is uncertain.** On fresh installations the score rose by 0.1045 after supervision and by a further 0.0162 after self-play. The 90% paired intervals were [0.0724, 0.1383] and [−0.0039, 0.0377]. The second difference is the [primary comparison](../configs/repair-training.json). Both computers reproduced the [analysis](../reports/repair-training.json) from the saved trials.

Each row covers the same 96 requests. The two panels use 5 fs steps. For transfer we changed the starting tooth, the two mounting errors and the diameter perturbation. The speed and load stayed the same. Each score averages the mean and the worst credited work fraction over four launches, then averages across requests. A failure earns zero.

| Designer | Original installation score | Transfer score | Transfer passes out of 384 | Passed all four out of 96 |
| --- | ---: | ---: | ---: | ---: |
| Keep the starting machine | 0.3460 | 0.3389 | 225 | 41 |
| GPT-OSS-120B | 0.3521 | 0.3182 | 215 | 38 |
| Supervised GPT-OSS | 0.4702 | 0.4227 | 281 | 54 |
| GPT-OSS after live self-play | 0.4928 | 0.4389 | 294 | 55 |
| 95B with readings | 0.3606 | 0.3458 | 228 | 42 |
| 95B without readings | 0.3534 | 0.3524 | 235 | 42 |
| Supervised geometry policy | 0.5133 | 0.4428 | 303 | 55 |
| Local mutation | 0.3881 | 0.3433 | 224 | 42 |
| Move toward mounting 5 with follower 059 | 0.5455 | 0.4621 | 308 | 58 |

Of the eight deployments where the trained policies differed, self-play earned a higher score six times and a lower score twice. **The difference came from launch reliability.** Another 18 launches passed only after self-play, while five passed only after supervision. On the 276 launches both passed, both delivered exactly the same average fraction of energy, 65.50%. For comparison, the gap in score on the original installations was +0.0226 [0.0034, 0.0443].

The [engineering rule](repairs.md#what-was-selected) had the highest transfer score. Self-play minus this rule was −0.0231 [−0.0576, 0.0115]. That rule also moves the shafts. The [one-cut test](#could-a-single-cut-replace-both-edits) asks how far the tooth edit alone goes. The 95B figures here use only the first half of the earlier comparison. Model size, supervision, prompting and sampling all differ.

| GPT-OSS checkpoint | Correct first diagnosis | Kept the opening | Kept first edit | Kept second edit |
| --- | ---: | ---: | ---: | ---: |
| Original | 28 | 90 | 3 | 3 |
| Supervised | 60 | 63 | 28 | 5 |
| Self-play | 50 | 59 | 33 | 4 |

Each diagnosis concerns the same parent across the three models. Self-play correctly diagnosed fewer openings than supervision. It proposed cuts 000 and 059 in 177 of 192 replies, including holds. The controller chose its second proposal just four times. Retesting at 5 fs instead of 20 fs changed seven launch verdicts for each checkpoint on the original installation.

These intervals resample complete requests with equal representation of the starting machines. They do not capture variation across training seeds or new rotor families. The [separate test of fixed builds](permanent.md) asks what a builder can get from the league without any installation-specific proposals.

## Export and load the adapter

To use the [released adapter](https://huggingface.co/nicktitterton/nanollm/tree/repair) from a checkout with the Hub extra, run the download below. Skip the build. Set `MODEL` to the manifest digest listed under [the CPU check](#check-the-peft-layout-on-cpu).

```sh
python scripts/download_experiments.py repair
```

The [export command](../scripts/workshop/export.py) requires the completed fit, league, comparison and published selection hash. It rejects practice runs. It checks every supervised checkpoint hash, replays promotions and compares the model digests to the frozen decision file. The CPU loader needs the GPT-OSS tokenizer during export. Keep the training run and both sets of measurements until these checks are complete.

```sh
python scripts/workshop/export.py build --selection-sha256 "$SEAL"
python scripts/workshop/export.py audit --model-sha256 "$MODEL"
python scripts/workshop/export.py audit --model-sha256 "$MODEL" --verify
```

Set `MODEL` to the manifest SHA-256 printed by the first command. The [checker](../src/nanollm/workshop/adapter.py) compares the compact and standard PEFT factors element by element. Every row outside the 61 number tokens must remain zero in the output update. The compact `lm_head.A` already contains the training scale. The [operator test](../src/nanollm/workshop/peft_check.py) loads both directories with PEFT at the original matrix dimensions, using zero base projections to isolate the residual. It exercises six input vectors per projection. End-to-end generation also depends on BF16 rounding and expert routing.

The top level contains the final league model. Its `imitation` subfolder holds the supervised model selected on validation. Both use the original GPT-OSS base model separately. The [model card template](../cards/repair.md) gives the decoding rules. Use the compact weights in the [streaming design command](../scripts/workshop/design.py), which requires the training environment, contact kernels and original checkpoint.

```sh
python scripts/workshop/design.py runs/new-design --model-sha256 "$MODEL" \
    --request examples/briefs/repair.json --policy league --refine
```

Add `--guard-service` if sharing the machine with the local vLLM service. An independent user can also replay the *actions* of the first evaluation session or supply new commands [on a CPU](repairs.md#make-two-edits-on-a-cpu). Replaying actions runs the simulator again and holds the edit sequence fixed even if the new measurements differ.

```sh
nanollm repair runs/example --example artifacts/experiments/repair/example.json --policy league --refine
```

**What to expect from this example.** On the Mac, the packaged simulator reproduced the first session's choice and all twelve coarse verdicts. Its grades agreed with the original within 8 × 10⁻¹¹. The opening failed every launch. The model correctly called a clearance failure and switched H16 to 059. One of four starts now passed. The second answer incorrectly called a pass and made no change. The finer check also passed one start, with score 0.07758. The [manual example](repairs.md#make-two-edits-on-a-cpu) uses a different installation.

### What did the released adapter do on a fresh request?

[Watch the live repair and the fixed cut](../examples/assembly/live-gear.html). We ran the command above on the Spark with the published league adapter and the [example request](../examples/briefs/repair.json). It starts with intact teeth, 82.35 Å spacing before installation error, zero axial shift and register zero. The load is 925 pN nm at 42 ps per tooth.

The model called the clearance failure correctly. It then returned **005 000 000 000 000 000** twice. The final five numbers kept the original teeth and mounting. The [recorded prompts and conditional probabilities](../reports/live-gear/result.json) are identical between attempts. A hold produces the same input to the next greedy decision.

After choosing the intact driver, the model gave the intact follower 34.72% probability. The next two follower choices were 027 at 17.01% and 059 at 15.02%. These are probabilities of actions given the preceding choices. They are not estimates of the chance of mechanical success.

| Same installation | Passes at 20 fs | Passes at 5 fs | Fine score |
| --- | ---: | ---: | ---: |
| Opening and both model proposals | 0/4 each | 0/4 on the retained opening | 0 |
| Fixed cuts 000/059 at original mounting | 4/4 | 4/4 | 0.59048 |

At 5 fs all four launches of the opening exceeded the 8 nN support limit. The fixed cut was an independent control outside selection. The [history](../reports/live-gear/session.json) records the three coarse candidates. This demonstration uses one request outside the paired study.

To run both **recorded actions** and the [separate fixed control](repairs.md#make-two-edits-on-a-cpu) on a CPU, use two fresh output paths. The Mac wheel reproduced all 12 failed coarse starts and all four failed fine starts for the model's choices.

```sh
nanollm repair runs/holds --request examples/briefs/repair.json \
    --edits 005000000000000000 005000000000000000 --refine
nanollm repair runs/cut59 --request examples/briefs/repair.json \
    --edits 005000059000000000 --refine
```

### Does a repeated prompt always get the same answer?

No. On **91 of the 288** policy and session pairs, the first answer kept the opening. Those prompts repeated exactly. In the [saved batches](../reports/repairs-repeated.json), 19 second answers differed, 13 built a different machine and 8 changed the deployment. All eight changed the follower choice. These came from six sessions, since both policies changed on 84 and 90.

| Policy | Identical prompts | Different codes on those prompts | Different selected machines | Second proposal repeated either earlier build, all sessions |
| --- | ---: | ---: | ---: | ---: |
| Base | 2 | 2 | 0 | 0/96 |
| Supervised | 47 | 7 | 4 | 88/96 |
| Self-play | 42 | 10 | 4 | 91/96 |

For the first 35 layers, [the generator](../src/nanollm/workshop/generate.py) pads each group of 24 inputs to one width and runs them in pairs. Among the 46 repeats with both the same width and the same neighboring prompt, the largest absolute probability change for any legal action was 0.00000579 or less. No decision changed. When only the neighbor changed, 11 of 24 codes differed. When only the padded width changed, 6 of 18 differed. When both changed, 2 of 3 differed. We compare probabilities only through the first different token. Later choices condition on different prefixes.

These are associations within the original batches. Other prompts and the numerical work performed in the final layer can also change. Identical greedy answers in the single-request demonstration and exact replays of a saved batch are compatible with different outputs when regrouping examples.

We tested a simple deployment rule after seeing the repeated hold. Reuse the first answer exactly if the second prompt repeats. It must leave the machine unchanged again. In that case read the already measured 5 fs results for the opening. Keep every other recorded choice, including the first answer even when its batch also contained one of the affected requests. This calculation does not predict the output of another GPU or a fresh batch.

| After remounting | Recorded passes | With reuse | Recorded score | Score with reuse |
| --- | ---: | ---: | ---: | ---: |
| Base | 215 | 215 | 0.31823 | 0.31823 |
| Supervised | 281 | 267 | 0.42273 | 0.40232 |
| Self-play | 294 | 281 | 0.43893 | 0.42084 |

The paired difference between self-play and supervised moved from +0.01620 [−0.00389, +0.03770] to +0.01852 [−0.00132, +0.03976]. There are 384 launches per row and the intervals resample the 96 sessions by opening. This sensitivity check leaves the primary result unchanged.

To reproduce [the audit](../scripts/workshop/repeats.py) with the training extra, download the `sessions`, `edits` and `deployed` tables from the test split. No base weights are needed. For the second group, change the branch to `repair-episodes` on the first line and add `--reset` on the second.

```sh
python scripts/download_tables.py repairs --table sessions test --table edits test --table deployed test
python scripts/workshop/repeats.py --root artifacts/tables --verify
```

### Use an existing Transformers model

If GPT-OSS-120B already fits on your inference machine, [RepairPolicy](../src/nanollm/workshop/transformers_policy.py) can attach the PEFT weights to a loaded causal language model. Start in the project checkout with the `train` extra. Provide a fresh GPT-OSS-120B `base` and its matching Transformers `tokenizer` from [the pinned revision](https://huggingface.co/openai/gpt-oss-120b/tree/b5c939de8f754692c1647ca79fbf85e8c1e70f8a). Load the exact local package with `python scripts/download_experiments.py repair`. Set `MODEL` to its manifest digest.

```python
from nanollm.workshop.transformers_policy import RepairPolicy

policy = RepairPolicy(base, tokenizer, "artifacts/experiments/repair",
                      sha256=MODEL, policy="league")
result = policy.design("examples/briefs/repair.json", "runs/peft-repair", workers=2)
print(result["machine"], result["summary"], result["refinement"]["summary"])
```

This call changes the supplied base in memory. Use a fresh instance with `policy="sft"` to run the imitation checkpoint. The function runs two edits, tests the retained build at 5 fs by default and writes the same files as [manual play](repairs.md#make-two-edits-on-a-cpu). You can also call `policy.reply(prompt)` on the text of an unfinished simulation's `prompt.txt`. Each reply starts with a fresh cache and masks each next number separately. `codes[0]` contains the whole edit. The six rows of `probabilities[0]` are conditional on the preceding choices.

### Check the PEFT layout on CPU

From the checkout, get only the reference configuration and tokenizer, then [check the module layout](../scripts/workshop/hf_probe.py) and the six example prompts. The checker builds the 36-layer GPT-OSS module tree on the PyTorch meta device with scalar storage for the five base projections. It loads the actual adapters into that tree and matches the recovered tensors to the stored factors element by element. It does no language-model inference.

```sh
python scripts/models.py gpt-oss
python scripts/workshop/hf_probe.py --model-sha256 "$MODEL"
python scripts/workshop/hf_probe.py --model-sha256 "$MODEL" --verify
```

The [decoder tests](../tests/test_transformers_repair.py) separately compare six incremental calls to a fresh full-context forward pass on a small untrained GPT-OSS fixture. The 120B study uses the memory-bounded decoder. Backend, quantization and rounding differences can change the chosen edit even with the same adapter.

The Mac and Spark reproduced the [operator checks](../reports/repair-peft.json) and [Transformers layout and tokenizer checks](../reports/repair-transformers.json) on the exported package. The largest absolute error in the isolated projection updates was 1.20 × 10⁻⁷ or less. The following digest identifies the model manifest used for those tests.

```sh
MODEL=5a0ca54979d49e69ba11b1057ddce2801294c81d260f10f70d6419c17a6dc5f0
```

## Replay the data without a GPU

The [dataset exporter](../scripts/workshop/pack.py) keeps the four replies to each parent together. It also includes the two-step inference sessions from both experiments, including the manual and geometric controls. Keep those sessions for evaluation. Use [Rivals](rivals.md#read-and-replay-the-release) to recover the earlier supervised decisions.

| Table | Split | Rows | Meaning |
| --- | --- | ---: | --- |
| `decisions` | train | 288 | Parent, prompt, installation, diagnosis and winning build |
| `offers` | train | 9,216 | Installation options and tester probabilities |
| `replies` | train | 1,152 | Sampled six-token actions, conditional probabilities, rewards and advantages |
| `launches` | train | 5,760 | Direct measurements for the parent and four proposals |
| `sessions` and `edits` | test | 1,248 and 2,496 | 96 installations × 3 GPT-OSS checkpoints and 192 × 5 other policies |
| `attempts` | test | 14,976 | Four starts for each opening and each of its two next proposals |
| `deployed` and `trials` | test | 2,880 and 11,520 | Two 5 fs panels with an opening control for every installation |

These are table sizes for a complete build. The test rows include repeated references to shared measurements, including holds. Count simulations from the run reports. Keep entire installations together when estimating uncertainty. The [card](../cards/repairs.md) explains how to join the tables and reconstruct poses from the shared atom and bond tables.

Use the selection digests and paths above. Set `DATASET` to the printed manifest hash before auditing. To audit on another host bring the checked dataset, a matching source checkout and its contact libraries. No base weights, hidden states, GPU, credentials or inference service are needed.

```sh
python scripts/workshop/pack.py build --selection-sha256 "$SEAL" --control-sha256 "$CONTROLS"
python scripts/workshop/pack.py audit --sha256 "$DATASET"
python scripts/workshop/pack.py audit --sha256 "$DATASET" --verify
python scripts/workshop/pack.py recover --sha256 "$DATASET" --out runs/repair-replay
```

The [receipt reader](../src/nanollm/workshop/evidence.py) permits only a fixed list of JSON and compressed JSON files and bounds the decompressed sizes. The [league audit](../src/nanollm/workshop/experience.py) replays the tester updates, sampled token choices, all rewards and promotions. The [evaluation audit](../src/nanollm/workshop/dataset.py) reproduces the paired estimates from the two sets of saved trials and checks the derived tables. This procedure does not recompute GPT-OSS probabilities, its gradients or any atomic integration.

### Download the measured game

The [Repairs dataset](https://huggingface.co/datasets/nicktitterton/atompile/tree/repairs) contains 88 rotor drawings, 288 training decisions, 1,152 replies and 5,760 training launches. Across all policy comparisons, 1,248 two-edit sessions refer to 192 original installations. The 11,520 fine trial rows count assignments to policies. Several policies use exactly the same measurement. Group by the original session index before comparing strategies.

```sh
python scripts/download_experiments.py repairs
DATASET=355ea569e1a5dd57588cbfc83d4f6266c315604a4ccf82c8f562d76e8b02771f
python scripts/workshop/pack.py audit --sha256 "$DATASET" --verify
python scripts/workshop/contrast.py --dataset-sha256 "$DATASET" --verify
python scripts/workshop/preferences.py pairs --dataset-sha256 "$DATASET" --verify
```

The [archive replay](../reports/repairs-audit.json) reconstructed 3,598 training and test receipts on each computer. The last two commands use just the training tables to reproduce the diversity counts and preference pairing.

## Do the readings change the repair?

A common pair of cuts, 000 on S8 and 059 on H16, won 467 of 576 decisions in the first two training leagues. A model could learn to repeat that choice and ignore much of the simulator response. We added a [paired test of feedback](../configs/repair-readings.json) after seeing this concentration and before fitting the full 120B repair adapters.

Use both trained policies twice on the 96 openings from the 120B comparison. The ordinary run includes all four launch results and the nearest cold-start contact. In a [separate run](../src/nanollm/workshop/withhold.py) replace those lines with the same short request to predict the fault used for the [95B blind condition](repairs.md). Preserve the parent machine, the assigned installation errors, load, speed, thresholds and action definitions.

Generate **both blind proposals before simulation**. Each second attempt sees the geometry created by its first attempt. Its prompt includes no measured performance. Afterward the same external selector measures each unique build and deploys the best of the starting build and two attempts. Resolve ties in favor of the earliest. Lock these choices before any 5 fs test of the blind proposals.

The primary comparison is the league's transfer score with readings minus the score of the same policy without them. Pair each session and use the existing stratified bootstrap. Repeat for the supervised checkpoint. Compare their differences, diagnoses and whether the two first actions actually yield different structures. Changing the diagnosis token can leave the geometry identical. Even changing a command can give the same mounting at a design limit.

The treatment changes prompt length and removes a familiar observation format. It also changes the mix of prompts in each inference batch. The selector can use the physical outcomes in both conditions. Any measured benefit applies specifically to showing the simulator readings **while proposing edits**.

### Run the paired comparison

Run these commands after both adapters have been fitted. Use `--guard-service` during generation if sharing the Spark with the model server. The remaining steps use CPU workers. Replace `BLIND` with the digest from the second command after publishing that selection. The original 120B deployment digest is `SEAL`. The final step needs both completed test panels and checks that the host and common measurements agree.

```sh
python scripts/workshop/without_readings.py generate --guard-service --reserve-gb 750
python scripts/workshop/without_readings.py select --workers 4 --reserve-gb 750
python scripts/workshop/without_readings.py test --workers 4 --reserve-gb 750 --sha256 "$BLIND"
python scripts/workshop/without_readings.py measure --sha256 "$BLIND" --reference-sha256 "$SEAL"
```

Use `--verify` with each command to check the saved tables and decisions. Generation verification checks the exact prompt hashes, legal conditional probabilities and greedy decisions. It does not perform another GPU inference.

### Which deployments changed with feedback?

Before testing these choices at 5 fs, compare the [blind deployments](../reports/repair-blind-selection.json) with the [original decisions](../reports/repair-training-selection.json). Each row accounts for the same 96 installations. In all four conditions the only retained edit was to use cuts 000 and 059 at the original mounting.

| Trained policy | Both kept the opening | Both changed it | Changed only with readings | Changed only without readings |
| --- | ---: | ---: | ---: | ---: |
| Supervised | 59 | 18 | 15 | 4 |
| Self-play | 58 | 25 | 12 | 1 |

For self-play the readings changed the deployment on 13 requests. The selector had access to four real simulation outcomes per candidate in both conditions. The extra changes show that the feedback influenced which repairs reached deployment. Their merit on new installations is a separate measurement.

```sh
BLIND=a856a5c712e934e329ee06fd0667f8e049e540a9549a27833d4c5e5c2ab051b2
```

### Did seeing the readings help on transfer?

**The self-play policy passed 36 more launches when it saw the readings.** Hiding the measured contact and launch rows still leaves the geometry, load, speed and installation errors in each prompt. The selector still physically evaluates each candidate. Both conditions deploy just one machine per request.

| Policy | Readings in prompt | Score before remounting | Score after remounting | Passes after remounting / 384 | All four pass / 96 |
| --- | --- | ---: | ---: | ---: | ---: |
| Supervised | No | 0.41393 | 0.38899 | 260 | 49 |
| Supervised | Yes | 0.47022 | 0.42273 | 281 | 54 |
| Self-play | No | 0.43912 | 0.38945 | 258 | 50 |
| Self-play | Yes | 0.49281 | 0.43893 | 294 | 55 |

The [paired transfer estimate](../reports/repair-readings.json) for self-play was **+0.04948** with a 90% interval of [0.02776, 0.07381]. The score rose on 12 requests, fell on one and tied on 83. All the gain came from two openings, the intact pair and the one with follower 060. The policies passed 257 launches in common and both averaged 65.52% delivery on those passes. Another 37 succeeded only with readings, one only without them. Seeing the measurements helped choose when to switch cuts. We found no extra delivery on shared successes.

Supervision alone also benefited, by +0.03374 [0.00516, 0.06359]. The difference between those two effects was +0.01574 [−0.00579, 0.03861]. These observations leave open how much self-play itself taught the designer to use feedback. Both policies trained with the readings present. Removing them also shortened the prompts and changed the batching.

In both blind runs the first diagnosis was right 43 times. With readings that rose to 60 for supervision and 50 after self-play. Showing the measurements changed the first proposed machine on 30 and 14 requests respectively. Diagnosis, proposal and selection are different steps. The [Edit Credit archive](repair-credit.md#replay-the-released-comparisons) pairs the two blind conditions with the original [Repairs](#download-the-measured-game) sessions.

### Does the closest pair of atoms help diagnose a fault?

The first prompt on each of the 96 installations is common to all three policies. A small [interpreter](../src/nanollm/workshop/sensors.py) using just the printed status, work check, clearance, support, speed ratio and phase recovers the first diagnosis **96 times**. It needs the ordering of the checks and the tie rule. In the [released first replies](#download-the-measured-game), GPT-OSS got 28 right before fitting, 60 after supervision and 50 after self-play. The classes include 42 passes, 38 clearance failures, nine support failures, five phase errors and two collisions.

To separate the information in the motion table from the closest atom pair, [show the same first prompt four ways](../configs/repair-sensors.json). Keep both, remove the contact line alone, remove just the table, or replace both with the original blind request. No label or previous answer enters the model. Run the frozen prefix once per question and share its result across the three policies.

Compare log probabilities of the correct fault among nine legal tokens. Positive differences mean that the first condition assigned more probability to the answer on a geometric mean basis. The primary comparison is **full minus table alone after self-play**. Use the same 8,192 paired, stratified bootstrap samples as the original study. Removing words changes sequence length, token positions and familiarity as well as information content. This is an exploratory diagnostic on known openings. It does not estimate repair quality on new machines.

The [script](../scripts/workshop/sensors.py) uses the published Repairs `edits` test split. The fast first command checks the printed rows. The second needs the [GPU environment](#prepare-and-supervise), the complete `repair` adapter and the original model. It scores the first answer position only. The final two commands summarize and verify the saved probabilities on a CPU.

```sh
python scripts/workshop/sensors.py inputs
python scripts/workshop/sensors.py predict --guard-service
python scripts/workshop/sensors.py measure
python scripts/workshop/sensors.py verify
```

The [published model and data digests](../configs/repair-sensors.json) are fixed in this comparison. Use `--dataset artifacts/tables/repairs` to point at a copy with just the relevant table, downloaded with `python scripts/download_tables.py repairs --table edits test`.

**The closest pair changed decisions, with no clear gain in the probability of the correct diagnosis after self-play.** The [primary estimate](../reports/repair-sensors.json) was −0.00272 nats [−0.04239, 0.03706]. Adding that contact line made 10 first choices correct and two incorrect, compared with the table alone. It raised the probability of the true answer on 42 installations and lowered it on 54. A top choice can change when two probabilities are close.

| Policy | Both readings correct / 96 | Motion alone | Contact alone | Neither | Change in log probability from adding contact to motion, 90% interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 26 | 23 | 33 | 20 | −0.37580 [−0.49788, −0.25129] |
| Supervised | 60 | 52 | 46 | 44 | +0.04474 [0.00559, 0.08409] |
| Self-play | 49 | 41 | 44 | 42 | −0.00272 [−0.04239, 0.03706] |

With both readings the self-play policy called 83 cases clearance and 13 pass. It recognized 37 of 38 clearance faults and just 12 of 42 good installations. **It missed every support, phase and collision fault.** Supervision caught 25 passes and 35 clearance faults, also missing all 16 others. A user who needs a fault label can apply the [parser](../src/nanollm/workshop/sensors.py) to the motion rows directly. Choose an edit separately and check it in simulation.

The [saved probabilities](../reports/repair-sensors.json.gz) use a batch of 96 prompts per condition with a shared prefix computation across policies. Compared with the original smaller mixed batches, the complete prompts reproduced 83, 92 and 87 first decisions respectively. The largest absolute difference in a legal token probability was 0.243. Retain the [original diagnosis counts](#did-seeing-the-readings-help-on-transfer) for the deployed policies. All contrasts here use the same new batching scheme. See also the [repeat check](#does-a-repeated-prompt-always-get-the-same-answer).

## Does returning to the starting machines help?

In the last eight rounds of [live training](#how-much-did-the-four-replies-differ), 63 of 96 groups of four replies all built the same machine. A lineage can reach a good design early and then give the model little reason to change it. In the repair task the model has just two tries and must often help an unmodified machine.

The [reset experiment](../configs/repair-reset.json) changes only how the training environment hands a machine to the next round. Keep the first two rounds of the original run. Continue the same gradient updates and tester, with the same sequence of offers and random draws. Every two rounds, put the original six machines back in both sets of lanes. Use the last checkpoint in both cases.

| Training condition | Rounds 1–2 | Round 3 | Round 4 | Later rounds |
| --- | --- | --- | --- | --- |
| Uninterrupted league | Shared | Retained designs from round 2 | Retained designs from round 3 | Keep advancing |
| Reset | Shared | Original designs | Retained designs from round 3 | Repeat this two-round pattern |

Both policies get 5,760 training launches. Sharing the first 480 leaves **5,280 new launches**. Training still gives the tester a fresh installation each round. In deployment the two attempts face the same installation. The second attempt starts from the first proposal even if that proposal failed.

Compare the supervised adapter, uninterrupted league and reset policy on the **other 96 requests**, numbered 96 through 191. The [control experiment](repairs.md#did-the-readings-help-on-a-new-installation) already reported aggregate results including these requests. No GPT-OSS comparison had used them when we wrote the plan. The primary result is the paired difference in transfer score between the reset and uninterrupted leagues. Reuse the [two-step protocol](#compare-successive-edits), reference machines, resampling scheme and checks of common measurements. The first comparison on requests 0 through 95 stays fixed.

### How did the resets change training?

**The model kept trying different machines much later in training.** In the last eight rounds, all four replies produced the same build on 28 of 96 decisions, down from 63 in uninterrupted training. A difference large enough to change the unshaped score by at least 0.01 appeared in 60 groups, up from 27. The two runs started from the same first two rounds.

| Training | Four replies, one build | Four different builds | Multiple cuts | Spread ≥ 0.01 | Promoted | Improved |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Reset, rounds 1–8 | 9 | 40 | 55 | 78 | 56 | 52 |
| Reset, rounds 9–16 | 9 | 30 | 46 | 74 | 54 | 50 |
| Reset, rounds 17–24 | 28 | 13 | 35 | 60 | 47 | 45 |
| Reset, all 288 decisions | 46 | 83 | 136 | 212 | 157 | 147 |
| Uninterrupted, all 288 | 133 | 31 | 60 | 127 | 64 | 60 |

The [reset training record](../reports/repair-reset-league.json) has 1,152 proposals. Of these, 662 changed the parent machine. The group rewards differed on [242 of 288 decisions](../reports/repair-reset-contrast.json), up from [155](../reports/repair-contrast.json). The other groups give no simulator advantage to any proposal. Nine retained edits tied their parent on the unshaped score and one reduced it. Eleven of twelve final machines had cuts 000/059 and one had 008/059.

Most of the retained changes came on the first move of an episode. Of 144 first moves, 101 led to promotions. On those rounds the average parent scored 0.244 and the retained build 0.463. On the second move the respective averages were 0.379 and 0.477, with 56 promotions. **Do not subtract the second round's opening from the first round's result to measure learning.** The opponent chooses another installation between those observations. Restoring weak starting designs also creates more opportunities to gain. Only the [deployment test](#test-the-other-96-installations) compares the policies on identical requests.

The reset run covered 186,328,862 integration steps, including 170,144,543 new steps. The 22 new rounds took about 154 minutes on the shared Spark. We streamed the frozen layers while the inference service stayed available. The training process reported 2.94 GB of peak Torch allocation. Recomputing all 24 designer updates from the recorded states recovered the adapter and optimizer tensors. The largest difference in a legal token probability between sampling and the gradient calculation was 1.20 × 10⁻⁷ or less. A second computer replayed the trajectories, tester updates and proposal comparisons.

### Fork the original checkpoint

Use the same training checkout with the supervised and uninterrupted runs in place. The [runner](../scripts/workshop/episodes.py) copies the first two training rounds into `runs/repair-reset/league`. It verifies each copy against the [committed checksums](../reports/repair-league.json). At the first reset the previous checksum and the new study identity together become the start of the new chain. No optimizer file is shared for writing. The [training code](../src/nanollm/workshop/episodes.py) calls the original optimizer and simulator.

```sh
python scripts/workshop/episodes.py prepare
python scripts/workshop/episodes.py verify --rounds 2
python scripts/workshop/episodes.py train --guard-service
python scripts/workshop/episodes.py verify
python scripts/workshop/episodes.py gradients --guard-service
```

For a free GPU omit `--guard-service` and optionally add `--resident`. Only `train` and `gradients` use the GPU. The last command recomputes the designer updates from saved states for all 24 rounds, including the shared prefix. A partial fit can resume with the same training command.

### Test the other 96 installations

The [comparison](../src/nanollm/workshop/reset_test.py) keeps supervised and uninterrupted training in their usual batch positions. The first position now goes to the reset policy. The report names all three arms explicitly. The command uses original session numbers throughout, so the first deployment is session 96. Run on the same host as the controls. The first command is the only one that uses the GPU.

```sh
python scripts/workshop/reset.py fit --guard-service --workers 4
python scripts/workshop/reset.py fit --verify
python scripts/workshop/reset.py select
python scripts/workshop/reset.py select --verify
```

Publish the selection before any finer evaluation. Use its printed hash as `RESET` and the earlier [95B deployment digest](repairs.md#what-was-selected) as `CONTROLS`.

```sh
python scripts/workshop/reset.py test --sha256 "$RESET" --workers 4
python scripts/workshop/reset.py test --sha256 "$RESET" --verify
python scripts/workshop/reset.py measure --sha256 "$RESET" --control-sha256 "$CONTROLS"
python scripts/workshop/reset.py measure --sha256 "$RESET" --control-sha256 "$CONTROLS" --verify
```

### What did the three policies select on requests 96 through 191?

[The selection](../reports/repair-reset-selection.json) commits the following choices after the 20 fs trials. Its SHA-256 is `0f532ce5d16bc85ce9312d4b3da58244c76e4461fceac43c8102f38f4f204f84`. The evaluation uses two 5 fs panels, one on the original installations and one after the installation changes.

| Source | Different from the opening, of 96 | Distinct machines | Intact S8 with cut 059 on H16 |
| --- | ---: | ---: | ---: |
| Opening | 0 | 6 | 32 |
| Supervised | 26 | 10 | 58 |
| Uninterrupted | 28 | 10 | 60 |
| Reset | 40 | 9 | 72 |

The reset and uninterrupted models selected identical machines on 84 requests. In all 12 remaining cases, the uninterrupted policy kept the opening and the reset policy chose 059 on the follower. Eleven were intact pairs and one had cut 060 on the follower. The supervised and reset choices coincided on 82 requests. **None of the selected machines changed shaft spacing, axial offset or tooth register.** Although resets produced a wider variety of proposals in training, only these twelve decisions can affect the primary paired result.

### Did short episodes improve repairs on a changed installation?

**Yes, in this group.** The [paired test](../reports/repair-reset.json) gave a score gain of **0.05174** over uninterrupted self-play, with a 90% interval of **[0.03072, 0.07442]**. All 12 changes improved the score, and the other 84 installations tied. Seven more installations passed all four starts. The two policies used exactly the same amount of input and load work on all 249 starts they both passed. The reset policy succeeded on 37 more starts.

| Policy | Original score | Original passes / 384 | Transfer score | Transfer passes / 384 | All four on transfer / 96 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Keep the opening | 0.32064 | 223 | 0.28660 | 204 | 33 |
| GPT-OSS after supervision | 0.40164 | 272 | 0.35331 | 246 | 44 |
| Uninterrupted self-play | 0.41269 | 278 | 0.35911 | 249 | 45 |
| **Two-round episodes** | **0.45376** | **310** | **0.41085** | **286** | **52** |
| Earlier rule with a mounting change | 0.51761 | 338 | 0.40365 | 292 | 46 |

**What changed?** The reset model offered 000/059 in every session where those cuts were absent. The 40 selected changes were all first attempts. Its second answer never won selection. The [one-cut control](#did-the-reset-policy-reproduce-a-single-cut-rule) explains all 96 deployments. A policy that always installs 000/059 in place did even better on transfer. The earlier rule in the table also changes the mounting.

The two panels used 1,088 integrations with 144,960,241 steps, counting identical machines just once per request and panel within the new study. At the original installation, switching from the 20 fs selection test to 5 fs changed 19 of 384 verdicts for the reset policy and 18 each for the other two models. Both computers reproduced the comparisons from the saved runs. The intervals measure variation across installations of these six openings. They do not account for variability across independently trained models.

### Did the second call matter after resets?

[All 96 second calls](../reports/repair-episodes-repeated.json) from the reset policy reproduced either the opening or its first proposal. On 32 sessions, even the prompts were identical. In those 32 pairs the probabilities sometimes changed but the greedy codes never did. Reusing the first answer on an identical prompt left every reset deployment unchanged.

For the supervised policy, the same [reuse check](#does-a-repeated-prompt-always-get-the-same-answer) reduced transfer passes from 246 to 237. For the uninterrupted policy it reduced them from 249 to 245. With reuse, the paired reset advantage over uninterrupted self-play was +0.05851 [0.03690, 0.08165]. All figures here use the recorded first calls. A new batch can also change the first answer.

### Use the model trained with resets

The [published reset package](https://huggingface.co/nicktitterton/nanollm/tree/repair-reset) stores only the reset adapter, along with its training report, selection and one session. It requires no other adapter for inference. For the CPU replay use the recorded actions from the first session in this comparison, indexed 96. Use the same [live decoder](#export-and-load-the-adapter) or [Transformers interface](#use-an-existing-transformers-model) with `policy="reset"`.

To produce this package from the finished experiment, use the selection digest `RESET` above and the new model digest `MODEL` printed by the build. Repeat both checks with `--verify` to compare with saved measurements. A fresh checkout and the published model are sufficient for the audit. The Transformers check also needs the reference configuration and tokenizer.

```sh
python scripts/workshop/export.py build --reset --selection-sha256 "$RESET"
python scripts/workshop/export.py audit --reset --model-sha256 "$MODEL"
python scripts/workshop/hf_probe.py --reset --model-sha256 "$MODEL"
nanollm repair runs/recorded-reset --example artifacts/experiments/repair-reset/example.json --policy reset
```

For a fresh checkout, download the [adapter](../RELEASE.md#download-the-follow-up-experiments) before the CPU command. A base installation can also use just [the example](https://huggingface.co/nicktitterton/nanollm/blob/repair-reset/example.json) and a C11 compiler. Add `--refine` to check the selected build at 5 fs.

**Session 96** starts with intact gears. All four launches overload the supports. The first answer, `005000059000000000`, keeps the driver and installs cut 059 on H16. Four starts pass, with a score of 0.55937. The next command changes the diagnosis to ‘pass’ and reproduces that machine. At 5 fs it still passes all four starts and scores 0.55523.

The Spark CPU replay matched the archived session exactly. The Mac wheel agreed on all 12 coarse and four refined verdicts. **One diagnostic differed.** The last launch of the starting machine reached a minimum separation of 0.677293 on the Spark and 0.680647 on the Mac in units of the interaction diameter. The threshold is 0.68. Both failed the support limit, but only the first failed clearance too. Counting the [first failed check per launch](../src/nanollm/rival/program.py) gave a tie on the Spark, resolved in favor of clearance. Support won on the Mac. The two refined scores differed by less than 2.1 × 10⁻¹⁰. Use the published observations when reproducing the model's input.

## Reconstruct the two-round games

Use [Repair Episodes](https://huggingface.co/datasets/nicktitterton/atompile/tree/repair-episodes) with [Repairs](https://huggingface.co/datasets/nicktitterton/atompile/tree/repairs). The new decisions have IDs starting with `reset.`. Each decision, offer, reply and training launch has an episode number and a position within that episode. The `shared_id` column points back to the original training decision for rounds 0 and 1. Keep only rows where that column is null when **adding** the reset data to the original league. This avoids double counting 24 decisions and 480 launches. Use the full 24 rounds to study the policy on its own.

Before looking at deployment, check the training decisions. These commands read the completed round records and compare them with the recorded training history.

```sh
python scripts/workshop/pack_reset.py contrast
python scripts/workshop/pack_reset.py contrast --verify
```

After evaluation, the build needs the reset training and deployment logs, the published selections, and the original Repairs dataset. Set `REPAIRS` to the SHA-256 of its manifest and `RESET` to the new selection digest.

```sh
python scripts/workshop/pack_reset.py build --repairs-sha256 "$REPAIRS" --selection-sha256 "$RESET"
```

To audit a download, put both datasets under `artifacts/experiments`. Set `EPISODES` to the independently recorded SHA-256 of the Repair Episodes manifest. The [audit](../src/nanollm/workshop/episode_archive.py) restores the training and installation records in a temporary folder, checks shared training trajectories and reconstructs the comparison from the measurements in the two archives. It needs neither a GPU nor the original run directories.

```sh
python scripts/workshop/pack_reset.py audit --sha256 "$EPISODES"
python scripts/workshop/pack_reset.py audit --sha256 "$EPISODES" --verify
```

## Could a single cut replace both edits?

Seeing [the selections](#which-designs-were-selected) suggests a simple control. Starting from each of the 192 requests, use an intact driver and cut 059 on the follower. **Change nothing else.** The [existing engineering rule](repairs.md#what-was-selected) also moves the shafts.

One version installs this pair unconditionally. The other measures the four starts at 20 fs and uses it only if that score beats the opening. The latter spends at most one proposal. Freeze these decisions before collecting any further 5 fs measurements for this control. Repeat the comparison with the learned models separately on the first and second halves of the study. The [diagnostic plan](../configs/one-cut.json) uses the earlier resampling and transfer metrics. We chose the baseline after seeing the deployments and before testing the selected 120B builds.

### Run the one-cut comparison

The first step reads only the coarse attempts in Repairs. A [replay](../src/nanollm/workshop/one_cut.py) checks those against the original selection. It uses a measured cut-059 proposal whenever it finds the exact geometry on the same installation. To fill a gap, run that pair on the original simulator host. If the opening already has those cuts, the two candidates are identical and the opening wins the tie.

```sh
python scripts/workshop/one_cut.py select --workers 2
python scripts/workshop/one_cut.py select --verify
```

Publish the choice file and use its digest as `CUT`. The next stage also uses any identical measurements from the controls and first 96 120B tests. It must run after those panels. The second 96 measurements here are independent of the deployment choices of the reset policy.

```sh
python scripts/workshop/one_cut.py test --sha256 "$CUT" --workers 4
python scripts/workshop/one_cut.py test --sha256 "$CUT" --verify
python scripts/workshop/one_cut.py measure --sha256 "$CUT"
python scripts/workshop/one_cut.py measure --sha256 "$CUT" --verify
```

The compressed record from `measure` holds only the additional trials. Replay it alongside Repairs without a model or a new simulation. Set `REPAIRS` to the manifest digest of that dataset. For the second command, also supply the reset selection digest `RESET` and the Repair Episodes dataset digest `EPISODES`.

```sh
python scripts/workshop/one_cut.py replay --sha256 "$CUT" --repairs-sha256 "$REPAIRS"
python scripts/workshop/one_cut.py second --sha256 "$CUT" --reset-sha256 "$RESET" \
    --repairs-sha256 "$REPAIRS" --episodes-sha256 "$EPISODES" --verify
```

### How many choices does one cut explain?

The [published control](../reports/one-cut-selection.json) makes a change on 41 of the first 96 requests. It matches the supervised deployment on 88 and the self-play deployment on **92 of 96**. Every disagreement involves the one-cut procedure making a change that a trained policy declined or never tried. On the second 96 installations the control makes 40 changes.

The control reused a measurement on 175 out of 192 installations. On 64 the opening already had the requested cuts, on 94 a previous control or 95B attempt gave the exact machine, and on another 17 it was among the first 120B proposals. The remaining 17 needed 68 new direct launches. This count describes the coarse selection. Whether the changes help after a new installation requires a second panel.

```sh
CUT=1b08cd81ab3ba48f59ef2552b548f0a739bd99ccd97928fd10ae2ef43a1d52c5
```

### Which edits did the policies miss?

In 64 of the first 96 sessions the proposed cut would change the machine. The simulation favored switching in 41. The supervised policy offered this exact machine in 54 of the 64, including 33 of the 41 improvements. Self-play raised those counts to 59 and 37. On the four remaining improvements, sessions 8, 36, 42 and 60, the league left the machine unchanged **on both attempts**. None of these four was a case of the selector rejecting an improved proposal.

For a case-by-case check, add `--differences reports/one-cut-differences.json --verify` to the first archive replay command. For the second group, add `--differences reports/one-cut-second-differences.json` to the command that already includes `--verify`. Omit `--verify` to write a new diagnostic file. In either group, `eligible` excludes starting machines already fitted with that exact cut. `offered` counts sessions where at least one attempt produced the exact build. `helpful` uses the original four 20 fs launches. Each disagreement preserves both command strings, the faults the simulator reported, the final choice and the two fine tests. The replay checks that the per-session differences sum to the measured policy gap after dividing by all 96 sessions.

### Was it better to install the cut every time?

**It depended on whether the installation changed.** Both one-cut strategies keep the exact shaft mounting. One switches only if the 20 fs attempt beats the opening. The other always installs cuts 000/059, without looking at a test. The [first 96 paired measurements](../reports/one-cut.json) use the finer 5 fs setting for all five methods.

| Strategy | Original score | Original passes / 384 | Score on transfer | Passes on transfer / 384 | All four on transfer / 96 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original machine | 0.34596 | 225 | 0.33892 | 225 | 41 |
| Supervised | 0.47022 | 304 | 0.42273 | 281 | 54 |
| Self-play | 0.49281 | 317 | 0.43893 | 294 | 55 |
| Switch only after an improvement | **0.50658** | **330** | 0.45525 | 306 | 57 |
| Always install 000/059 | 0.48454 | 322 | **0.48124** | **327** | **62** |

On transfer, self-play trailed the conditional switch by 0.01632 with a paired 90% interval for model minus control of [−0.03316, −0.00237]. **Four holds explain the whole deficit.** In [sessions 8, 36, 42 and 60](../reports/one-cut-differences.json) the retained model designs scored zero on transfer. The simple switch scored 0.66070, 0.07568, 0.21966 and 0.61083. The model diagnosed the first fault correctly on the first three. It repeated the same physical proposal on its second attempt each time.

On the original installation, the conditional switch gained 0.02205 [0.01211, 0.03423] over installing 000/059 every time. After remounting, that difference reversed to −0.02599 [−0.04879, −0.00393]. Of 384 new starts, 304 succeeded in both conditions, two only with the conditional switch and 23 only with the unconditional installation. **On the shared passes** the conditional switch delivered 65.48% versus 64.57%. Selection on one installation improved performance there but missed builds that worked under new errors.

The unconditional design also passed 19 more launches than the [earlier rule](#did-self-play-improve-repairs) that changed the mounting. This particular control was prompted by the chosen designs and evaluated on the same gear family. The [additional trials](../reports/one-cut-trials.json.gz) and the public Repairs dataset reproduce the comparison. Keep the second group of 96 installations separate.

### Did the reset policy reproduce a single-cut rule?

**It made the same 96 choices as the conditional rule.** Of the 64 start machines that differed from 000/059, 40 benefited from that change in the 20 fs test. The [per-request records](../reports/one-cut-second-differences.json) show that the supervised model proposed the exact change on 26 of those 40 requests. Uninterrupted self-play proposed it on 28. The reset model proposed it on all 40, and on the other 24 too.

| Choice on requests 96 to 191 | Original score | Original passes / 384 | Transfer score | Transfer passes / 384 | All four on transfer / 96 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Uninterrupted model | 0.41269 | 278 | 0.35911 | 249 | 45 |
| Reset model or conditional switch | 0.45376 | 310 | 0.41085 | 286 | 52 |
| Always install 000/059 | 0.44603 | 313 | 0.46533 | 313 | 63 |

**Committing to the cut before seeing the installation helped on transfer.** The [second set of measurements](../reports/one-cut-second.json) gave a paired difference for conditional minus unconditional of −0.05448 [−0.07992, −0.02982]. Both passed 284 starts. Two passed only with the conditional rule and 29 only with the unconditional one. Within the shared successes, the conditional rule had a slightly higher fraction of input work reaching the brake, 64.39% versus 63.57%.

On the original installation the conditional rule gained 0.00773 [−0.00198, 0.01851]. A good choice for the original installation can be a poor bet after remounting. These results apply to a known S8–H16 tooth pair on a prescribed-speed drive. They say little about an unfamiliar family or a [constant-torque motor](fixed-torque.md).

## Can a second attempt use the mounting learned in self-play?

On 91 of 96 requests the uninterrupted league's second proposal [repeated one of the two previous builds](#does-a-repeated-prompt-always-get-the-same-answer). A new command can still leave the machine unchanged. A different candidate is valuable only if it runs well. The [next comparison](../configs/second-attempt.json) keeps both the two-attempt budget and the original GPU batches. It changes the interpretation of a repeated **second** proposal.

Take the [two unadjusted winners](permanent.md#which-machine-won-validation) of a separate validation search. Both have cuts 000/059. One comes from the last machines of 120B self-play. The other is the best of the six starting designs. No fine performance result enters this choice.

| Method | First attempt | Second attempt |
| --- | --- | --- |
| League | First model reply | Second model reply |
| Trained target | Same | On a repeated machine, aim for 81.50 Å span, −5.75 Å axial offset and register 5 |
| Original target | Same | On a repeat, aim for 82.10 Å, −2.00 Å and register 0 |
| Alternative token | Same | On a repeat, try a different value in one design field |
| Rule | Install 000/059 at the original mounting | Aim for the trained target on every request |

The [edit helper](../src/nanollm/rival/retry.py) works from the **first proposed machine**, even when it lost to the opening. It chooses the nearest permitted span and axial changes, with ties following the action table. It can set the cuts and register exactly. It retains the original model command if the replacement would also repeat a build. The two targets use the same procedure. The rule uses a product of training but requires no language model at repair time.

The token alternative leaves the diagnosis alone. Among single-field changes that create a new machine, pick the largest ratio of alternative to winning probability at that position. Break ties by field order, then code. Later fields are copied unchanged. Their recorded probabilities describe a different prefix and cannot score the whole new answer.

Choose the best of the opening and two attempts on four 20 fs launches. Keep the earliest on ties. Commit those choices, then run four 5 fs launches both on the original installation and on a different installation under the same requested load and speed. Include [both one-cut controls](#was-it-better-to-install-the-cut-every-time) even though they need fewer attempts.

**The primary comparison** is trained target minus original target on transfer for requests 96 through 191. Use all 96 paired scores, including ties, with the same 8,192 stratified resamples. The first group of 96 is exploratory. Its reference results and the older controls for both groups were already known. We fixed the procedure before the new launches and before the 120B deployment on the second group. The other comparisons help identify what the language model adds to a rule with access to the selected mounting.

### Repeat a comparison

Run from a training checkout after the original [repair comparison](#compare-successive-edits) and [one-cut measurements](#which-edits-did-the-policies-miss). The [runner](../scripts/workshop/second_attempt.py) reuses the recorded model replies and checks all existing grades. For the second group add `--reset-sha256 "$RESET"` to each command. This selects the group that includes the reset policy. Both groups use the **uninterrupted league's** first and second proposals.

```sh
python scripts/workshop/second_attempt.py select --workers 3
python scripts/workshop/second_attempt.py select --verify
```

Publish the selection before the finer runs. Use its printed digest as `PICKS` for that group.

```sh
python scripts/workshop/second_attempt.py test --workers 3 --sha256 "$PICKS"
python scripts/workshop/second_attempt.py test --verify --sha256 "$PICKS"
python scripts/workshop/second_attempt.py measure --sha256 "$PICKS"
python scripts/workshop/second_attempt.py measure --sha256 "$PICKS" --verify
python scripts/workshop/second_attempt.py replay --sha256 "$PICKS" --repairs-sha256 "$REPAIRS"
```

Replay uses the new launch records and the published Repairs data. For the second group also add `--episodes-sha256 "$EPISODES"` to replay. No GPU or reintegration is needed. Replay checks the action, selection, measurements and statistics.

### Which second attempts won the first 96 trials?

The [committed selections](../reports/second-attempt-first-selection.json) include every command, legal candidate and score before the 5 fs comparisons. The existing measurements covered some options. We needed **1,032 additional launches**, with 35,156,424 integration steps. A second attempt is distinct if neither previous attempt on that installation used the resulting machine.

| Method | Distinct second builds / 96 | Second attempt selected | Deployment differs from league | Selection score at 20 fs |
| --- | ---: | ---: | ---: | ---: |
| League | 5 | 4 | 0 | 0.48812 |
| Trained target | 96 | 68 | 64 | 0.60670 |
| Original target | 80 | 28 | 24 | 0.54146 |
| Alternative token | 96 | 38 | 34 | 0.52465 |
| Rule | 96 | 67 | 68 | 0.62490 |

Aiming at the trained target and the rule picked the same machine in 91 sessions. A distinct second build does not guarantee a better one. These scores use the measurements that chose the machine. The [CPU example](repairs.md#try-a-different-mounting-on-a-repeat) lets you inspect one such intervention.

```sh
PICKS=c274bdc7a8cc2dd377ca22422f933c23616d9be73d64676308650f3b5d42e99f
```

### Did the second attempt improve the repaired machine?

**Aiming at the trained mounting helped. A rule using that mounting did just as well.** This first group is exploratory. The [measurements](../reports/second-attempt-first.json) include 976 additional launches at 5 fs, totaling 134,078,308 integration steps. Both computers reproduced the comparison. The Mac also read the earlier launches directly from the public [Repairs tables](https://huggingface.co/datasets/nicktitterton/atompile/tree/repairs), alongside the [new trials](../reports/second-attempt-first-trials.json.gz).

| Strategy | Original score | Original passes / 384 | Transfer score | Transfer passes / 384 | All four on transfer / 96 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Unmodified league | 0.49281 | 317 | 0.43893 | 294 | 55 |
| Alternative token | 0.51892 | 336 | 0.45602 | 307 | 57 |
| Original target | 0.54264 | 349 | 0.46905 | 318 | 60 |
| **Trained target on a repeat** | **0.60137** | **357** | **0.55541** | **337** | **72** |
| Rule with the trained mounting | 0.61881 | 364 | 0.55924 | 340 | 72 |
| Always install 000/059 | 0.48454 | 322 | 0.48124 | 327 | 62 |

**Which part helped?** Targeting the trained mounting beat targeting the best original by 0.08635 on transfer, paired 90% interval [0.05977, 0.11419]. It scored higher on 57 installations, lower on eight and tied on 31. Merely changing one token gained 0.01709 [−0.00366, 0.03879] over the unmodified league. The trained fallback trailed the rule by 0.00383 [−0.01506, 0.00810] even though both used the same target. These results give little reason to pay for two model calls on these six openings if the rule is available.

**What about efficiency?** Among the 308 transfer starts that passed with both targets, the trained target delivered 13,163 eV from 19,192 eV of supply (68.59%). The original target delivered 13,293 eV from 20,466 eV (64.95%). The trained target used less input and delivered slightly less work. The score already includes failed starts. These energy fractions describe only shared successes.

Try the [same intervention on a single installation](repairs.md#try-a-different-mounting-on-a-repeat). The [other group](#can-a-second-attempt-use-the-mounting-learned-in-self-play) remains the primary comparison.

### Which second attempts won on requests 96 through 191?

The [second set of choices](../reports/second-attempt-second-selection.json) required 1,048 additional launches and 34,926,097 steps. Both hosts recovered the same selection, with digest `d6d064a37b3c3625e576594ba9c154c690df5cef7073d5e9d6e464cacc1ac331`. The score below uses the 20 fs measurements that selected the machine.

| Method | Distinct second builds / 96 | Second attempt selected | Deployment differs from league | Selection score at 20 fs |
| --- | ---: | ---: | ---: | ---: |
| League | 1 | 1 | 0 | 0.42289 |
| Trained target | 96 | 73 | 72 | 0.58184 |
| Original target | 80 | 26 | 25 | 0.49853 |
| Alternative token | 96 | 47 | 46 | 0.49100 |
| Rule | 96 | 72 | 73 | 0.58665 |

The unmodified league repeated an earlier build on its second try in 95 of 96 sessions. Directing a repeated proposal toward the trained mounting selected the same machine as the hand-written rule in 94 sessions. The primary comparison is between the two mounting targets on the changed installations at 5 fs.

### Did the trained mounting help on the second group?

**Yes. The choice of target mattered more than how we got there.** On requests 96 through 191, aiming a repeated proposal at the trained mounting gained **0.09867 [0.06282, 0.13548]** in transfer score over aiming at the best original mounting. This was the [planned comparison](#can-a-second-attempt-use-the-mounting-learned-in-self-play). The trained target scored higher on 61 installations and lower on 13, with 22 ties. It gained 17 complete installations and lost five. Both targets used the same first answer from the uninterrupted model.

| Strategy | Original score | Original passes / 384 | Transfer score | Transfer passes / 384 | All four on transfer / 96 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Unmodified league | 0.41269 | 278 | 0.35911 | 249 | 45 |
| Alternative token | 0.47825 | 319 | 0.39704 | 284 | 48 |
| Original target | 0.48292 | 327 | 0.42250 | 294 | 54 |
| **Trained target on a repeat** | **0.58891** | **353** | **0.52117** | **326** | **66** |
| Rule with the trained mounting | 0.59368 | 355 | 0.50996 | 321 | 64 |
| Always install 000/059 | 0.44603 | 313 | 0.46533 | 313 | 63 |

**What did the language model add?** Only sessions 96 and 108 distinguish the trained fallback from the rule. In both, the model initially proposed no change to the intact machine.

- On 96, the second answer repeated the opening. The fallback selected the new mounting. The rule had also tried changing only the follower, which beat the new mounting on the initial test.
- On 108, the model changed only the follower on its second attempt. That proposal was new, so the fallback never ran. The rule tried both options and selected the new mounting.

The fallback won on transfer in both cases. It gained five starts and 0.01121 [0, 0.02474] in transfer score over the rule. The interval reaches zero. In the [first group](#did-the-second-attempt-improve-the-repaired-machine) the rule led by three starts. Neither comparison establishes a reliable advantage for calling the model when this mounting is known.

**Energy accounting.** On 277 transfer starts that passed with both targets, the trained target delivered 11,888 eV from 17,356 eV of supply (68.50%). The original target delivered 12,025 eV from 18,718 eV (64.24%). The trained target used 7.3% less input and delivered 1.1% less work. The remaining starts included 49 successes unique to the trained target and 17 unique to the original. All starts count toward the score.

The [paired analysis](../reports/second-attempt-second.json) used [1,088 additional fine launches](../reports/second-attempt-second-trials.json.gz) with 144,742,712 integration steps. We verified the saved trials and repeated the analysis from the [Repairs](https://huggingface.co/datasets/nicktitterton/atompile/tree/repairs) and [Repair Episodes](https://huggingface.co/datasets/nicktitterton/atompile/tree/repair-episodes) tables on the Spark. Both groups used the same six familiar opening builds. These findings concern a prescribed-speed rigid drive.
