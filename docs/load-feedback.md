# Does naming the hardest load help?

On [Pair Trial](pair-trial.md#what-did-the-opponent-learn), a learned tester picked load 7 on all 480 test requests, in each of three runs. It found the hardest load on 362 of 795 accepted trials. Using the previous drawing’s hardest load instead would have found it on 680.

The original prompt gave the worst cost as a number. It left out which load caused it. The designer and tester get one extra line in this [comparison](../configs/load-feedback.json).

> Incumbent worst load A, next B, gap G in squared error.

Replace A and B with the indices of the two hardest signed loads and G with the difference between their costs, rounded to the nearest (pN nm)², halves up. Prefer the smaller index in a tie. The [reader](../src/atompile/load_feedback.py) computes this line using the same measurements already available to each player.

## What can change?

The designer sees the sixteen-tooth draft and summaries of the 48 single substitutions. We know 648 additional, well-separated pairs exactly by adding effects at each signed load. Choose the best of those 697 drawings on the worst load. Call that gear the incumbent.

A designer can ask for **one more measurement** among the 432 remaining pairs. Keep the incumbent unless the measurement strictly improves its largest cost over the eight loads. A tester in self-play tries to make this extra trial worth as little as possible. The [payoff and decoder](pair-trial.md#can-gpt-oss-spend-the-query-better) stay fixed.

Compare the original GPT-OSS-120B adapters with new ones trained on the same 1,024 requests, seeds, epochs and objectives. The cue appears after the description of the loads, before the answer markers. Use the prompt each model trained on for the main comparison. Also run both sets of weights with the other prompt to see how much of the change requires training. No checkpoint selection on the new installations.

## Which cases are new?

In this family a pair weighs 115,570.736 Da including caps, and the four cuts on each tooth have identical mass. The smaller driver still uses eight teeth. Reuse the original draft for each rotational register. Measure the 49 initial drawings at **eight new shaft offsets**.

| Direction | Half radius, mÅ | Full radius, mÅ |
| --- | ---: | ---: |
| 1 | +30, +120 | +60, +240 |
| 2 | −40, +90 | −80, +180 |
| 3 | −30, −120 | −60, −240 |
| 4 | +40, −90 | +80, −180 |

Add the first column of each pair to 81.5 Å spacing and the second to −5.75 Å axial offset. The four directions are perpendicular in successive pairs after dividing by the allowed 100 and 300 mÅ shifts. These positions are distinct from all of [Whole Pattern](whole-pattern.md) and [Fixed Rim](fixed-rim.md).

Use every register at each location and 15 overlapping bands per register. Each band contains four magnitudes at both signs. The first is 716 pN nm in band zero and each increment is 25 pN nm. The largest magnitude in the final band is 1,141 pN nm. Use two sets of 256 angles, one and three sixty-fourths of a driver pitch after each of the original positions.

The 960 requests span 64 installations but share eight displacements and one design family. They test transfer to other placements in the same stationary simulation. There is no moving load, fracture or deformation in this score.

## What would count as a gain?

**Primary comparison.** Subtract the original self-play designer’s final worst cost from the informed self-play designer’s. Negative favors the cue. Average the paired differences over the three seeds, then over the 15 bands, eight registers and eight offsets. Report each seed, both radii, four directions and the range after dropping each direction with its two radii. Compare with the two training controls, adding the effects individually, nearest and median lookup.

**Tester check.** A change in the designer can make its opponent’s task easier. Give every tester the same scoring target by counting hits on Additive’s proposal on all 960 requests, including rejected proposals. Testers choose their load without seeing that proposal. Any load tying for worst counts. Compare with always choosing load 7 and with choosing the incumbent’s worst. Also report the testers on their own designers’ accepted trials. An improved tester alone cannot establish better gears.

The [grid builder](../scripts/workshop/feedback_grid.py) will measure all local responses so that every method can be scored. Only the 49 initial results go to the players. Commit those inputs and every choice before scoring new trials.

## Repeat the stationary measurements

Use the [native contact setup](../AGENTS.md#checks) with room for 128 tables and a fresh work path. For a new collection start with `--record` for the plan and pack steps. Use `--verify` with the published records.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
job=scripts/workshop/feedback_grid.py
python "$job" plan --verify
pin=$(sha256sum reports/load-feedback-plan.json | cut -d' ' -f1)
set -- --plan "$pin" --workers 2 --root "$WORK/load-feedback"
python "$job" measure "$@"
python "$job" repeat "$@"
python "$job" pack "$@" --verify
```

Reverse both angular and load order for the repeat. The entire signed table and stop codes must agree exactly after restoring order. At four angles in each table, compare an assembled gear against the calculation using local contributions. Require identical stop codes and at most one tick of rounding difference on the other readings. The 18,432 full-gear checks include one draft and three changing drawings per table. These are two runs on one host.

## What fits in the context?

The new training prompts use 383 to 386 tokens through the final marker. The previous 384-position array would exclude 269 rows. Keep the wording fixed and pad on the right to 400 positions for the informed training run and for **both** prompts in the test. The earlier weights were trained with padding to 384. The extra padding comes after every readout. We keep the model, batch size and update counts fixed. The new training run processes more tokens.

The [query check](../scripts/workshop/feedback_queries.py) verifies every legal continuation with the GPT-OSS tokenizer. Each of 16 starting positions has 27 possible pair codes. The tester has eight load codes. No answer is inserted before another question.

Use the [CUDA setup](training.md) with the same GPT-OSS-120B checkpoint. Run from the repository root. Supply a fresh cache folder under `$WORK` to create the hidden states. For a new set of prompts, generate the manifest with `--record` before running verification.

```sh
job=scripts/workshop/feedback_queries.py
python "$job" tokens --checkpoints "$CK" --verify
tokens=$(sha256sum reports/load-feedback-training.json | cut -d' ' -f1)
set -- --checkpoints "$CK" --tokens "$tokens" --cache "$WORK/load-feedback-prefix"
python "$job" prefix "$@" --record
python "$job" prefix "$@" --verify
```

## Reproduce the training comparison

Use the [Pair Trial training labels](pair-trial.md) in their original order. Regenerate the costs of 432 proposals per request, the target action and the additive prior. The [training driver](../src/nanollm/workshop/feedback_fit.py) compares their digests with the earlier run before replacing its prompt. Each of the three seeds starts with four supervised passes. Fork a copy of those weights for each of two branches. Give each branch another six passes with the same ordering, learning rate and number of steps. Only one branch trains its own tester.

```sh
job=scripts/workshop/feedback_fit.py
training=$(sha256sum reports/pair-trial-training.json | cut -d' ' -f1)
set -- --checkpoints "$CK" --tokens "$tokens" --training "$training" \
       --labels "$WORK/pair-trial-labels.i64" --output "$WORK/load-feedback-models"
python "$job" "$@" --cache "$WORK/load-feedback-prefix" --fit
python "$job" "$@" --record
python "$job" "$@" --verify
```

Use a fresh output path for fitting. Record a new run in a checkout without a fit report. To check an existing training folder against its report, use only the last command. The [CPU audit](../src/nanollm/workshop/feedback_audit.py) reconstructs every objective from saved logits. It checks the unmodified first batch, the two branches’ common initialization, the training order and the total number of examples and updates. Wall time and hardware readings belong to the run that produced the weights.

## What reaches the players?

Collect the known costs after both sets of angular measurements agree. For each placement look up only the draft and its 48 single substitutions. Check the sums in a second implementation that reads the drawings in physical order and the two phases in reverse order. For adjacent bands, six signed readings per drawing have to agree.

Use the [input builder](../scripts/workshop/feedback_inputs.py) on the resulting files. Only the first step reads the contact tables. The second accepts a digest of the observations and a checkpoint directory. It constructs both sets of prompts. All adapters get the same 960 requests in the same order. The observation archive has no response to any of the 432 possible trials.

```sh
job=scripts/workshop/feedback_inputs.py
tables=$(sha256sum reports/load-feedback-grid.json | cut -d' ' -f1)
python "$job" singles --tables "$tables" --root "$WORK/load-feedback" --verify
inputs=$(sha256sum reports/load-feedback-inputs.json | cut -d' ' -f1)
python "$job" tokens --inputs "$inputs" --checkpoints "$CK" --verify
```

Use `--record` on a new collection. That also checks every legal continuation using the complete prompts.

## Submit the trials

Give both sets of weights each of the two prompts. Each prompt needs one pass through the frozen layers, shared across all 24 adapters. Recompute the readouts with each adapter. Each position in a proposal is an index in the alternatives for the particular draft. Decode to physical cuts before comparing drawings.

The [decoder](../src/atompile/feedback_moves.py) subtracts the same prompt’s frozen scores for the same batch. It adds the original prior to the designers’ residuals. A separate raw policy uses the unadjusted frozen scores. The [runner](../scripts/workshop/feedback_players.py) has no argument for the directory of contact measurements. It needs the two sets of model weights, the prompts and the checkpoint. Sealing a submission needs the training costs for the lookup baselines.

```sh
job=scripts/workshop/feedback_players.py
fit=$(sha256sum reports/load-feedback-fit.json | cut -d' ' -f1)
tt=$(sha256sum reports/load-feedback-tokens.json | cut -d' ' -f1)
set -- --fit "$fit" --tokens "$tt"
for i in 1 2
do
  for view in plain informed
  do
    python "$job" "$@" --play "$view" --output "$WORK/load-feedback-play-$i" \
      --plain "$WORK/pair-trial-models" --informed "$WORK/load-feedback-models" \
      --checkpoints "$CK"
  done
done
python "$job" "$@" --record --output "$WORK/load-feedback-play-1" \
  --repeat "$WORK/load-feedback-play-2" --labels "$WORK/pair-trial-labels.i64"
```

Use `--verify` in the last command to check existing run directories against their decision file. It compares every tensor on both passes, then recomputes the choices in NumPy and checks them against the PyTorch training decoder. The compact record keeps a SHA-256 digest per score array, every proposed drawing and the exact eight residuals for each tester. Each learned entry is labeled by **training prompt / testing prompt / role and seed**.

## Score a locked submission

Once every choice is public, run the [scorer](../scripts/workshop/feedback_results.py). Check the compact record, including all baseline decisions, before the first trial. Require identical integer sums from the local tables and from indexing all 1,129 drawings at each angle. Repeat in reverse order of sites, bands, phases and drawings. Within a request count a shared drawing once even if several methods propose it.

```sh
job=scripts/workshop/feedback_results.py
picks=$(sha256sum reports/load-feedback-choices.json | cut -d' ' -f1)
set -- --choices "$picks" --labels "$WORK/pair-trial-labels.i64"
python "$job" "$@" --root "$WORK/load-feedback" --record
python "$job" "$@" --root "$WORK/load-feedback" --verify
python "$job" "$@" --verify
```

Skip the first command on a checkout with results. The final verification uses the compact record to reproduce every score and paired comparison. It cannot certify an unselected drawing’s cost without the contact measurements. The other two runs compute the best trial in hindsight and verify the distant-pair identity for every request.

## Did the new prompt change training?

Every trained tester still named load 7 on all 1,024 training cases. This happened for each seed with both prompts. A fixed first choice could still conceal a change in the probabilities assigned to the eight loads. We will also check the probabilities on new requests.

The table gives mean reductions in worst-load squared error in (pN nm)². Rejected proposals earn zero. Each entry averages all 1,024 **training** requests, then the three seeds where applicable.

| Method | Original | With the load cue |
| --- | ---: | ---: |
| Additive | 56.46 | 56.46 |
| Supervised | 53.33 | 49.27 |
| Uniform opponent | 61.55 | 60.87 |
| Self-play | 61.62 | 61.08 |

Self-play with the cue improved the original training score for one seed and lost for the other two. The mean gap is small compared with the differences between seeds. Neither column measures performance on new mountings.

The Spark spent 1,000 seconds encoding the new training prefix and 1,076 seconds fitting the three seeds. Each adapter has 331,776 trainable parameters. The audit recomputed the recorded objectives across all 3,072 update steps with a maximum absolute difference in the checked means of 4.45 × 10⁻¹⁶ or less. [Original training record](../reports/pair-trial-fit.json) · [New training record](../reports/load-feedback-fit.json)

[What did the testers learn?](load-incentives.md#did-anything-change-when-the-top-choice-stayed-the-same) A comparison of their full distributions against the best constant response and a different optimal response to each designer explains why the top choice alone is an incomplete measure.

## Which choices changed before scoring?

We froze the [submitted designs and load choices](../reports/load-feedback-choices.json) on 960 requests. All 15,866,880 float32 outputs agreed exactly on two Spark passes, including the base model and the crossed prompts. No designer tied at its best trial. There are 2,880 self-play decisions per row when pooling the three seeds.

| Training prompt | Prompt at test | Different from additive | Different from uniform opponent | Tester chose load 7 |
| --- | --- | ---: | ---: | ---: |
| Plain | Plain | 2,276 | 233 | 2,880 |
| Plain | With cue | 2,231 | 283 | 2,880 |
| With cue | Plain | 2,279 | 227 | 2,880 |
| With cue | With cue | 2,315 | 279 | 2,880 |

Switching from the plain design and plain prompt to both trained and prompted with the cue changed **1,057** of the 2,880 self-play proposals. Holding the weights fixed and changing only the prompt changed 986 decisions with plain training and 1,068 with cue training. The tester’s most likely load never changed. Whether the probability distribution became more useful requires the physical results.

The [Best Reply comparison](best-reply.md) uses the same prompts and training starts. Freeze its choices too before opening trial scores.

## Did the load cue improve the installed gear?

**The cue hurt on this panel.** After one extra trial, plain self-play reduced the incumbent’s worst squared torque error by 83.037 (pN nm)². Training and playing with the two hardest loads named reduced it by 78.208. The cue raised the final cost by **4.829 (pN nm)²**. That amounts to 5.82% of the plain player’s incremental improvement and 0.0145% of its final cost.

The [paired comparison](../reports/load-feedback-results.json) favors the cue on 100 requests, favors the plain player on 137 and ties on 723, averaging the three seeds within each request. Positive cost changes below favor the plain prompt.

| Group | Change in final cost (pN nm)² |
| --- | ---: |
| Seeds 2731503, 2731504, 2731505 | +3.456, +1.618, +9.412 |
| Half and full radius | +3.906, +5.752 |
| Directions 1 through 4 | +1.496, +17.325, −7.915, +8.410 |
| Omit each direction with both radii | +5.940, +0.664, +9.077, +3.635 |

The sign survives removing any one direction, though its magnitude depends strongly on the displacements. The bands overlap and all 64 installations share the same gear family. These are sensitivity checks on eight offsets.

### Which training method helped?

A larger reduction below means the final gear has a lower worst cost. Average over the same 960 requests and all three seeds. The original worst cost was 33,476.695 (pN nm)². A proposal that fails to improve it on a request earns zero for that request.

| Training | Plain at test | Cue at test |
| --- | ---: | ---: |
| Untrained | 0.188 | 0.592 |
| Supervised, plain | 73.148 | 75.853 |
| Supervised, cue | 68.187 | 72.312 |
| Uniform opponent, plain | **84.377** | 76.305 |
| Uniform opponent, cue | 71.345 | **80.077** |
| Self-play, plain | 83.037 | 76.298 |
| Self-play, cue | 69.549 | 78.208 |

Giving a new line to the plain self-play model cost 6.739 units of gain. Taking it away from the cue-trained version cost 8.659. With the line present in both cases, training on it helped by 1.910 overall, with a loss on one seed. Matching the cue in training and at test helped relative to a prompt mismatch. The original plain player still did better.

The additive estimate gained 79.420, nearest lookup 67.602 and median lookup 64.847. The best trial in hindsight gained 157.150. Of 960 requests, 611 had a better drawing among the 432 possibilities. Plain uniform training captured 53.69% of the available reduction. It chose an improving trial 1,274 times in 2,880 decisions. Plain self-play did so 1,270 times and informed self-play 1,222 times. The fallback matters. Forcing every proposed edit would have raised the cost on the remaining decisions for those three players.

### Did the tester find the worst load?

All twelve learned testers chose load 7. On the fixed additive proposals they each identified the worst load on **582 of 960** requests. Using the incumbent’s worst load instead gave **734**. This comparison includes proposals that were eventually rejected.

On the accepted proposals of the corresponding self-play designers, load 7 succeeded on 738 of 1,270 plain trials and 706 of 1,222 with the cue. The incumbent’s worst load succeeded on 1,051 and 996, respectively. These denominators include three seeds. The accepted drawings differ between players.

The Spark checked 1,083,840 drawing evaluations and 4,439,408,640 angle and load readings. Reversing the calculation reproduced the integer sums. No local evaluation was illegal, missed or clipped. The [compact measurements](../reports/load-feedback-results.json.gz) retain all decisions needed to reproduce the comparisons. These are stationary contact scores.

[What if the designer trains against the best reply?](best-reply.md#did-a-stronger-opponent-help-on-new-installations) The effect was small and changed sign with displacement. Checking the proposed drawing before installation mattered more.
