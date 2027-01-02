# Does a gear designer need to see the other choices?

The first [Two Cuts designer](marker-order.md) changed its answers on 477 of 480 wheels when we reversed the cuts. [Shuffled Cuts](shuffled-cuts.md) gives each drawing a different ordering during training. Still, the first marker can only see the question and its own text. The last marker can see every earlier offer as well.

What happens if we let GPT-OSS-120B read each of the 16 markers as if it were first? The model still sees the entire original gear and which two teeth are missing. It still sees the proposed cuts, their two local neighborhoods and an inspector’s opening. It can compare the sixteen scores at the end. It loses the ability to change an option’s score based on what came before it in the list.

## Change attention, keep all the words

Use the [same tokens](../reports/shuffled-inputs.json), including the independent shuffles of the designer and inspector options on 1,920 practice drawings. Score the next digits 0 and 1 at every marker. Keep all 200 question tokens and sixteen 11-token markers, with the same eight trailing pads. The [protocol](../configs/separate-cuts.json) changes what the model can see in all 36 attention layers.

- Each token in the question sees the earlier question and itself.
- The first token of **any** marker has position 200. The last has position 210. The marker can read the question and the causal part of its own eleven tokens. In layers with a sliding window, apply the original window to those logical positions.
- The two players share the input. Correct the digit scores against the frozen model with the same attention rule. Use the same supervised schedule and train separate branches against a fixed opponent and with self-play. This gives 18 new adapters, from three seeds, two roles and three stages. Each has 331,776 learned parameters in the last attention layer.

## Compare four presentations

Use the same 480 drawings and all 7,680 physical answers from Shuffled Cuts. We registered this [comparison](../configs/separate-cuts.json) after the shuffled fit and before collecting its test decisions or measuring its new wheels. Both studies evaluate on the very same questions. The original reversal test used an earlier set of 480.

| Presentation | Cut markers | Opening markers |
| --- | --- | --- |
| Standard | Ordered 00 to 33 | Ordered 0 to 15 |
| Shuffled | A permutation for this drawing | An independent permutation |
| Mirrored | Reverse the shuffled cuts | Keep the shuffled openings |
| Reversed | Reverse the shuffled cuts | Reverse the shuffled openings too |

The mirrored view gives each cut a different opening. The reversed view keeps the two halves of every option together. The same complete marker should see the same logical input wherever it appears. We will measure any discrepancy after restoring the physical order. A different first maximum on an exact tie is possible even with identical scores.

The primary comparison is **self-play with separate markers minus self-play with ordinary causal attention**, both trained with shuffling and tested on the shuffled view. Give each drawing its mean credit across the 128 starts in the 20 fs screen. A start that fails any brake earns zero. For a positive result require both a positive mean gain and a positive lower endpoint in 20,000 paired resamples within site pairs. Draw four questions with replacement in each of 120 site pairs. Report sorted ranks 500 and 19,501, counting from one.

Also compare with a fixed opponent, with supervision, and with the [local triples rule](brake-players.md). Report inspectors separately. Even perfect consistency when the whole list is reversed would leave open whether the choices work at smaller steps or with directly evaluated forces.

## Check what each marker can see

The [mask and projection](../src/nanollm/workshop/separate_cuts.py) use a different physical address for every token. The position for the rotary embedding is independent of that address. The final block evaluates only the 16 required queries. It keeps all keys and values and the model’s learned attention sinks. Padding can only attend to itself.

On CPU we compared the packed calculation with 16 separate copies of the original question, each followed by one marker. The [numerical test](../tests/test_separate_attention.py) uses native GPT-OSS attention with small synthetic weights, two consecutive decoder blocks and a tokenwise test MLP. We compared every real state in both blocks, all final readouts, input gradients and all eight query, key, value and output projection gradients. A change in the first marker or the padding left every other continuation unchanged.

Use the [CUDA environment](../AGENTS.md#checks) and the same checkpoint directory as [Shuffled Cuts](shuffled-cuts.md). Run from the repository root with `PYTHONPATH=src`. For the initial recording use `tokens` with `--checkpoints` and no token digest, then `probe` with the token digest and checkpoint folder. Use unused output paths for both commands. On an existing checkout the following commands replay the calculations.

```sh
tool=scripts/workshop/separate_cuts.py
TOKENS=$(sha256sum reports/separate-tokens.json | cut -d' ' -f1)
PROBE=$(sha256sum reports/separate-probe.json | cut -d' ' -f1)
python "$tool" reverse --tokens "$TOKENS" --checkpoints "$CHECKPOINTS"
python "$tool" repeat --tokens "$TOKENS" --probe "$PROBE" --checkpoints "$CHECKPOINTS"
python "$tool" inspect --tokens "$TOKENS" --probe "$PROBE"
```

The full-model check uses the first eight training drawings and their complete reversals. For the first drawing it also runs all 16 continuations individually through ordinary causal attention. It records both digit scores for every marker, including any numerical differences. The last command recomputes the differences on CPU without the weights.

### Check all 61,440 boundaries

Both passes gave the same [input receipt](../reports/separate-tokens.json). The 1,920 practice rows and 480 test rows in four presentations used 1,443,840 unpadded tokens. All 11 groups from Shuffled Cuts retained their exact token IDs, marker mappings and query positions. The other two groups reverse all 16 intact markers. Every marker could follow the question on its own, with either digit as a one-token continuation.

## Train from the same examples

The [trainer](../src/nanollm/workshop/separate_fit.py) copies the original optimizer, training examples, payoffs, shuffle and seed schedule from the [Shuffled Cuts plan](../reports/shuffled-fit.json). It starts with the same frozen GPT-OSS weights. Each seed gets a new designer and inspector. The fixed and self-play phases each restart from the supervised pair. An audit rebuilds the losses and gradients in display order and independently in physical order.

Run `preflight` without `--probe` to check the training inputs alone. The two GPU checks on practice questions must be complete before training. Select an unused `OUTPUT` directory. Repeating the training command can resume a partially completed run at the last completed phase. Keep both the `players` and `readouts` subdirectories for verification.

```sh
trainer=scripts/workshop/separate_fit.py
for phase in preflight train verify
do
    python "$trainer" "$phase" --tokens "$TOKENS" --probe "$PROBE" \
      --checkpoints "$CHECKPOINTS" --output "$OUTPUT" || exit 1
done
```

When recording new results in a fresh checkout, run `record` before `verify` with an unused report path. Verification checks that local training run against its own receipt, including its measured times.

## Count changes after reversing the whole list

The [reader](../src/atompile/separate_choices.py) compares 291,840 individual digit scores after restoring the intact options to the same order. It records the largest absolute shift, the count of unequal values and the count of different bit patterns. The last two can differ for positive and negative zero.

For each role it also counts changed decisions. A change is due to a rounded tie only when the entire vector of 16 probabilities matches after reversal and the first displayed maximum changes. A tie with any other change in the probability vector stays in the other changes column. The base model supplies just one score per marker. As in Shuffled Cuts, its opening is the opening at its preferred marker.

Use the fit’s SHA-256 as `FIT`, keep the same `OUTPUT` and point `VOTES` at an unused working directory. Prediction and repeat require the model. The final check recovers both player decisions from archived digits without loading the backbone.

```sh
vote=scripts/workshop/separate_choices.py
for phase in preflight predict repeat verify
do
    python "$vote" "$phase" --fit "$FIT" --checkpoints "$CHECKPOINTS" \
      --models "$OUTPUT/players" --output "$VOTES" || exit 1
done
python "$vote" check --sha256 "$CHOICES"
```

For a fresh example insert `record` before `verify` and set `CHOICES` to the digest of `reports/separate-choices.json`. The [prediction runner](../src/nanollm/workshop/separate_choices.py) reads no test rewards. Each of 19 weight sets must produce the same scores in two traversal orders.

## Score both teams on identical launches

The [grader](../src/atompile/separate_scores.py) reads all 7,680 completed gears from Shuffled Cuts. It recovers the totals and control launch record, recomputes the ordinary players’ choices from their digit scores and checks both simulations and players against the same list of questions. It then grades each new answer on the recorded measurements. These two experiments share all 4,915,200 five-brake trajectories per traversal.

Set `REFERENCE` to the SHA-256 of `reports/shuffled-choices.json` and `GEARS` to the SHA-256 of `reports/shuffled-gears.json`. For new results replace `verify` with `record` on the first run.

```sh
python scripts/workshop/separate_scores.py verify \
  --picks "$CHOICES" --reference "$REFERENCE" --gears "$GEARS"
```

The report separates how often the design passes all five brakes from how much work it delivers. It measures the inspector’s gains against its own designer and against a uniform distribution over the 16 possible answers. The latter holds the distribution of completed designs fixed across inspectors.

## Try the separate players

Download [Separate Players](https://huggingface.co/nicktitterton/nanollm/tree/separate-players) to try a designer or an inspector. The manifest SHA-256 is [`325de08ad9b47d4dabe09676a416d5d3ae3968420593ab5adbac545e3dee61ee`](https://huggingface.co/nicktitterton/nanollm/blob/fb7a71fe02cf969a912a8424db823f317687d7d5/manifest.json).

```sh
python scripts/download_experiments.py separate-players
```

Keep the drawing and weights fixed. Put the 16 choices in one order, reverse them intact, then move just the cuts. These commands use the saved digit scores, so the [reader](../scripts/workshop/try_separate_players.py) works on CPU.

```sh
export PYTHONPATH=src
tool=scripts/workshop/try_separate_players.py
python "$tool" --index 479 --view shuffled
python "$tool" --index 479 --view reversed
python "$tool" --index 479 --view mirrored
python "$tool" --index 479 --role inspector --view reversed
```

`order` lists the physical options in display order. Compare `physical` to see whether the model kept the same option. Compare `physical_probabilities` for changes in the full distribution. Each integer counts trillionths. An exact tie goes to the earliest marker. That can change the chosen option when the list moves. `mirrored` changes which opening shares a marker with each cut, while `reversed` preserves those pairings.

Choose `--policy supervised`, `fixed` or `league` for a trained player. The default averages the three self-play policies. Use `--seed` to try one. `--policy base` reads the original model with the same attention mask. The `standard` view shows each role's options in their original order. The question identifiers also appear in [Cut Permutations](shuffled-cuts.md#play-a-shuffled-game).

For live inference, use the CUDA environment, the pinned local base checkpoint and the repository's [attention implementation](../src/nanollm/workshop/separate_cuts.py). Loading a PEFT adapter alone leaves later choices free to see earlier ones. The live reader checks the entire saved batch when given an index. For a new drawing it takes the option maps from test row zero and fills the remaining 15 batch positions with practice drawings.

```sh
python "$tool" --live --checkpoints "$CHECKPOINTS" --index 479 --role inspector --view reversed
python "$tool" --live --checkpoints "$CHECKPOINTS" --drawing X00Y002311200000
```

[Replay the whole panel](../scripts/workshop/replay_separate_players.py) to check all 1,167,360 digit scores in eight groups of 240. This compares frozen states and all 19 sets of scores with the original run. The archived [physics results](shuffled-cuts.md) are shared with Shuffled Cuts. New drawings still need simulation.

## Challenge the other designers

[Cross-inspection](cross-inspection.md) pairs each inspector with designers from both other families on the shared test set. It compares the openings they chose using the best available repair at each opening.

## How close was the full-model probe?

On the first eight training drawings, the [frozen GPT-OSS run](../reports/separate-probe.json) reproduced every recorded logit on a second pass through the same layout. **Changing the layout changed the numbers.** We restored the original order before taking differences.

| Comparison with the packed run | Digit scores | Mean absolute difference | Maximum | Same top marker by logit gap |
| --- | ---: | ---: | ---: | ---: |
| Reverse 16 intact markers | 256 | 0.181727 | 1.145062 | 5 / 8 |
| Run 16 continuations individually on the first drawing | 32 | 0.439516 | 1.547176 | 1 / 1 |

All single digit scores changed. Subtracting the 0 logit from the 1 logit reduced the mean absolute change to 0.084957 under reversal and 0.116793 in the individual runs. The comparisons above use the original frozen scores before correction. The eight practice drawings are a diagnostic. We preserve the registered calculation and will report the measured sensitivity of the trained models. An attention mask alone does not establish numerical invariance for this implementation.

## Training on independent markers

The Spark finished the [18 adapters](../reports/separate-fit.json) in 3,088 seconds, using 5,040 updates and 80,640 presentations per role. We verified each adapter, checked the training mappings against Shuffled Cuts, and recovered practice selections independently in physical order. No adapter had the same file digest as an earlier shuffled player.

| Stage | Mean practice credit | Optimal answers / 1,920 |
| --- | ---: | ---: |
| Supervised | 0.343002 | 309 |
| Fixed opponents | 0.344770 | 346 |
| Self-play | 0.344583 | 342 |

These numbers use the drawings the model saw during training. The registered comparison concerns the shuffled view of the other 480 questions. The two training groups use the same practice and test partitions.

## Reversing the list

The [decisions](../reports/separate-choices.json) reproduce all 1,167,360 digit scores when we evaluate the models in the opposite order with the inputs fixed. We independently decoded 15,360 decisions across the four presentations. None required breaking a tie for first place.

Reversing the **intact markers** changed 291,838 of 291,840 raw digit scores after putting them back in order. For the self-play designer it changed 150 decisions out of 480. For the self-play inspector it changed 178. This is different from the mirrored view, where we change the associations inside the markers.

| Designer | Same physical cuts on reversal | Same physical cuts on mirroring |
| --- | ---: | ---: |
| Frozen | 255 | 59 |
| Supervised | 318 | 175 |
| Fixed opponents | 317 | 160 |
| Self-play | 330 | 163 |

All counts are out of 480. Each marker has a separate attention history, yet moving a complete marker within the computation can still affect the output. These measurements alone do not identify which numerical operation causes the change.

## Does separating the answers help?

**Yes on the registered shuffled test at 20 fs.** The [self-play comparison](../reports/separate-scores.json) gained 0.002263 mean credit. The central interval across 20,000 paired resamples was +0.000407 to +0.004123. The independent markers did better on 219 drawings and worse on 178. The other 83 drew the same wheel. There were 158 more starts that survived all five brakes, across 61,440 opportunities.

| Designer on the shuffled questions | Mean credit | Passing starts | Best design / 480 |
| --- | ---: | ---: | ---: |
| Ordinary attention, shuffled training, self-play | 0.336005 | 34,605 | 37 |
| Separate, supervised | 0.338125 | 34,754 | 51 |
| Separate, fixed opponent | 0.338348 | 34,769 | 51 |
| Separate, self-play | 0.338268 | 34,763 | 55 |
| Local triples | 0.339387 | 34,833 | 49 |
| Best measured answer per question | 0.367485 | 36,742 | 480 |

**The result supports separating the markers in this implementation.** Self-play itself finished six passing starts behind the fixed opponent, with a difference of −0.000080 in credit. The local model still led both. The independent self-play designer picked the best possible answer more often than the local model, but its other answers were costly.

This interval concerns variation across drawings on the one panel. It leaves open the effect of choosing other training seeds, the dependence on marker layout and whether the lead survives shorter integration steps.

We chose a [follow-up with finer steps](marker-refinement.md) after seeing this result. It reuses the same held-out decisions and measures their sensitivity to the simulation.

In [cross-inspection](cross-inspection.md#what-carried-over-to-a-new-opponent), the changing opponent gave no clear improvement over a frozen designer when challenging players from another training run.

A [layer-by-layer check](marker-arithmetic.md) traces the discrepancy in the frozen checkpoint on the original eight practice examples. It also tests a change in how the visible keys are laid out in memory.

The [frozen-model trace](marker-arithmetic.md#where-did-the-first-change-appear) found 60 changed scalar values inside first-layer attention under whole-option reversal. The compact calculation matched all eight practice drawings in both permutations, while switching calculations changed four of the eight top choices in the original order.
