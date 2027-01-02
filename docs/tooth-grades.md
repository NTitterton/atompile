# Can a designer forecast a failed start?

Several of the earlier [launch forecasts](machine-practice.md) reduced to a constant answer. This time each machine comes with historical examples, and the digits for pass and fail change places. The [direct experiment](three-neighbors.md) tests a three-site explanation found in an earlier panel. Can the [designers](brake-players.md) recognize which combinations work on new wheels?

## Two versions of a pass or fail question

Keep the outer 13 cuts, center cut and brake fixed within each prompt. Show all 16 choices for the two remaining cuts. The first character in each triple is site 8, the second is site 9 and the third is site 10.

- **Examples.** Show results at this brake for triples `000`, `011`, `101`, `112`, `201`, `210`, `303` and `313`. Each example comes from [Opposite Teeth](opposite-teeth.md), where the recorded grades for that triple agree on this test.
- **Rule.** Give the same examples and the proposed local rule, including its exception for the middle brake. This checks the ability to apply a stated rule separately from recognizing a pattern in the examples.

All 32 triples appear in the forecasts. The **primary comparison excludes the eight triples shown in each prompt**. Score one answer per wheel and brake. Require a pass at both integration steps. A disagreement therefore counts as a failed case.

## Compare frozen players

The [protocol](../configs/tooth-grades.json) uses the original GPT-OSS-120B and the nine frozen designer adapters trained before this follow-up. Read both next-digit logits at the end of each option. No earlier reply enters the next option's context. Reverse option order and swap the meaning of the two digits independently. Round each pass-minus-fail margin to the nearest millionth, with ties to even. Sum the signed margins over the four prompt variations and across all three seeds of an adapted player. Predict a pass for a positive total. The original model uses the same four variations.

This is a transfer test. The adapters learned to **choose** from different two-site edits using a work score across five brakes. They have never been trained to give binary answers in this format. The forecasts use raw logits without subtracting the frozen model's answers. Repeat the evaluation with group and player order reversed. Publish the raw scores before starting the new interventions.

## What to count

Compare the number of correct forecasts from the self-play designers against original GPT-OSS on 16 backgrounds × 24 unseen triples × three brake settings, with only the historical examples provided. Report gains and losses on identical questions. Include the supervised and fixed-opponent designers, the stated rule and both constant answers. Report both classes, the eight shown triples, the rule prompts and the full set separately. Each background has many related measurements. Repeating one triple across 16 wheels does not create 16 independent laws of contact.

## Replay the readout

Use the [pinned GPU environment](../AGENTS.md#checks), the original GPT-OSS checkpoint and [Two Cuts adapters](brake-players.md#train-the-two-roles). Export `PLAN` as the SHA-256 of `reports/three-neighbors-plan.json`. Use `tokens` on a fresh output path, then `rebuild` to check the token order. The [encoder](../src/nanollm/workshop/tooth_grades.py) tests both possible digits after every marker against the complete text. The marker itself has no answer appended.

```sh
tool=scripts/workshop/tooth_grades.py
python "$tool" rebuild --plan "$PLAN" --checkpoints "$CHECKPOINTS"
```

Set `TOKENS` to the SHA-256 of `reports/tooth-prompts.json`. Keep group membership fixed. Each prefix group has 192 contexts. Each context has 16 markers, with two logits per marker. The second traversal reverses the order of groups, adapters and batches of 16. Both traversals must yield identical unrounded scores and the same frozen features. Use `record` on new output paths. Use `verify` for the same completed job with its own execution times.

```sh
for phase in predict repeat record verify
do
    python "$tool" "$phase" --plan "$PLAN" --tokens "$TOKENS" \
        --models runs/brake-players --output runs/tooth-forecasts \
        --checkpoints "$CHECKPOINTS" || exit 1
done
```

[The CPU reader](../src/atompile/tooth_grades.py) restores 245,760 raw logits. In each answer string the outer index is background, then three-site code in digit order, then brake in increasing order. Under the eight examples there are 1,152 scored cases and 384 diagnostic cases for repeated example codes.

## Score the measured launches

[The scorer](../src/atompile/tooth_forecasts.py) keeps an answer only once for each wheel and brake, even when the two integration steps disagree. A predicted pass requires two measured passes for credit. A predicted failure gets credit when one or both fail. Each player has a separate count of missed passes and false passes. A positive paired gain counts a correct self-play answer on a case where its opponent was wrong.

To verify an existing comparison in the research checkout, set `VOTES` and `MEASURED` to the SHA-256 values of `reports/tooth-forecasts.json` and `reports/three-neighbors.json`. The command replays the original forecasts and checks the paired simulation records. Use `record` for a new output file.

```sh
python scripts/workshop/score_teeth.py verify \
    --forecasts "$VOTES" --result "$MEASURED"
```

## Which questions went to the model?

The [input receipt](../reports/tooth-prompts.json) contains 230,272 nonpadding tokens and 12,288 binary queries. There are 96 panels in each mode. Showing each panel with two label mappings and two cut orders gives 768 prompts. A second implementation checked the displayed triples, answer positions, historical examples and identity of each drawing.

Use `TOKENS=7c0504ed83970efa072c8d48aedaed0b029ef0d0d82996c1a412220859bd83ac` with the [published drawings](three-neighbors.md#the-proposed-pass-pattern).

[Try both forecast tasks](../examples/benchmark/README.md#three-neighbors) with a standard-library script. Its 96 human-readable panels each contain 16 cuts in a single order. The model comparison above uses four presentations of each panel. Keep the number of requests in mind when comparing methods.

## Forecasts before the new launches

[All answers](../reports/tooth-forecasts.json) and [digit scores](../reports/tooth-forecasts.json.gz) are fixed. The Spark reproduced every one of the 245,760 scores when we reversed the order of batches, prompt groups and players. A separate calculation recovered all 12,288 binary answers from those scores.

The first count includes all 1,536 cases per row. The two change counts compare decisions made from half the presentations. For example, one half uses 1 for pass and the other half uses 0. Each half still includes both orders of the options. The last column counts ties in the full vote, which count as predictions of failure.

| Prompt | Player | Predicted passes | Changes when labels swap | Changes when order reverses | Ties |
| --- | --- | ---: | ---: | ---: | ---: |
| Examples | GPT-OSS | 734 | 1212 | 709 | 0 |
| Examples | Supervised | 729 | 1243 | 708 | 0 |
| Examples | Fixed | 788 | 1471 | 716 | 0 |
| Examples | Self-play | 793 | 1465 | 708 | 0 |
| With rule | GPT-OSS | 940 | 1105 | 787 | 0 |
| With rule | Supervised | 911 | 1199 | 808 | 0 |
| With rule | Fixed | 799 | 1394 | 769 | 0 |
| With rule | Self-play | 793 | 1392 | 773 | 0 |

The self-play designers show a strong preference for the digit 0. With examples alone they predict 1,493 passes when 0 means pass and 28 passes when 1 means pass. Even though adding the explicit rule leaves their pooled count at 793, it changes 592 individual decisions. The accuracy comparison will use the 1,152 held cases in each row.

Use `VOTES=ffedf6208848c99c9e7b7163c8b89bc4df34a59d05f84e9302569971e16d3796` to check the forecasts.

## Can four examples set a better threshold?

The [locked scores](#forecasts-before-the-new-launches) showed that switching the digits changed many answers. We decided on this [secondary analysis](../configs/tooth-thresholds.json) after seeing those forecasts, while simulations were running and before consulting the new outcomes. It leaves the original comparison intact. It requires no training and no additional model calls.

Take one set of 16 options with the same background, center cut and brake. Exactly four of those triples occur in the historical examples. Average the model's **pooled margin** separately on the earlier passes and the earlier failures among those four. Put the decision threshold halfway between the two means. Predict a pass only if the margin exceeds that threshold.

For example, if the mean on earlier passes is −4 and the mean on failures is −10, the new threshold is −7. A score of −5 changes from a predicted failure to a predicted pass. The labels come from earlier machines. We never use the actual outcomes on the new background to set the threshold.

Compare the self-play team's new answers with its original answers using only the examples prompt and the 12 remaining options per group. Also test what happens if the higher mean itself belongs to the failures. In a separate column choose the nearer mean, calling exact ties failures. A simple control predicts the majority result of the four examples, with failures winning ties.

Finally ask whether passes generally receive a higher score than failures in their own group. Compare each measured pass with each measured failure among the 12 held options. Count a tie as half a correct ordering, pool the counts and report how many groups have no such pair. This checks the ranking even if the decision threshold is poor.

The [calculation](../src/atompile/tooth_thresholds.py) uses integer margins and exact ratios. In each group, `numerator` divided by `denominator` is the historical midpoint in the same units as the pooled margin. A negative `direction` means the earlier failures had a higher mean score. Only the nearest-mean comparison uses this direction. The 1,152 answers per method omit all eight example triples and retain the original order of background, triple and then brake.

To repeat the calculation on published forecasts, run the following in the research checkout. Use `record` only to create a new file.

```sh
python scripts/workshop/tooth_thresholds.py verify
```

### How far did the answers move?

The [adjusted votes](../reports/tooth-thresholds.json) use the same model calls. Across all 768 groups of four historical examples, the known passes had a strictly higher mean score than the known failures. The nearest-mean and midpoint rules therefore always give the same answers. This observation concerns examples whose labels the prompt disclosed.

| Examples only, held triples | Original passes called | After adjustment | Answers changed |
| --- | ---: | ---: | ---: |
| GPT-OSS | 511 | 362 | 379 |
| Supervised | 507 | 336 | 389 |
| Fixed | 563 | 363 | 392 |
| Self-play | 566 | 364 | 394 |

The self-play team moved from failure to pass on 96 of the 1,152 options and from pass to failure on 298. The four-example majority predicts 192 passes. None of these counts measures accuracy.

Use `THRESHOLDS=36839b8e0610b435a762729110493d2efda28c4976f32e66fc08c73ab0f298a0` and the digest of the original `reports/tooth-grades.json` as `REFERENCE` when checking the subsequent comparison.

```sh
python scripts/workshop/tooth_thresholds.py check --choices "$THRESHOLDS" --reference "$REFERENCE"
```

## Did the designer recognize a working launch?

**It missed a pattern the three-tooth rule got right every time.** The [primary comparison](../reports/tooth-grades.json) scores 24 combinations absent from the examples at each of three loads on 16 new backgrounds. The self-play team corrected 97 errors the original GPT-OSS made, introduced 104 more and tied on the remaining 951 questions. Its net change was −7 out of 1,152. Always predicting a pass would have outscored all four model entries.

| Predictor | Correct with examples / 1,152 | False passes | Missed passes | Correct with rule also / 1,152 | Correct on shown triples with examples / 384 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Always pass | 656 | 496 | 0 | 656 | — |
| Always fail | 496 | 0 | 656 | 496 | — |
| GPT-OSS-120B | 599 | 204 | 349 | 645 | 295 |
| Supervised | 583 | 210 | 359 | 627 | 300 |
| Fixed opponents | 589 | 235 | 328 | 613 | 297 |
| Self-play | 592 | 235 | 325 | 620 | 299 |
| Evaluate the three cuts directly | 1,152 | 0 | 0 | 1,152 | 384 |

The two error columns refer to the examples-only condition. With the rule supplied in words, the original model gained 46 correct answers and the self-play team gained 28. Even on the 384 questions whose triple and answer appeared together in the prompt, the self-play team missed 85 with examples alone.

The benchmark reads the next digits for 16 options at a time. It tests transfer from a five-load design game to a particular pass/fail judgment. The result tells us little about how an unrestricted chat model would do with a scratchpad or a tool for evaluating the rule. The study used the same 16 backgrounds throughout. We preserved the [original forecasts](../reports/tooth-forecasts.json) and reconstructed every score from both grids and both classes separately.

## Can a new threshold fix the forecasts?

**Only a small part of the error.** The threshold from four examples raised self-play accuracy from 592 to 602 correct answers out of 1,152. It repaired 202 wrong forecasts and spoiled 192 correct ones. All 394 changes used the same recorded scores. Setting the threshold by the midpoint or choosing the closer of the two means gave identical answers.

| Player | Examples only | Adjusted | Examples with the rule | Adjusted |
| --- | ---: | ---: | ---: | ---: |
| Original GPT-OSS | 599 | 602 | 645 | 611 |
| Supervised | 583 | 596 | 627 | 618 |
| Fixed opponents | 589 | 599 | 613 | 607 |
| Self-play | 592 | 602 | 620 | 614 |

All four adjustments helped with examples alone, and all four hurt when given the rule. The self-play scores ranked a measured pass above a measured failure in 1,805 of 3,280 within-group comparisons (55.0%) with examples alone. Adding the rule raised that to 1,811 (55.2%). A threshold can move the boundary, but it cannot fix incorrectly ordered pairs. There were no empty groups or ties. The [full breakdown](../reports/tooth-threshold-grades.json) keeps the original scores for comparison.

## Score a submission

The [standard-library exercise](../examples/benchmark/README.md#three-neighbors) reads the original forecasts and direct-launch archive. It checks a submission before scoring it, separates the shown cases and reconstructs all seven reference entries for both prompts. No checkpoint or simulator is needed to play back the experiments.
