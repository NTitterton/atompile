# Why did the same adapters repair 67 gears in one test and 193 in another?

The GPT-OSS self-play designers saw the same 2,048 original gears in two published runs. On [ordinary AtomBench questions](direct-events.md#what-did-the-public-questions-measure) they earned 67 strict wins. In [One Inspection](one-inspection.md#did-the-trained-players-repair-the-gear) they earned 193. A simple estimate from earlier gears already earned 203. A strict repair keeps every working start and adds at least one.

This is a [retrospective analysis](../configs/edit-readout.json). We know the published counts. We change how we turn existing model scores into choices, without fitting new weights or using a new test set. The outcome is specific to these simulations.

## What can we separate?

The **public** question asks for one number from 0 through 47. The **inspection** format uses digit choices at 16 positions. At each tooth, three changes are legal. Both archives give one score per possible edit per seed. First align those scores by tooth and replacement cut. The formats also change the text the model sees. A difference between formats can reflect the question, the choice tokens or both.

Apply five rules to each format at three stages of training.

1. **Vote.** Each seed chooses its favorite edit. The majority wins. If all three disagree, take the first seed’s answer. This is the public rule.
2. **Mean.** Take the highest average raw score across seeds. A strong preference can outweigh two slight preferences.
3. **Difference.** Subtract the frozen model’s score on the same prompt and edit from each seed’s score, then average. A high score that stays high after training gives a small change.
4. **Bounded.** Center each seed’s 48 differences on their mean and apply the hyperbolic tangent. Average the resulting log probabilities, giving each seed a bounded adjustment before taking the most likely edit.
5. **Combined.** Before computing those log probabilities, add twice the [historical score](../src/atompile/inspection_rules.py) for each edit. This is the original inspection rule. The historical score uses earlier gears and the unedited draft’s 128 grades.

For comparison, **history alone** always chooses the highest historical score. Give all methods the same measured outcomes after making choices. Report strict repairs, damaged drafts, net starts gained, the number of distinct edits used and the most common edit. Count gains and losses against the historical choice on the same draft.

## Does the adjustment need the right gear?

Leave the historical estimate in place. Shift the complete table of averaged bounded adjustments by one drawing, then two and so on, wrapping at the end. At offset 1 the first drawing gets the second drawing’s adjustment, the second gets the third, and the last gets the first. Calculate strict wins at every offset. At offset zero check that this computation agrees with Combined on every drawing.

These 2,047 wrong assignments keep the same overall preferences across the 48 edit numbers. They move **both** the drawing and its start grades together. The [earlier control](one-inspection.md#did-the-trained-players-repair-the-gear) changed only the grades in the model input. Shifts reuse the same drawings and do not supply independent trials or a fresh test. A correction that consistently helps its own gear should outperform most of the shifted versions.

The tester is separate. The public tester archive keeps the top legal nominations and unrestricted favorite per proposal. Rebuilding a complete distribution over all possible starts would require new model calls.

## What accounts for the extra wins?

**Most of the improvement came from the historical estimate.** With the public text unchanged, the self-play vote earned 67 wins. Using the model’s bounded adjustment alone earned 25. Adding the historical estimate to that adjustment earned 199. The estimate alone earned **203**. Using the original inspection format led to the same conclusion, with 48 wins for the bounded adjustment and 193 when combined.

| Format and training | Vote | Mean | Difference | Bounded | Combined |
| --- | ---: | ---: | ---: | ---: | ---: |
| Public · supervised | 67 | 67 | 44 | 47 | 198 |
| Public · fixed opponent | 67 | 67 | 44 | 35 | 202 |
| Public · self-play | 67 | 67 | 29 | 25 | 199 |
| Inspection · supervised | 32 | 33 | 29 | 26 | 190 |
| Inspection · fixed opponent | 51 | 51 | 29 | 28 | 190 |
| Inspection · self-play | 51 | 49 | 46 | 48 | 193 |

Each cell counts strict wins on 2,048 drawings. Frozen GPT-OSS earned 71 in the public format and 53 in the inspection format. More varied actions alone did little. Subtracting the frozen scores increased the number of distinct public self-play choices from six under Vote to 25 under Difference while cutting strict wins from 67 to 29.

### Did the model improve the historical choice?

| Rule | Changed edits | Wins shared with history | Wins gained | Wins lost | Damaged drafts | Net starts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| History alone | 0 | 203 | 0 | 0 | 1,825 | +1,047 |
| Public · self-play with history | 384 | 171 | 28 | 32 | 1,831 | +1,020 |
| Inspection · self-play with history | 572 | 163 | 30 | 40 | 1,833 | +1,147 |

On the original inspection input, adding self-play increased the **total** number of working starts by 100 compared with history alone. It also damaged eight more drafts and lost ten strict wins overall. Which objective you choose matters. All six combinations with history finished below history alone on strict wins.

### What if each gear gets the wrong correction?

| Format and training | Correct pairing | Median wrong pairing | Range of wrong pairings | Fewer wins | Same | More wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Public · supervised | 198 | 199 | 184–213 | 862 | 159 | 1,026 |
| Public · fixed opponent | 202 | 199 | 182–218 | 1,402 | 107 | 538 |
| Public · self-play | 199 | 199 | 180–217 | 997 | 168 | 882 |
| Inspection · supervised | 190 | 173 | 145–203 | 2,003 | 11 | 33 |
| Inspection · fixed opponent | 190 | 193 | 167–216 | 673 | 108 | 1,266 |
| Inspection · self-play | 193 | 194 | 173–215 | 792 | 141 | 1,114 |

The last three columns count the 2,047 nonzero offsets. For both self-play rows the correct assignment sat near the middle. Supervision on inspection inputs stands out. Assigning those adjustments to other drawings reduced the win count on 2,003 shifts. That suggests the supervised correction responds to the particular input, although the correct pairing still lost 13 wins compared with history alone. We have no evidence here that adding self-play to this historical estimate improves strict repairs.

## Reproduce the comparison

The [report](../reports/edit-readout.json) contains 33 sets of decisions including both frozen controls. The [compressed archive](../reports/edit-readout.json.gz) stores every action as a base64-encoded sequence of 2,048 unsigned bytes, one per draft, with the first draft at byte zero. Each Combined entry also gives the 2,048 strict win counts in offset order, starting at zero.

In the [CPU environment](../AGENTS.md#checks), run the following from the repository root.

```sh
PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python scripts/workshop/edit_readout.py verify
```

The [reader](../scripts/workshop/edit_readout.py) authenticates the prior model submissions and the launch grades. It reconstructs the [historical estimates](../src/atompile/inspection_training.py) on the original training data and checks that each archived logit table reproduces its own answers. The verification order reverses the formats, training stages, batches and circular offsets.
