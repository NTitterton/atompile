# When the gear changes, does the model notice?

The [Single Chains](single-chains.md#did-an-independent-context-fix-the-choice) designer chose where to move material on 440 familiar gears. It failed on many exchanges that the original physical rule could solve. Here is one clue from the first guided self-play seed.

| What it chose | Training, 996 drawings | Evaluation, 440 drawings |
| --- | ---: | ---: |
| Move an eight-carbon chain | 959 | 439 |
| Median estimated gain of the fill, ppm | 26,397.5 | 244 |
| More estimated loss than gain | 7 | 141 |
| Improved every sector by 0.2% | 768 | 24 |

For the best exchange on each drawing, found by looking at all measured responses, the eight-carbon counts were 928 and 432. The evaluation drawings still had useful moves of this length. Even so, the learned designer often restored a chain where it made little difference.

## Hold everything but the proposed gain fixed

We can ask how the model scores the same position when we change its description. Take the chain code `+604176499254?`. It describes a fill of length eight at a nominal angle of 20°, radius of 17.6 Å and height of −0.1 Å. Only the last three digits give the estimated gain. Replace them with eight levels from 000 to 480. The other digits and all instruction tokens stay fixed.

The [diagnostic](../configs/site-preference.json) uses all 157 distinct position descriptions of this kind in the evaluation split. Rounded descriptions can stand for multiple actual sites. The new 1,256 prompts form a controlled experiment on **model behavior**. A particular location and gain might never occur together on an actual gear.

| Three digits | 000 | 128 | 192 | 256 | 320 | 352 | 416 | 480 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Estimated gain in ppm | 0 | 15 | 63 | 255 | 1,023 | 2,047 | 8,191 | 32,767 |

Score each prompt independently using all 136 tokens. Average across each row and column to separate score variation attributable to the position, the gain, and their interaction. For the main comparison, subtract the share explained by gain from that explained by position, then average those differences across the three guided self-play seeds. Positive values favor position. Also ask how often a 255 ppm fill outscores an 8,191 ppm fill at a different site. Compare with the case where the locations match.

This question came from examining the tested choices and some unusually high scores. The exact design was fixed before scoring the altered descriptions. Interpret the result only for these prompts and the chosen levels. It cannot establish a causal explanation for every failed move.

## Reproduce the controlled inputs

Only 27 of the [1,256 full descriptions](../reports/site-queries.json) appeared exactly in the original test set. All positions appeared. Within each set of eight requests only the 132nd token (index 131) changes. The fixed tester question comes after the designer's readout. One eight-item batch covers one location. Repeating the entire GPU run uses the same physical order, batch sizes and frozen base checkpoint. It estimates repeatability on this Spark.

Use the same `CHECKPOINTS` and `MODELS` directories as in [Single Chains](single-chains.md#supervise-the-designer-and-start-the-game), and a fresh directory in `WORK`.

```sh
script=scripts/workshop/site_preference.py
PLAN=3f6d71c82e5b95f46907fa4af3d62843722fbce9b051c3ace3b4a0c10201dc21
python "$script" confirm --checkpoints "$CHECKPOINTS"
for step in first repeat
do
    python "$script" "$step" --plan "$PLAN" --models "$MODELS" \
        --root "$WORK" --checkpoints "$CHECKPOINTS"
done
python "$script" verify --plan "$PLAN" --root "$WORK"
python "$script" check --plan "$PLAN"
```

Use `tokens` to create a missing question file, and `record` before `verify` when collecting new outputs. The [reader](../src/atompile/site_preference.py) keeps exact ties in a separate count. The denominator for the comparison at different sites is 157 × 156 ordered pairs. The comparison at the same site has 157 pairs. Neither count gives the number of distinct gears.

## Did the model choose the wrong cut or the wrong fill?

**The fill scores did most of the damage on the 440 evaluation drawings.** Keep the learned cut scores but restore the prior on every fill and the pass count rises from 38 to 732. Keeping the learned fills and restoring the prior on the cuts gives only 40 passes. The prior alone still wins with 954.

We recomputed every allowed sum of a cut score and a fill score, using either the learned rating or its initial physical prior on each side. The same physical order resolves ties. Both endpoints may change when we replace one set of scores. This is a retrospective diagnosis on the original [Single Chains](single-chains.md) splits. It introduces no new force calculations.

| Source of cut scores | Source of fill scores | Training, out of 2,988 | Test, out of 1,320 | Same test with separate contexts, out of 1,320 |
| --- | --- | ---: | ---: | ---: |
| Prior | Prior | 1,980 | **954** | **954** |
| Learned | Prior | 1,939 | 732 | 745 |
| Prior | Learned | 2,220 | 40 | 16 |
| Learned | Learned | **2,285** | 38 | 26 |

Each count covers three seeds. The prior repeats the same decision once per seed. On the main test the learned designer lost 916 passes and gained none. If we restore the prior's fill scores, 664 of the lost passes return. Other changes affect drawings where both policies had already passed or both failed. With the load sectors rotated half a step, the four counts in table order become 867, 769, 40 and 38.

### How the two changes interact

On the main test, adding the learned fill scores first cost 914 passes. Adding them after the learned cut scores cost 694. Averaging the two orders attributes **804 of 916 lost passes** to the fill scores and 112 to the cuts. On the training drawings the same calculation attributes **293 of 305 extra passes** to fills. This accounting rule divides any interaction equally. It describes these saved policies on these drawings.

Only 358 complete descriptions occurred in both splits. Even for these, the adapted scores from training and deployment differed. The largest absolute difference across those labels and three seeds was 2.974 with the shared instruction and 5.004 with separate full contexts. The [report](../reports/chain-diagnosis.json) records these discrepancies. The comparison uses the actual score matrices for each split.

### Reproduce the endpoint comparison

Use the complete `open-exchange` and `chain-players` snapshots under `artifacts/experiments` or use `--dataset` and `--weights` for other locations. The [reader](../src/atompile/chain_diagnosis.py) verifies both manifests, the mapping from descriptions to rows, the recorded test choices and the signed gain arrays. It uses only saved logits.

```sh
python scripts/workshop/chain_diagnosis.py
```

Use `--record` with a fresh target to rebuild the report.

## Did the model put too much weight on position?

The specific prediction failed. Across the three guided self-play seeds, the strength field explained **50.7%** of variation in the total score. Position explained **41.4%**, a difference of −9.28 percentage points in the planned order. Their interaction accounted for the remaining 7.8%. The percentages average the three separate decompositions and are rounded.

The bigger surprise was **which gain it preferred**. Keep the location identical and compare an estimate of 255 ppm with one of 8,191 ppm. In 432 of 471 comparisons the guided self-play score favored the smaller number. The supervised versions made that choice 103 times. Moving the two options to different sites did little to fix this.

| Guided training | Position share | Strength share | Smaller estimate wins at same site, out of 471 | Smaller estimate wins at different sites, out of 73,476 |
| --- | ---: | ---: | ---: | ---: |
| Supervision only | 32.4% | 62.1% | 103 | 25,734 |
| Uniform opponent | 41.0% | 51.2% | 457 | 59,439 |
| Self-play | 41.4% | 50.7% | 432 | 57,187 |

Every one of these three methods preferred 32,767 ppm to zero in all 471 comparisons. None increased strictly at every step on any of the 157 sites in any seed. A designer can respond strongly to the estimated gain and still rank intermediate estimates in the wrong order relative to the physical prior. These are controlled input changes. A whole-rim estimate can be wrong about the weakest sector, and some hypothetical inputs may never occur on a realizable gear.

Two independent runs on the Spark gave identical values for all 118,064 logits. See the [complete decomposition](../reports/site-preference.json) and [exact scores](../reports/site-scores.json.gz).
