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
