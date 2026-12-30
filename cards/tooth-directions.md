# AtomPile Tooth Directions

**Public practice · Work in progress.** Choose one of four cuts on each of sixteen teeth. Can a lighter duty in one direction justify a pattern that would fail to improve both? The search covers every one of the 4,294,967,296 possible assignments before excluding 17,619 for balance. Contact at one position depends on only two or three teeth. This lets you score a new drawing on a CPU from 500,192 signed readings.

[Choose your own mix](https://github.com/NTitterton/atompile/blob/main/docs/reversible-teeth.md#choose-your-own-mix) · [Measure the gaps between angles](https://github.com/NTitterton/atompile/blob/main/docs/angular-resolution.md) · [Read the original comparison](https://github.com/NTitterton/atompile/blob/main/docs/reversible-teeth.md#which-teeth-survived-the-two-directions)

On the stationary search grid, 17 designs take the lead as the positive share increases from zero to one. Repeating cut 1 becomes optimal near 59.55%. The winner at equal shares is optimal only between about 48.18% and 51.29%. Requiring a win over the same reference at both 40% and 60% leaves only a single change to tooth 10.

On the new angular grid the single modified tooth improved the simulated RMS across positive load shares from 40% to 60% at all three spacings. At 8.150 nm the smallest difference was just 0.000216 pN nm, less than one reading's rounding increment. The seven-edit candidate reduced RMS by 0.1424% at equal shares but lost at 60% positive. Neither improved both pure directions. These measurements describe mixtures of static loads, leaving actual motion and reversal untested.

{{COUNTS}}

## Get the first design question

```python
from datasets import load_dataset

ds = load_dataset("nicktitterton/atompile", "questions", split="search",
                  revision="tooth-directions", streaming=True)
print(next(iter(ds)))
```

## Search the assignments

The pair weighs 115,570.736 Da after replacing the carbon and hydrogen atoms at the teeth. The driver has eight teeth. The sixteen digits of `word` read from left to right in follower tooth order, starting at zero. Cut codes 0 through 3 correspond to masks 451, 707, 835 and 899. Geometry tables `rotors`, `edits` and `layouts` also include controls from [Whole Pattern](https://huggingface.co/datasets/nicktitterton/atompile/tree/whole-pattern). Interpret each code in `excluded` as the integer value of the base-four word. Exclude these complete drawings.

- `questions/search` crosses five numbers of positions per input pitch with five constraints on repetition. Period one requires identical teeth. Period sixteen leaves all teeth free. `solutions/search` gives the best eligible answer with equal weight on ±925 pN nm, using the smaller code on ties.
- `contacts/search` contains a row for each of 4,096 positions. Use every `256 // per_pitch` row beginning at zero. Select the digits at the listed teeth and interpret them as one base-four number, first digit most significant. Use that index in both lists to retrieve the signed error at each load.
- `changes/search` gives the minimizing assignments for a *known* positive share, comparing weighted sums of squared ticks. Endpoints are exact fractions `lo_n/lo_d` and `hi_n/hi_d`. Between them use `word`. At a boundary use `left_word` or `right_word` as appropriate.
- `candidates/search` gives all drawings with total squared error no greater than the all-zero gear. This is sufficient to optimize the worst ratio to that gear over any interval including 50%. For other intervals the list can omit the best choice. `roles/search` gives the reference and best distinct challengers for the three tested ranges, including the best unsuccessful challenger.

## Check the complete drawings

`settings/verification` gives the first row, length, spacing, angular stride and signed load order for each series in `signed`. Read angles in 1/1024 of one driver pitch. Distances use thousandths of an ångström. A negative residual means no separate root tolerance was recorded. Signed error ticks are in 0.001 pN nm. Codes −2,147,483,648 through −2,147,483,642 are stops. Keep missed readings separate when calculating RMS. Use wide integers when squaring or adding ticks.

`previous` retains two earlier 1,024-position checks. `interpolated` checks local contact against complete assemblies. `refined` gives six signed loads at 8,192 positions for seven drawings. `quarter` holds 4,096 fresh angles per drawing at the original and two shifted spacings, at ±925 pN nm. These groups share geometries. The archive contains the questions, answers and outcomes together. The rigid calculation holds the shafts fixed at each angle and cannot establish starting reliability, efficiency or flexible response.

New data © 2026 Nick Titterton, CC BY 4.0. Source parts by Tom Moore from [Diamond Machine Parts](https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3), `Diamondback Blocks/8T_gear.mmp` (SHA-256 `{{S8}}`) and `Diamondback Blocks/16T_gear_hex.mmp` (SHA-256 `{{H16}}`). We changed the interior and tooth profiles, added hydrogen, varied shaft placement and measured the responses. Keep the [original license](provenance/Diamond_Machine_Parts.LICENSE) and [attribution](provenance/catalog.json).
