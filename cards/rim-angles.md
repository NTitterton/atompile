# AtomPile Rim Angles

**Public practice, work in progress.** Does a gear that looks smooth on one angular grid stay smooth between the samples? The same contact calculation now covers the angles used for selection and the gaps between them. Try other patterns on a CPU, without loading model weights or running the force kernel.

[Score a new pattern](https://github.com/NTitterton/atompile/blob/main/docs/angle-transfer.md#try-a-different-set-of-angles) · [Compare two fixed gears](https://github.com/NTitterton/atompile/blob/main/docs/fixed-rim.md#which-change-reversed-the-result) · [See the five edits](https://github.com/NTitterton/atompile/blob/main/examples/assembly/five-teeth.png)

Allowing a separate profile at every tooth reduced mean squared torque error by **2.60%** across 480 requests on the design grid. It raised the error by **5.03%** over the seven other phases. Choosing on four phases instead reduced average error by just **0.071%** on the other four. The worst load still became more costly on 328 of 480 requests. These requests share installations and overlap in load.

In a separate comparison, the five edits to one fixed gear helped only on the original phase. With all 1,024 angles per turn, the repeated tooth won in every combination of loads and placements.

{{COUNTS}}

## Start with a question

```python
from datasets import load_dataset

questions = load_dataset("nicktitterton/atompile", "questions", split="test",
                         revision="rim-angles", streaming=True)
entry = next(iter(questions))
print(entry["id"], entry["site"], entry["loads"])
```

## Test any drawing on the first grid

- `questions/test` gives 15 overlapping bands per installation, each with eight signed torques in pN nm. The prompts record the original task. `choices/test` has 28 submissions per request. For each of eight phases, `scores` holds eight sums of squared error ticks, the count of missing poses and the count of clipped responses. The `objective` and `skipped` columns apply to the exact optima. Rows with grid `frozen` report submissions carried over without optimization.
- `settings/test` identifies each of 32 installations and eight angular phases. Distances are in thousandths of an ångström. Phase 4 is the original [Whole Pattern](https://huggingface.co/datasets/nicktitterton/atompile/tree/whole-pattern) test. Each of the 256 angles at phase `p` advances `(8*j+p)/128` driver tooth pitches from the starting pose for integer `j` from 0 through 255. All phases together sample 2,048 angles.
- Each `panels/test` row describes the teeth that can affect contact at one angle. Reshape `ticks` into 36 columns, one per signed load in `settings`. The row number within this reshaped array is the base-four number formed by the digits of the drawing on the listed teeth in order. Digit 0, 1, 2 or 3 uses cut 451, 707, 835 or 899. The digit at tooth 0 is the first character in the drawing.
- `rotors`, `edits` and `layouts` contain the geometry kit used by Whole Pattern, including additional controls. `excluded` indexes words beyond the balance limit as base-four integers. The published test scores charge a further 6,000² per angle and signed load for these words. Never select an excluded drawing when optimizing.

## Compare the same two gears on another grid

`mounts/fixed` and `pairs/fixed` describe a separate set of 128 installations. The 16-tooth follower repeats cut 0 or changes five teeth to cut 3. The 1,024 angles in `turn64` are in sixty-fourths of a driver pitch. Each of these rows gives signed errors for 74 loads. The first 64 installations and 38 loads reproduce the selection grid of [Fixed Rim](https://huggingface.co/datasets/nicktitterton/atompile/tree/fixed-rim) at angles divisible by four. The final 64 installations and 36 loads reproduce its test grid at odd angles.

For both grids, divide ordinary signed ticks by 1,000 for pN nm. Codes −2,147,483,648 through −2,147,483,642 denote missed poses, costed at 6,000². Otherwise clip to ±3,000 pN nm and square. Compute the mean over angles for each signed load before selecting a worst load.

These data come from rigid, stationary simulations. They cannot demonstrate continuous rotation, efficiency or flexibility. Keep whole installations together when splitting data. All evaluations are disclosed, with overlap across releases.

New data © 2026 Nick Titterton, CC BY 4.0. Source parts by Tom Moore from [Diamond Machine Parts](https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3), `Diamondback Blocks/8T_gear.mmp` (SHA-256 `{{S8}}`) and `Diamondback Blocks/16T_gear_hex.mmp` (SHA-256 `{{H16}}`). We changed the interior and tooth profiles, added hydrogen, varied shaft placement and measured the responses. Keep the [original license](provenance/Diamond_Machine_Parts.LICENSE) and [attribution](provenance/catalog.json).
