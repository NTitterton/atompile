# What if the model reads one edit at a time?

The [first Sectors designers](sectors.md#do-the-letters-change-the-design) often changed their minds when we rearranged the same six options. The self-play players picked F 782 times across 1,320 decisions. They never picked B or D. When the letters changed, only 206 of the original 1,320 physical choices survived. A model could learn the relative frequency of a letter or how to attend to its nearby words, then miss the best place to move material.

**Edit ranking** asks GPT-OSS-120B about each exchange separately. A shared scoring rule evaluates the six possibilities. A through F still identify edits in the simulator, but the model never sees an edit's letter. The question is whether that extra work improves the actual design.

## How to rate an edit

The [plain prompt](../src/atompile/edit_ranking.py) gives the total mass and original spring score followed by the ten numbers for a single option. For example, one training edit removes four carbons and fills four missing sites elsewhere. The two chains are centered near 316° and 109°. The estimated net gain is 2,701,918 ppm, a large figure on this especially flexible parent. The true sector responses remain hidden.

```text
Choose a carbon gear edit to raise stiffness by 2000 ppm around the rim. Tester seeks failure in sectors 0-7, 45 degrees each from +x counterclockwise.
Pair 114195 Da. Spring score x1000 7101.
Count, cut and fill centers (degrees, radius and z in 0.1 A), estimated loss, gain, net in ppm:
4 316 290 25 109 203 -6 946 2702864 2701918
Designer A favor B skip. Tester 0-7.
```

- Use the next-token logit for A minus the one for B as the designer's score. Choose the largest score over the six separate requests. Train over the six choices together with a softmax.
- For a tester, average the eight digit logits across the six questions. Subtract the corresponding frozen-model mean before choosing a sector. The two players act simultaneously.
- A second version, **ranked**, adds just one sentence, here `Others with greater gain 1, greater net 1.` Both counts are computed from the original displayed estimates. No new physics is available.
- Always put the six numerical tuples in lexicographic order before batching. Ties in predicted score go to the first such tuple. Map the winner back to the physical edit. Check the mapping under every one of the 720 permutations of the input.

With unique displayed tuples, the player receives the same six questions in the same order under every relabelling. Order invariance follows from construction. It says nothing by itself about the quality of the resulting gear.

## Which bodies can the players see?

Both versions train on the same 996 ellipse designs as Sectors. We checked the tokenizer on the training prompts. Each version had 5,976 distinct questions. Plain took 1,102,877 tokens and ranked took 1,174,589. For comparison, the six options together took 338,945 tokens per training pass in Sectors. Each approach can reuse frozen activations below the last block.

The new evaluation starts with the [continued search for lighter pairs](lighter-gears.md). Its scored proposals covered 351 distinct bodies. Our count found 335 candidates after excluding the two earlier Sectors splits, twelve nominees and their exact masses. Take the first occurrence of each shape. The assignments are uneven because the two searches often started from the same gear and sometimes proposed identical cuts.

| Starting seed | Once | Refresh |
| --- | ---: | ---: |
| 240317 | 20 | 82 |
| 240318 | 195 | 30 |
| 240319 | 7 | 1 |

Generate [the same kind of menu](sectors.md#what-can-the-model-change) with six new material exchanges. Exclude complete exchanges from either Sectors split, in either direction. No child can be a scored lighter design or a parent or child in Sectors. Record missing or ambiguous menus separately before fitting. Many sites and longer search histories still overlap. This is a transfer check within one H16 family.

## Which comparisons matter?

The [plan](../configs/edit-ranking.json) fixes the primary contrast as **plain self-play minus the original Sectors self-play**, using the same new menus. Average over matched training seeds first, then give each drawing equal weight. Use the original score, half for all eight sectors passing and half for the fraction passing, at the 0.2% threshold. Show each search history and training seed separately.

Compare supervision, training against a uniform opponent and self-play under both views. Use all three seeds, the original LoRA and learning schedule and a fresh copy of the same base parameters for each training run. Both new versions cost six separate requests per menu. The original players see the six offers in one question. Several changes go together here, including the amount of text processed. Any gain cannot be attributed to the removal of letters alone.

Keep all controls. The most important are the [original ridge regression](sectors.md#what-worked-on-the-new-gear-bodies), the largest estimated net gain and a second regression that also sees the two counts. Test the selected edits under shifted sector boundaries and other thresholds. Report weakening of any sector and all-eight pass rates alongside the average score. Publish the decisions and fitted parameters' digests before measuring any new sector response.

## What was fixed before fitting?

[All 335 parents](../reports/ranking-menus.json) yielded six unambiguous options each. We built the [full menus](../reports/ranking-menus.json.gz) twice. Each of the 2,010 offered edits gives a distinct final drawing. They use 1,244 distinct exchanges of material if we ignore the rest of the body and count a swap in either direction just once. That overlap is one reason to compare paired outcomes within each search history.

The generator excluded 10,396 previous drawings and 5,977 previous exchanges. For every retained offer we checked the proposed carbon sites and reconstructed the parent spring score from the full drawing. Reindexing the displayed tuples restored the expected six physical actions for all 241,200 possible menu orders across this panel. These are checks on the inputs. We have yet to compare stiffness after making the edits.

To verify the archive against a fresh set of proposals, run `python scripts/workshop/ranking_menus.py --verify`. Use `--check` for the shorter inventory and source checks.
