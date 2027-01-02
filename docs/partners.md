# Should a cut depend on the opening printed beside it?

A marker such as ` 01:001/010@01:450=` is two offers on one line. A designer can take cut `01`. An inspector can test opening 1. The two players act independently. The person who takes the cut has no obligation to try that opening. But the designer's score for the cut is read **after both offers**.

[Compact Cuts](compact-cuts.md) asks if moving the whole line changes the result. Here we change one half of the line. We want to know how often the choice changes and whether giving each cut every possible partner improves the resulting gear.

## Pair every cut with every opening

We specified this [conditional comparison](../configs/partners.json) before the 480-drawing compact readout. Proceed only if reversing intact offers leaves both aligned hidden-state digests and all 291,840 pairs of digit scores unchanged. Keep those adapters and the compact calculation. There is no further training.

For each drawing keep the shuffled openings fixed. Label the slots 0 through 15. For assignment `a` put the cut from slot `j XOR a` in slot `j`. For example, at slot 2 the first four assignments use cuts from slots 2, 3, 0 and 1. Each opening gets every cut once. Across sixteen lists of sixteen options that covers **all 256 pairings**.

* Assignment 0 is the original shuffle. Assignment 15 reverses just the cuts. Recover both from the compact comparison.
* Score the fourteen remaining lists twice on the same Spark with GPT-OSS-120B and the same 18 adapters. Check both digits of every score and the frozen features. Reversing the order of the batches and the order of the players must reproduce them.
* Keep a vote from each list. For each player, count how often two distinct lists for the same drawing yield different physical choices. There are 120 unordered comparisons per drawing. Those comparisons reuse the same choices.

## Give the model more than one look

Follow the [original probability rule](brake-players.md#what-does-the-model-see) for each list. Correct each adapter against the frozen scores on that list, average the three seeds, then round to units of 10⁻¹². For a single list keep the first displayed maximum, as before.

To pool several lists, line up the **physical** answers and add the rounded probabilities. Pick the first physical maximum and count ties. For two looks, pool assignments 0 and 1, then 2 and 3, and so on. For four and eight, use the same procedure with successively larger groups. With sixteen looks there is only one pooled decision.

The primary comparison is the self-play designer at sixteen looks against the mean performance of the sixteen individual choices. Use mean work credit at 20 fs on the [existing 480 drawings](shuffled-cuts.md). Every failed start still earns zero. Compare the two methods on each drawing. For a sensitivity interval take 20,000 paired resamples of four drawings within each of 120 pairs of sites. Require a positive mean and positive lower endpoint. We will also measure the inspector against one common design per drawing, the sixteen-look self-play answer.

**The pooled method costs sixteen times as many prompts.** It may be worthwhile for selecting a gear before expensive direct tests. This test cannot establish improved training, performance on new gears or robustness at shorter steps. The sixteen assignments are balanced over individual pairs. They cover only a tiny fraction of all complete lists.
