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

## Check the prompts and the scores

Use the [compact inference setup](compact-cuts.md#reproduce-the-inference-comparison) and the same checkpoint and player directories. The [encoder](../src/nanollm/workshop/partner_choices.py) separately checks every prefix, both possible next digits and each marker as the first option. A second path moves only the three fields specifying the cut and its neighborhoods in the original shuffled tokens. Reconstruct the lists from the text in both directions. The two endpoints of the assignment schedule must reproduce the existing token records exactly.

```sh
export PYTHONPATH=src
tool=scripts/workshop/partner_choices.py
python "$tool" rebuild --checkpoints "$CHECKPOINTS"
```

For a fresh run, use `tokens` before `rebuild` in a checkout with no pairing receipt. The token check can run before the compact readout. The [choice reader](../src/atompile/partner_choices.py) requires the complete, successful reversal check before starting inference.

The four new groups hold assignments 1–4, 5–8, 9–12 and 13–14. Each prompt contains 16 offers. Reuse the same 240-drawing halves, microbatches of four and final batches of sixteen. Use an unused directory for `NEW`. A new recording needs `record` before `verify` with unused report paths.

```sh
inputs=$(sha256sum reports/partner-inputs.json | cut -d' ' -f1)
ref=$(sha256sum reports/compact-choices.json | cut -d' ' -f1)
read_partners() {
    python "$tool" "$@" --inputs "$inputs" --reference "$ref" \
        --checkpoints "$CHECKPOINTS" --models "$PLAYERS" --output "$NEW"
}
read_partners preflight || exit 1
for n in 0 1 2 3
do
    read_partners predict --band "$n" || exit 1
done
for n in 3 2 1 0
do
    read_partners repeat --band "$n" || exit 1
done
read_partners verify
```

After recording, `python scripts/workshop/partner_choices.py check --sha256 "$DECISIONS"` checks the two traversals, the previous two assignments, and the pooled answers on a CPU. Use the SHA-256 of `reports/partner-choices.json` as `DECISIONS`.

## Compare work at each budget

The [scorer](../src/atompile/partner_scores.py) reuses the complete 16 by 16 game for each drawing and verifies the two previously measured lists. Use the published decisions and Compact Cuts score digests. For a fresh measurement with no existing report run `record` before `verify`.

```sh
export PYTHONPATH=src
python scripts/workshop/partner_scores.py verify \
    --picks "$(sha256sum reports/partner-choices.json | cut -d' ' -f1)" \
    --reference "$(sha256sum reports/compact-scores.json | cut -d' ' -f1)"
```

At each budget we average work and passing starts across its non-overlapping groups of lists. A passing start clears every brake. Report the number of looks per decision separately from the number of starts. The inspector score is the gap between the best cut at its chosen opening and the work of the sixteen-look self-play design at that opening. Larger gaps expose larger mistakes. Holding that one design fixed lets different inspectors challenge the same target.

The primary difference is sixteen times the pooled credit minus the sum of the sixteen individual credits, divided by sixteen. All intermediate sums use integer units. The paired interval uses ranks 500 and 19,501, counting from one. Its randomness comes from resampling the drawings, with all sixteen assignments and both sets of decisions attached.

## Do the lists cover every pair?

The [token receipt](../reports/partner-inputs.json) contains 32 different input groups. Both tokenization passes agreed on 7,680 contexts and 2,887,680 non-padding tokens. We also reconstructed the schedule by scattering cuts from each original slot into its partner slot. Each of the 480 drawings covered all 256 distinct pairings once. The two endpoint assignments matched the original prompts in both halves.

This establishes the inputs. Inference remains conditional on the full compact reversal test.
