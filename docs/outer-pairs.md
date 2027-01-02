# Can GPT-OSS make better use of the surrounding teeth?

On the first [480 drawings](brake-players.md#did-the-players-improve-on-new-wheels), a rule counting adjacent triples beat the self-play ensemble. We [exchanged answers between drawings](matched-cuts.md) with holes in the same positions. Both methods changed their answer just as often, but the local rule lost more when deprived of the correct assignment. This raises a question about which parts of the geometry the model uses. The original score could also be sensitive to how the gears were simulated.

## When to run this test

First, take the [same choices to both finer grids](fine-cuts.md). Let D be the original difference in mean credit between self-play and supervision on those 480 drawings. Let F be the difference using joint fine credit. Run the new training only if **F > 0 and |F − D| < D**. Use the integer sums before rounding. If this fails, report the result and pause this comparison to investigate the dynamics. This condition concerns the original models. It does not select any of the new proposals.

## What the player sees

Changing one tooth affects three overlapping triples. For a cut at position X they run from X−2 to X, from X−1 to X+1 and from X to X+2. Seeing the middle triple alone leaves two of those five digits implicit. The complete rim appears at the start of the question.

Show a completed triple at X followed by the pair at X−2 and X+2, then do the same at Y. Wrap at the ends. Fill **both** holes before reading any digits, including cases where the neighborhoods overlap. For example, when the five consecutive cuts are `30123` the middle triple is `012` and the outer pair is `33`. The visible marker contains `01233`. The masked marker contains `01299`. Nine is outside the alphabet of legal cuts. The marker also identifies the action, the inspector’s opening and its original incomplete triple.

Give both groups the same 168-token introduction and 16 markers of 13 tokens each. Use eight padding positions. Both players can read the same original rim and receive identical training feedback. The change makes existing information explicit and changes the digits the tokenizer sees. A positive result by itself would tell us little about the mechanism inside the model.

## Matched training

Follow the [registered procedure](../configs/outer-pairs.json) and [Brake Players](brake-players.md). Fit each presentation separately on the original 1,920 practice games at 20 fs. For each of three seeds, fit both roles for six supervised epochs. Branch for four epochs with a fixed opponent and four with live self-play. Hold initialization, order, batches, optimizer and losses fixed across presentations. This gives 5,040 paired updates and 80,640 presentations per role in each group. The final attention adapters have 331,776 trainable parameters each.

## Compare on new drawings

Use the [Reward Steps](reward-steps.md) test of four new drawings at each of 120 pairs of positions. Average the three seeds’ action probabilities at each stage as in Brake Players. Record the scores in both evaluation orders. Publish all six sets of decisions and the independent Reward Steps answers **before simulating any of those test wheels**. Share a measurement only for an identical oriented gear under the same launch conditions. Repeat new measurements in reverse order and check the repeating wheel in both traversals.

The primary comparison is **visible self-play minus masked self-play**. Give each drawing the mean work credit over all 128 starts. Require the same start to pass all five loads at both 5 and 1.25 fs. Keep failures at zero and average the two integer credits for each pass. The denominator of the pooled difference is 122,880,000,000.

For each of 20,000 draws with NumPy `default_rng(270102401)`, take four paired samples with replacement within each site pair in lexicographic order. Require both a positive mean and a positive lower endpoint at one-based rank 500. Report the interval through rank 19,501. Compare with supervision, fixed opponents, the original self-play model, the local rule and `00` as secondary checks. The uncertainty describes sensitivity to the particular drawings under this mounting and set of loads. Keep the [reward experiment](reward-steps.md#decision-rule) separate.

## Recreate the prompts

Use the [training environment](../AGENTS.md#checks) with the original tokenizer. Set `QUESTIONS` to the SHA-256 of `reports/reward-questions.json`. Make the input record in a checkout without it, or run `rebuild` alone with the published file present.

```sh
export PYTHONPATH=src
script=scripts/workshop/outer_pairs.py
for stage in tokens rebuild
do
    python "$script" "$stage" --questions "$QUESTIONS" --checkpoints "$CHECKPOINTS" || exit 1
done
```

The [encoder](../src/nanollm/workshop/outer_pairs.py) checks the entire prefix up to each answer and both possible next digits against the tokenizer. Each pair of views must differ at exactly 32 positions, one per displayed outer pair. The first two are zero-based positions 172 and 175. The 16 answer markers and all the padding positions have to match. The two passes reverse the order of views, splits and groups while keeping the membership of each group fixed.
