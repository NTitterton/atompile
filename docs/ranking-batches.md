# Can the other five requests affect the answer?

A [rating for a gear edit](edit-ranking.md) comes from a separate GPT-OSS-120B prompt. The six prompts always run in a fixed order and share a batch. When we found identical prompts in different menus, we sometimes got different ratings. [Trying a common answer](edit-ranking.md#did-repeated-questions-affect-the-result) for each of these prompts preserved the self-play scores. Other choices might still depend on batching.

This diagnostic follows the published results. Keep all earlier weights, predictions and grades. Use the same Spark and software. Check the three parents containing a duplicate, then take 29 parents at regular intervals across the 332 left. The sample includes both endpoints. The [scoring code](../src/atompile/ranking_batches.py) specifies each index.

## Which computation changes?

Fix every token and its position. Right pad each request to 208 tokens. There are 32 menus, 192 questions and 13 players per presentation, including the unadapted model. Test both presentations, plain and with counts.

Run the 35 frozen blocks three ways.

1. **Menu** keeps the six questions in their original batch, in order by their numerical entries.
2. **One** issues a separate call for each of the 192 rows.
3. **Mixed** keeps the same batch size and position within a batch. Shift column `j` of the input down by `j` menus, wrapping at the end. Each row now shares the computation with five different parents. Undo the permutation on the hidden states.

For each of those three sets of hidden states, evaluate the last block in batches of six from one menu and also one row at a time. Compare with the recorded action from each player. In all cases, choose among six original edits and retain each tester’s original arithmetic for aggregating its six predictions. The entire original calculation must reproduce every active logit exactly. Identical questions evaluated alone must have identical hidden states and designer ratings. Repeat all six conditions in a second process.

A change between **mixed** and **menu** with the same final block setup would isolate sensitivity to grouping in the frozen calculation. A change when only the final block grouping differs would isolate the effect of evaluating the last layer and readout together. Neither comparison could distinguish specific rounding effects from other implementation differences. The two groups of terms describe how requests were scheduled on this host. They say nothing about model quality on a new population of gears.

## Reproduce

Use the [exported rankers](edit-ranking.md#what-will-a-model-release-contain) and their pinned base model. Supply the original archive hash and a fresh measurement location on a compatible checkout. The reports go under `reports/`. Use only `--check` on a CPU to recompute the comparisons from existing readings.

```sh
for step in record verify check
do
  python scripts/workshop/ranking_batches.py --folder "$PLAYERS" \
    --model-sha256 "$MODEL_SHA" --checkpoints "$CHECKPOINTS" --"$step"
done
```

The [measurement driver](../scripts/workshop/ranking_batches.py) checks the model bundle and original choices before comparing actions. Count changed decisions separately from changes to scores. Compare the new physical choices on the same original measurements. No new spring simulation enters this check.
