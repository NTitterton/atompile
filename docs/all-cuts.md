# Do any of the other cuts work?

[Four Cuts](four-cuts.md) asked seven methods to nominate one drawing at each of four masses. The methods chose **11 different wheels**. That comparison tests the first choice. It cannot tell us whether a better cut exists elsewhere in the same set.

This [follow-up](../configs/all-cuts.json) covers all **207 balanced combinations** of the 20 original paths on Move 42. The first question is how many of the **83 four-cut wheels** pass all eight signed loads and releases under **122,000 Da**. The other 124 balanced combinations cost more. Those help us measure how much the budget matters.

## What a second try buys

Use exactly the [frozen logits](../reports/four-cuts-choices.json) and the [same spring solutions](../reports/four-cuts-list.json). Order each group by each method’s original score, breaking ties by the ordered path numbers. Do this separately for all nine trained seeds as well. Check that the first drawing of every list agrees with the earlier choice. Freeze all orderings before testing the 196 other drawings.

Read down each list without changing it after a measurement. Give each method a budget of 1, 2, 4, 8, 16 or 32 distinct wheels, stopping at the size of the group. Also report the complete list. Record the best number of signed passes reached so far. Our model comparison is the **self-play ensemble minus its prior at a budget of four** in the four-cut group. Both share a first choice. Can the learned correction help on the next three?

For each budget compute what uniform sampling of distinct drawings would earn. If `m` of `n` drawings pass fewer than `s` tests, the probability that the best of `k` drawings also passes fewer than `s` is `choose(m, k) / choose(n, k)`. Subtract from one for each threshold from one to eight. The sum is the expected best signed count. The last probability is the chance of at least one full pass.

## What constitutes a solution?

Use the same 1,070 pN nm [force test](trim-service.md#two-different-tests) as Four Cuts. Reuse its 11 measured records after verifying the earlier report. First reproduce one of the four-cut wheels with the same input and compare each state. Then measure all 196 other eligible drawings and repeat in reverse load order. Each wheel gets an unloaded reference, two signs on four opposing sector pairs and release after each load. A missing or unresolved required state cannot earn a pass. Compare the state digests as well as the scores.

Report every full success, the lightest successful mass if one exists and all ties for the largest signed count at each mass. Among fully resolved wheels report the best worst-case distance to the two twist limits, in millidegrees. A positive margin alone cannot qualify a wheel. A valid load still needs to meet the other conditions and return after unloading.

This is a finite search over interior changes to one parent. Removing just the specified chains leaves the exterior, driver and tooth profiles unchanged. Static compliance does not establish motion. The same 11 wheels contribute to both reports and the same host repeats the force calculations. Count each wheel only once.
