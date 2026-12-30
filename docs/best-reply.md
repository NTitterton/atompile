# Would a stronger opponent teach the model to make a better gear?

The [learned testers](load-incentives.md#did-anything-change-when-the-top-choice-stayed-the-same) used information from the prompt but favored one load throughout training. Their distributions left room for an opponent that knew all the trial results. We can give such an opponent to the designer **during training** and send the designer out alone.

Use the same [single additional measurement](pair-trial.md) on the same gear. Choose one of 432 pairs of nearby teeth to change. Across eight signed loads, keep the revised gear only if its worst squared torque error falls below the incumbent’s. The incumbent comes from 49 measurements and another 648 pairs whose effects can be added exactly. The model sees the original measurements and summaries of that calculation.

## Change one part of the game

Keep the supervised GPT-OSS-120B weights and the physical prior for each of three seeds and [two prompts](load-feedback.md). Restore the same starting state independently for each branch. Use six more epochs in the same order, at the same learning rate, with the same forward KL penalty of 0.025 to the supervised probabilities. Use all 1,024 training requests, including those with no improving move.

| Branch | How each proposed pair earns reward |
| --- | --- |
| Earlier uniform | Worst-load improvement plus the mean bonus across eight loads |
| Earlier self-play | Same improvement and a bonus selected by a learned tester |
| Best reply | Same improvement and a bonus selected by an exact regularized response to the current designer |
| Improvement alone | Worst-load improvement with no bonus |

The first two controls are already trained. For **Best reply**, find the [eight expected bonuses](load-incentives.md#what-is-the-strongest-reply) under the designer’s current distribution. On every request the tester weights are proportional to the exponential of the negative expected bonus divided by 7.5 in (pN nm)². Take the designer gradient holding that distribution fixed. Because the tester is at its regularized optimum, the resulting derivative is also the derivative of the minimized objective. The tester sees the whole distribution, never a sampled action. No additional model needs to predict its move.

The **improvement alone** control asks whether the entire bonus term is helping. Its adversary could choose the hardest load separately for each proposed edit. This removes the bonus on every action. The best reply above must use the same distribution for all actions on a request. The difference matters when two candidate edits have different worst loads.

## Test the frozen designers

The [protocol](../configs/best-reply.json) was fixed after the training-only diagnosis and before grading the [960 placement requests](load-feedback.md#which-cases-are-new). Use the original prompt for the primary comparison. Compare the final designer against the self-play designer that trained with the learned tester. Give both the same feedback and one physical trial. Compare the reduction in worst squared torque error after fallback. **Positive means Best reply saved more.**

Average paired differences over the three seeds and all cases, weighting every seed and request equally. Also report the change on the prompt that names the two hardest loads, the improvement-only branch, the uniform opponent, supervision and the additive rule. Keep each register and its 15 overlapping bands with the same displacement. Show each direction and both radii, then omit each direction with its two radii in turn. These are eight new offsets for the same family of stationary gears.

Use the prompt each designer saw in training. Commit the weights before generating the test prompts. Compare the raw scores from two passes in opposite order of prompt conditions and reproduce the earlier checkpoint and supervised logits. Commit the decisions for both studies before looking up paired outcomes. No held-out simulator scores go to either training opponent.
