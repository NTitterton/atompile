# Can a designer improve the same gear three times?

After changing one tooth, a second change affects a different gear. Give every designer three attempts on the same draft. After each trial, install the proposed drawing if and only if it passes more starts. Show the designer the currently installed cuts and the 128 outcomes on that drawing. Keep track of every submission, including edits that lost starts and were reversed.

## Change how the correction is trained

In [Neighbor Repairs](neighbor-repairs.md#why-did-the-trained-players-make-so-few-changes), a designer corrected a signed estimate of how many starts each edit would gain. The common shift in the 48 logits for a drawing left very little difference between some corrections. We saw this on the submissions, before inspecting their grades. The [new protocol](../configs/three-repairs.json) tests one change during training. The centering diagnostic on previously trained weights remains a separate comparison.

For each legal edit subtract its frozen GPT-OSS-120B logit from its adapted logit in float32. Convert the 48 differences to float64 and subtract their mean within the drawing. Apply the hyperbolic tangent. Add twice the estimated change from the nearest-pair fit. Now a common shift cancels out of the designer’s correction. Its gradient cancels too. Give the supervised reference policy the same treatment. Keep the tester unchanged.

Use the same 512 earlier training drawings, fold assignments, prompts, frozen layer outputs, optimizer, three seeds and update order as in [the original comparison](neighbor-repairs.md#a-new-panel-and-a-second-designer). Four epochs of supervision lead to two separate six-epoch continuations, one against a uniform tester and one in simultaneous self-play. Each tester challenges one of eight start conditions. Fit low-rank adapters to the four attention projections of the last block. Train on the original single-edit payoffs. We evaluate repeated use of that policy. There is no training on the outcome of the third move.

## Hold out entire paths

Draw 128 new gears. Reject an unbalanced gear or one with an unbalanced first edit. Exclude all previously considered patterns in both single-edit studies, the 6,656 earlier motion candidates and the [6,144 new search words](cut-order.md#which-drawings-did-the-rules-favor), including rotations. Apply the exclusion to the initial drawing, every possible first change, and any later edit considered for submission.

Require at least **seven different cuts** between every two starting patterns even after rotating the first relative to the second. Each policy can move at most three positions away from its initial drawing in three attempts. The two reachable neighborhoods cannot share a drawing, even after rotation.

## Give each policy three attempts

All policies see the same 16 positions with four cuts each. One action substitutes a different cut on one tooth without changing mass. Skip illegal proposals and words that the same policy has already tried on that draft. Break ties by tooth, then replacement digit. The ensemble of each fitted policy averages log probabilities across all three seeds. Compute the correction across all 48 single edits before masking unavailable actions.

| Policy | How it chooses the next change |
| --- | --- |
| Local pairs | Recompute the fitted geometric scores from the current drawing. |
| Fixed order | Keep the initial ranking of substitutions. Skip a tooth once it has been changed on the installed gear. |
| Table | Recompute the earlier training table for the current drawing. |
| Random | Draw an independent order for each draft and attempt. |
| Original | Combine the earlier nearest-pair estimate and three uncentered self-play designers. |
| Recenter | Use the same trained designers and subtract the row mean only during inference. |
| Supervised | Use the new training rule and stop at the supervised weights. |
| Uniform tester | Use the new training rule against a fixed uniform opponent. |
| Centered self-play | Use the new training rule through both stages, ending against a learned opponent. |

On rejection, the same current drawing gets its next untried move. A policy never receives another policy’s measurements. The simulator can reuse an identical trial across policies. Each still pays one attempt. If a policy has no untried legal repair, retain the current grade. Fix the parent list before measuring it, and commit every round’s proposals before launching any new drawings for that round.

## What decides the comparison?

**Primary outcome.** Compare the gain in passing starts after three attempts for centered self-play minus original self-play. Run the 20 fs launch screen at 925 pN nm. Report the paired difference averaged over all 128 drafts, resampling whole drafts together as in [Neighbor Repairs](neighbor-repairs.md#a-new-panel-and-a-second-designer). Keep every draft regardless of how many edits worked. The controls include whether recomputing the geometric estimate helps over simply trying the initial ranking in order.

**Recheck the submitted paths.** Recalculate each visited drawing using the full grid and rebuilt inertia at 5 fs and 1.25 fs. Count only starts passing both. Keep the installed drawings selected in the original run. Compare each of them with its original parent. Also check which individual accept or reject decisions the finer estimates disagree with. On the first draft only, repeat the complete paths for local pairs, original and centered self-play with direct contact integration. No rotation, draft or edit is selected after seeing the results.

All outcomes describe the same simulated 8-tooth driver, 16-tooth follower and fixed installation. They leave open whether the rule transfers to new hardware, works with bending teeth or permits long operation.

## Fit the centered adapters

Use the [training environment](../AGENTS.md#checks) and the [original launch cache](launch-repair.md#train-and-independently-replay-the-losses). Use a fresh output directory in `RUNS`. Set `CK` to the parent of the local checkpoint and `PREFIX` to the same activation directory used in the earlier comparison. Check the Git revision first. The loader verifies source and input digests.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
series_digest() { python -c 'from pathlib import Path; import sys; from atompile.fetch import digest; print(digest(Path(sys.argv[1])))' "$1"; }
fit=scripts/workshop/centered_fit.py
tokens=$(series_digest reports/launch-tokens.json)
centered_fit() { python "$fit" "$@" --tokens "$tokens" --output "$RUNS/models" --checkpoints "$CK"; }
centered_fit --fit --cache "$PREFIX"
centered_fit --verify
```

Use `--record` before `--verify` when the training report is absent. The [CPU audit](../src/nanollm/workshop/centered_loss.py) verifies frozen predictions, training examples, batch order and cached inputs against the earlier uncentered run. It also reconstructs the supervised and game losses independently. The [tests](../tests/test_centered_fit.py) compare the two update loops directly and verify the gradient of the centered correction.
