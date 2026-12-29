# Can a model combine useful edits?

Give the designer a complete gear. Let it try each of three alternative cuts on each tooth while keeping the other fifteen fixed. There are **49 drawings** including the draft. Which sixteen cuts should it use together? The best edit on one tooth might depend on which cut it has to work next to.

This follows [Whole Pattern](whole-pattern.md), where a model had to draw all sixteen teeth from the operating conditions alone. The cost, balance check and equal-mass parts stay fixed. Here the model and the simple rules both have access to measurements before committing.

## What can the players see?

Start with the balanced drawing that minimized the total training cost for the request’s register. One measurement gives eight costs for one drawing. Hold the indicated output torque fixed through a turn. At each angle, square the difference between the input torque and half the signed load. Average over angles. Cap large errors and retain failed poses under the [original rules](whole-pattern.md#what-can-change). The shape’s balance penalty is separate and known from its sixteen digits.

The [49 observations](../src/atompile/tooth_combinations.py) give each tooth a list of four possible cuts in ascending order of average cost under the eight loads. The draft supplies the unchanged option. Ties prefer the lower digit. The prompt summarizes that list. For example, `301/024` means that cut 3 was best, followed by 0, 1 and the remaining cut 2. The last three digits encode how far the other options fell behind the best. A bin is the integer part of log₂(1 + gap), capped at 9, with the gap in (pN nm)². The prompt also gives the best cut at each tooth under its worst load and the eight draft costs, rounded down and capped at 999,999.

| Version | What answer 0 means for `301/024` | What answer 3 means |
| --- | --- | --- |
| Physical index | Cut 0, second by mean cost | Cut 3, first by mean cost |
| Ranked | First by mean cost, cut 3 | Fourth by mean cost, cut 2 |

Both versions aim to produce the best physical drawing. Put every logit into physical order before computing the teaching loss, reward or final action. Each tester still chooses one of eight loads. Supervise the same GPT-OSS-120B adapter for four epochs, then fork its weights. Train for six epochs against a uniform opponent or six with a second learning player. Keep the [exact reward expectation](whole-pattern.md#how-can-we-train-against-that-many-machines), three seeds, optimizer and final checkpoints.

## How much do combinations matter?

One angular measurement can depend on up to four consecutive teeth, including across the seam between teeth 15 and 0. If no two edits share any four-tooth window, each angle changes at most once. Adding up the individual changes must give the exact cost before the balance check. There are 173 such subsets of the sixteen positions, including the empty set. We check that identity at each installation.

Compare seven controls on the same observations.

| Control | How to choose the cuts |
| --- | --- |
| Draft | Keep all sixteen. |
| Single | Take the best measured drawing by mean cost. |
| Separate | Consider the 173 separated subsets of the best individual changes. Take the one with least mean cost. |
| Independent | At every tooth take the best individual cut by mean cost. |
| Greedy | Start with Independent. Predict each load cost by adding measured changes. Make the single change with the lowest predicted worst cost, breaking ties by mean cost and then word. Stop after 16 changes or at a fixed point. |
| Nearest | Copy the training target with the same register and smallest scaled distance in spacing, axial offset and lower torque. |
| Corrected | Borrow the nearest training request’s complete cost table. Replace its single-edit effects with those measured at this installation and solve for the balanced pattern with smallest predicted mean cost. |

The corrected control keeps the interactions from an earlier installation. For each single change, subtract the training change in cost from the new one. Add this difference to the training score whenever that cut is present. Use costs per angle so both phase counts carry the same weight. A constant difference in the drafts does not affect the choice. This rule can predict combinations that the designer hasn’t tried.

## What is held out?

Use the 1,024 original training requests. The in-sample experiment uses all of them when fixing the eight starting drawings. Repeat the controls while leaving out one entire displacement pair at a time, including all eight registers and the neighboring load bands. The initial single-edit check helped motivate this study. Treat the training figures as exploratory.

The [new ledger](../reports/combination-inputs.json) uses four further pairs of mounting errors, all eight registers and 15 load bands per placement. The first band begins at 713 pN nm. Each band includes four magnitudes separated by 25 pN nm and both directions. No signed test load or pair of displacements appears in either split of Whole Pattern. Use both angular grids together for 512 samples per turn. The four displacements are a small sample within the same gear family.

**The primary comparison** subtracts the Independent control’s worst-load cost from the ranked self-play policy’s worst-load cost for each request. Average over all 480 requests and all three seeds. Lower is better. Report both encodings, each seed and displacement, the other controls, failures and mean cost as well. Score every submission. An answer with an unacceptable center shift keeps the original penalty.

The [protocol](../configs/tooth-combinations.json) separates the stages. Freeze both fitted models before revealing any test observations. Commit the new force-table digests, the 49 observations and control proposals. Keep the remaining costs out of the prediction process. Publish both sets of repeated proposals before full grading. Only then solve for the balanced minimum mean-cost drawing on each test table. A static torque error is one aspect of the design. Tests of efficiency during motion and compliance under load remain separate.

## Check the setup

Use the [Whole Pattern training tables](whole-pattern.md#how-do-we-know-the-torque-tables-agree) and the fixed drawing archive. In a checkout with the reports, verify the requests and rebuild the training inputs and leave-one-displacement-out controls in reverse elimination order.

```sh
python scripts/workshop/combination_controls.py plan --verify
python scripts/workshop/combination_controls.py train --verify \
  --plan 0447b807536f27e7ba96630f2225309509a7001512a5b1314fca05fde5093491 \
  --root runs/whole-pattern
```

Use `--record` for a new experiment in a directory without its outputs. Keep test measurements separate.
