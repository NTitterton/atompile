# Can GPT-OSS pick one machine for both drives?

The [gear repair model](motor-league.md#get-the-released-motor-adapter) can name 44 tooth shapes per rotor. The [two-drive search](two-drives.md#how-much-can-the-teeth-change) has 187. To give GPT-OSS access to the additional shapes, offer a menu of complete machines. Have it read each machine with the same installation tolerances and choose one to keep for both motors.

This is a separate experiment from the [nine fixed hardware roles](two-drives.md#selection-and-the-final-test). It reuses their measurements. It asks whether the model can choose a machine for a particular set of operating conditions. The [plan](../configs/drive-selector.json) fixes the training steps and comparison before the validation winners are known.

## How the selector learns

Start from the [original GPT-OSS-120B model](../configs/models.json) with MXFP4 expert weights. Fit rank-16 LoRA updates to the query, key, value and output projections of the final attention layer. The other 35 blocks and the language output weights stay fixed.

Score one machine at a time. Each prompt gives its removed rows, mounting and the list of proposed installations. The model answers a binary question about a random trial. Half the time the trial requires passing all eight starts. Otherwise it requires passing one randomly selected start. The probability of success under uniform sampling is the [joint score](two-drives.md#what-counts-as-a-win). Rank the options by the difference between their next-token logits for Yes and No. The model learns a relative preference. The logit difference has no calibration as a probability.

1. **Supervise on the measured choices.** Take the [matched cuts and mounting adjustments](two-drives.md#turn-the-search-into-training-examples) from training. Over three passes, teach the designer to choose the machine with the highest mean joint score. Share target weight equally between tied winners. Leave out questions where every choice ties.
2. **Play against two kinds of tester.** Fork the supervised weights. In one run sample installations uniformly. In the other, start each tester at uniform and train it to put more weight on installations where the designer is weak. Both runs make five passes over the same training menus with fresh optimizer states.
3. **Use all the measured outcomes.** The game has at most six machines and eight installations per menu. Sum over every pair of moves to compute the policy gradient. Use the same penalty for moving away from the supervised policy. The tester and designer each update against the other player's current distribution. This trains against the [simultaneous game](two-drives.md#play-against-an-installation-tester) using the stored physics results. A repeat of a measurement in a gradient does not count as a new simulation.

## What would count as progress?

Offer the winners of New, Catalog, Mount, Model, Known and Opening. If two winners are physically identical, include the machine once. Give all options the same four installations and require **one choice before any measured outcomes**. Use the 192 test installations in their original order, making 48 groups. Fix all answers before scoring. Keep those choices on the shorter-step and longer-duration repeats.

The primary result is the change in mean joint score from supervision to self-play. Resample whole groups in 8,192 paired draws and report the middle 90%. Also compare the original base, the designer trained against a uniform tester, an equal random choice and the machine with the highest validation score. The best choice on each group in hindsight sets an upper bound for this menu.

**Did the conditions matter?** A selector could do well by picking one strong machine every time. Keep the machines each policy used, with repetitions, and compute its expected score after randomly reassigning them across the groups. A fixed choice has exactly zero advantage in this check.

The policies can encounter familiar hardware. The new installation errors and operating conditions are held out. The results cover one training run on one rigid gear family. This test does not measure the ability to propose an unseen cut or predict how a physical gear deforms.
