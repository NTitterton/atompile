# Can GPT-OSS pick one machine for both drives?

The [gear repair model](motor-league.md#get-the-released-motor-adapter) can name 44 tooth shapes per rotor. The [two-drive search](two-drives.md#how-much-can-the-teeth-change) has 187. To give GPT-OSS access to the additional shapes, offer a menu of complete machines. Have it read each machine with the same installation tolerances and choose one to keep for both motors.

This is a separate experiment from the [nine fixed hardware roles](two-drives.md#selection-and-the-final-test). It reuses their measurements. It asks whether the model can choose a machine for a particular set of operating conditions. The [plan](../configs/drive-selector.json), [published before fitting](https://github.com/NTitterton/atompile/commit/ef2633b3fe3102b42c73d2b3ce7a953ce641a125), fixes the training steps and comparison before the validation winners are known.

## How the selector learns

Start from the [original GPT-OSS-120B model](../configs/models.json) with MXFP4 expert weights. Fit rank-16 LoRA updates to the query, key, value and output projections of the final attention layer. The other 35 blocks and the language output weights stay fixed.

Score one machine at a time. Each prompt gives its removed rows, mounting and the list of proposed installations. The model answers a binary question about a random trial. Half the time the trial requires passing all eight starts. Otherwise it requires passing one randomly selected start. The probability of success under uniform sampling is the [joint score](two-drives.md#what-counts-as-a-win). Rank the options by the difference between their next-token logits for Yes and No. The model learns a relative preference. The logit difference has no calibration as a probability.

1. **Supervise on the measured choices.** Take the [matched cuts and mounting adjustments](two-drives.md#turn-the-search-into-training-examples) from training. Over three passes, teach the designer to choose the machine with the highest mean joint score. Share target weight equally between tied winners. Leave out questions where every choice ties.
2. **Play against two kinds of tester.** Fork the supervised weights. In one run give every installation equal weight. In the other, start each tester at uniform and train it to put more weight on installations where the designer is weak. Both runs make five passes over the same training menus with fresh optimizer states.
3. **Use all the measured outcomes.** The game has at most six machines and eight installations per menu. Sum over every pair of moves to compute the policy gradient. Use the same penalty for moving away from the supervised policy. The tester and designer each update against the other player's current distribution. This trains against the [simultaneous game](two-drives.md#play-against-an-installation-tester) using the stored physics results. A repeat of a measurement in a gradient does not count as a new simulation.

## What would count as progress?

Offer the winners of New, Catalog, Mount, Model, Known and Opening. If two winners are physically identical, include the machine once. Give all options the same four installations and require **one choice before any measured outcomes**. Use the 192 test installations in their original order, making 48 groups. Fix all answers before scoring. Keep those choices on the shorter-step and longer-duration repeats.

The primary result is the change in mean joint score from supervision to self-play. Resample whole groups in 8,192 paired draws and report the middle 90%. Also compare the original base, the designer trained against a uniform tester, an equal random choice and the machine with the highest validation score. The best choice on each group in hindsight sets an upper bound for this menu.

**Did the conditions matter?** A selector could do well by picking one strong machine every time. Keep the machines each policy used, with repetitions, and compute its expected score after randomly reassigning them across the groups. A fixed choice has exactly zero advantage in this check.

The policies can encounter familiar hardware. The new installation errors and operating conditions are held out. The results cover one training run on one rigid gear family. This test does not measure the ability to propose an unseen cut or predict how a physical gear deforms.

## What enters the language model?

The [input builder](../src/nanollm/workshop/drive_selection.py) converts the two masks to row names. It writes shaft spacing and axial displacement in Å to six decimals. Each installation has a starting tooth, errors in those two positions, target pitch period, load and contact scale. Those five continuous values appear in the prompt to five, five, four, three and six decimals respectively. Simulation uses the original coordinates at full precision. Names of searches, earlier scores, whether the machine is the current one and alternative machines are absent.

The [trainer](../src/nanollm/workshop/drive_fit.py) scores every machine in a menu with the same parameters. Softmax over their Yes minus No scores gives the designer's probabilities. Give each training menu an initially uniform tester. If the current designer expects score $u_j$ at installation $j$, multiply that tester's weight for $j$ by $\exp(-2u_j)$ and renormalize. The control keeps those weights fixed. With either tester, subtract 0.025 times the KL divergence from the supervised designer from the expected score. Each optimizer step averages over up to eight menus. The two branches get the same order of questions and the same starting adapter.

We use the final prompt position as the only query into the last attention block, with keys and values from every position. Only that position needs the final mixture of experts. Trainable weights are the 331,776 entries in the four pairs of LoRA factors. The readout projects onto the fixed Yes and No vocabulary rows in FP32. A [second calculation](../src/nanollm/workshop/drive_metrics.py) checks the deployment choices using every query position in the last block. It shares the first 35 blocks. The shorter computation determines the committed choices even on a disagreement. Both paths use BF16 activations, so different matrix shapes can change close rankings.

## Reproduce the fit

Use a [GPU training checkout](training.md#execution) with the pinned tokenizer and model shards. A completed local [search through round3](two-drives.md#reproduce-the-search) supplies the training menus. Verification reconstructs the inputs, counterfactual scores, supervised objectives, updates of the tester and expected rewards from the stored logits. It does not reproduce the gradients without another fit. Run a fresh fit in a separate checkout with its own output reports.

```sh
python scripts/workshop/selector.py prepare
python scripts/workshop/selector.py prepare --verify
python scripts/workshop/selector.py fit
python scripts/workshop/selector.py fit --verify
```

The GPU job streams the frozen model and retains the input to block 35 in host memory. It limits the CUDA allocator to 3,840 MiB and checks for 6 GB of available host memory throughout. With a shared inference service on port 8000, add `--guard-service` on `fit` and `predict` to pause during requests. Set a disk reserve with `--reserve-gb`. The research run uses 750 decimal GB. An interrupted GPU pass needs to reconstruct its in-memory states.

After publishing the [hardware selection](two-drives.md#selection-and-the-final-test), set `CHOICES` to its SHA-256. Prepare all 48 queries before inference. Predictions contain no test scores from the simulator. The last command checks the deployment file against the recorded outputs.

```sh
python scripts/workshop/selector.py requests --selection "$CHOICES"
python scripts/workshop/selector.py predict --selection "$CHOICES"
python scripts/workshop/selector.py commit --selection "$CHOICES"
python scripts/workshop/selector.py commit --selection "$CHOICES" --verify
```

Publish the deployment file. After the mechanical study has finished, set `ANSWERS` to the SHA-256 of that file and use both commitments to score the decisions.

```sh
python scripts/workshop/selector.py measure --selection "$CHOICES" --choices "$ANSWERS"
python scripts/workshop/selector.py measure --selection "$CHOICES" --choices "$ANSWERS" --verify
```
