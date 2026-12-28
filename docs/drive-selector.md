# Can GPT-OSS pick one machine for both drives?

The [gear repair model](motor-league.md#get-the-released-motor-adapter) can name 44 tooth shapes per rotor. The [two-drive search](two-drives.md#how-much-can-the-teeth-change) has 187. To give GPT-OSS access to the additional shapes, offer a menu of complete machines. Have it read each machine with the same installation tolerances and choose one to keep for both motors.

This is a separate experiment from the [nine fixed hardware roles](two-drives.md#selection-and-the-final-test). It reuses their measurements. It asks whether the model can choose a machine for a particular set of operating conditions. The [plan](../configs/drive-selector.json), [published before fitting](https://github.com/NTitterton/atompile/commit/ef2633b3fe3102b42c73d2b3ce7a953ce641a125), fixes the training steps and comparison before the validation winners are known.

## How the selector learns

Start from the [original GPT-OSS-120B model](../configs/models.json) with MXFP4 expert weights. Fit rank-16 LoRA updates to the query, key, value and output projections of the final attention layer. The other 35 blocks and the language output weights stay fixed.

Score one machine at a time. Each prompt gives its removed rows, mounting and the list of proposed installations. The model answers a binary question about a random trial. Half the time the trial requires passing all eight starts. Otherwise it requires passing one randomly selected start. The probability of success under uniform sampling is the [joint score](two-drives.md#what-counts-as-a-win). Rank the options by the difference between their next-token logits for Yes and No. The model learns a relative preference. The logit difference has no calibration as a probability.

1. **Supervise on the measured choices.** Take the [matched cuts and mounting adjustments](two-drives.md#turn-the-search-into-training-examples) from training. Over three passes, teach the designer to choose the machine with the highest mean joint score. Share target weight equally between tied winners. Leave out questions where every choice ties.
2. **Play against two kinds of tester.** Fork the supervised weights. In one run give every installation equal weight. In the other, start each tester at uniform and train it to put more weight on installations where the designer is weak. Both runs make five passes over the same training menus with fresh optimizer states.
3. **Use all the measured outcomes.** The game has at most six machines and eight installations per menu. Sum over every pair of moves to compute the policy gradient. Use the same penalty for moving away from the supervised policy. The tester and designer each update against the other player's current distribution. This trains against the [simultaneous game](two-drives.md#play-against-an-installation-tester) using the stored physics results. A repeat of a measurement in a gradient does not count as a new simulation.

## Which measurements train the model?

The [mechanical search](two-drives.md#did-moving-the-shafts-help) generated **382 menus**. Each option in a menu gets its own question. There are 1,429 questions and 1,333 distinct machines. The same machine can return with a different set of installations.

| Training stage | Menus | Questions | Distinct machines | Distinct installations | Machine and installation pairs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Choose teeth | 286 | 853 | 853 | 4 | 3,412 |
| Adjust the mounting | 96 | 576 | 504 | 32 | 4,608 |
| Combined | 382 | 1,429 | 1,333 | 36 | 8,020 |

Each of the 8,020 pairs has eight measured starts, giving **64,160 starts** at a maximum timestep of 20 fs. Parent selection and the second check of the 24 leading designs per search contribute no direct training labels. Their results affect which machines appear later. All measurements used for learning share just **36 sets of operating conditions**.

Five menus have two choices, 281 have three and 96 have six. All 382 had at least two different mean scores. In 370 there was one best choice. In eleven there were two tied winners and in one there were three. The selector uses all 382 menus for supervision, including those where keeping the original option is best. The separate [repair exporter](two-drives.md#turn-the-search-into-training-examples) only emits a supervised repair when the current option can be improved.

**Where could a tester change the decision?** In 52 of the 286 tooth choices and 95 of the 96 mounting choices, no single machine tied or beat all its rivals on every installation. A designer that knew which installation the tester would pick could sometimes improve on a fixed choice. The simultaneous game hides that move. After preparing the inputs, recover these counts without loading a model.

```python
import json
from pathlib import Path

menus = json.loads(Path("runs/drive-selector/fit-menus.json").read_bytes())["menus"]
for width in (4, 8):
    group = [m for m in menus if len(m["sites"]) == width]
    machines = {c for m in group for c in m["codes"]}
    sites = {tuple(s) for m in group for s in m["sites"]}
    tradeoffs = 0
    for m in group:
        outcomes = m["units"]
        best_at_each_site = [max(col) for col in zip(*outcomes, strict=True)]
        tradeoffs += best_at_each_site not in outcomes
    print(width, len(group), len(machines), len(sites), tradeoffs)
```

## What changed on the training menus?

The [fit report](../reports/drive-selector-fit.json) covers the menus used in training. In this table each policy makes its highest-ranked choice. We evaluate that choice on **all** the installations in its menu with equal weight. Each menu counts once. Worst gives the mean of the lowest installation scores, one minimum per menu. A tie for the highest average counts as a best choice.

| Policy | Mean score | Worst | Best tooth choice / 286 | Best mounting / 96 | Best overall / 382 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Base GPT-OSS | 0.24564 | 0.12974 | 128 | 19 | 147 |
| Supervised | 0.34048 | 0.20697 | 256 | 27 | 283 |
| Uniform tester | 0.35189 | 0.21335 | 263 | 37 | 300 |
| Self-play | 0.34972 | 0.21302 | 262 | 34 | 296 |
| Keep the incoming design | 0.34784 | 0.21270 | 262 | 24 | 286 |

The best choice on every menu in hindsight would score 0.36537. A uniform random choice would score 0.22507. These are training comparisons. They cannot tell us how well the choices transfer.

**On tooth shapes, self-play nearly always chose the original teeth.** Even though the question omits which machine is current, self-play made the same choice as keeping the original teeth in 284 of 286 cases. One change helped and one hurt. Keeping the original teeth means using the proposed mounting for that menu. Some original designs already had cuts. The two trained game policies disagreed on just two tooth choices.

**On mounting, self-play changed the incoming design on 79 of 96 menus.** The changes improved the mean score on 42, tied on four and reduced it on 33. Self-play and the uniform-tester policy differed on 35 of those 96 menus. Here self-play had a lower average score (0.34847 vs 0.35319) and a slightly higher average of the worst installation scores (0.08854 vs 0.08529).

The tester learned to concentrate its probability. Across menus, the most likely installation started with 21.86% probability on average and ended with 46.51%. The two policy branches had identical first-pass rewards. By the fifth pass the training rewards were 0.3445 against the uniform tester and 0.2677 against the learning tester. Those numbers use different opponents. The table compares the final choices under the same distribution.

### Check whether the model kept the incoming machine

Once the [model archive](../RELEASE.md#download-the-follow-up-experiments) and the [training tables](two-drives.md#turn-the-search-into-training-examples) are available, use the code below in a checkout with the base reader. It prints the number of installations per menu, menus, times the incoming machine tied or won, changes by self-play, changes that helped and changes that hurt.

```python
from pathlib import Path
import json
from atompile import drive_choices as choices
from atompile.fetch import digest

model = Path("artifacts/experiments/drive-selector")
db, cfg, _ = choices.training("artifacts/tables/two-drives")
run = json.loads((model / "training.json").read_bytes())["run"]
assert digest(model / "fit-scores.json") == run["scores"]
scores = json.loads((model / "fit-scores.json").read_bytes())
records = sorted((row for _, row in choices.examples(db, cfg)),
                 key=lambda r: (len(r["installations"]), r["id"]))
assert len(records) == len(scores["league"]) == 382
for size in (4, 8):
    seen = kept_best = changed = won = lost = 0
    for row, logits in zip(records, scores["league"], strict=True):
        if len(row["installations"]) != size:
            continue
        codes = choices.ordered(row["starts"])
        totals = [sum(x[2] for x in row["starts"][c]) for c in codes]
        old = codes.index(row["hold"])
        new = logits.index(max(logits))
        seen += 1
        kept_best += totals[old] == max(totals)
        changed += new != old
        won += totals[new] > totals[old]
        lost += totals[new] < totals[old]
    print(size, seen, kept_best, changed, won, lost)
```

## What would count as progress?

Offer the winners of New, Catalog, Mount, Model, Known and Opening. If two winners are physically identical, include the machine once. Give all options the same four installations and require **one choice before any measured outcomes**. Use the 192 test installations in their original order, making 48 groups. Fix all answers before scoring. Keep those choices on the shorter-step and longer-duration repeats.

The primary result is the change in mean joint score from supervision to self-play. Resample whole groups in 8,192 paired draws and report the middle 90%. Also compare the original base, the designer trained against a uniform tester, an equal random choice and the machine with the highest validation score. The best choice on each group in hindsight sets an upper bound for this menu.

**Did the conditions matter?** A selector could do well by picking one strong machine every time. Keep the machines each policy used, with repetitions, and compute its expected score after randomly reassigning them across the groups. A fixed choice has exactly zero advantage in this check.

The policies can encounter familiar hardware. The new installation errors and operating conditions are held out. The results cover one training run on one rigid gear family. This test does not measure the ability to propose an unseen cut or predict how a physical gear deforms.

### Which machines did the selector see during training?

[Validation chose six different machines](two-drives.md#which-machines-survived-validation). Each of New, Catalog and Mount appeared exactly once in the 1,429 training prompts, each with eight installations. The exact builds for Model, Known and Opening were absent. This check compares both masks, both shaft positions and the register. All six share the same follower. None of the 192 test installation vectors occurs among the 36 training vectors.

Known and Opening tied on validation score. Opening had the higher work tie break, so the fixed policy uses Opening for every group. This baseline uses the 32 validation installations. The model received the physical machines and the four operating conditions in each group without the labels or validation scores.

## What did each policy choose?

After [fixing the machines](https://github.com/NTitterton/atompile/commit/04a0140cee0c3fb281f156c9ce1b2a4084bd9a87), we supplied 288 prompts covering 101,424 tokens before padding. Each row gives the number of groups assigned to each machine out of 48. Numbers in the header are zero-based actions. These [recorded decisions](../reports/drive-selector-choices.json) precede the first test simulation. Their SHA-256 is `21701121811496841ebec9a675505b0604e43ebcc9fa7d947c7b6318c9f564a8`. Use this as `ANSWERS` below.

| Policy | 0 Opening | 1 Model | 2 Mount | 3 Known | 4 Catalog | 5 New |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base GPT-OSS | 5 | 4 | 3 | 3 | 23 | 10 |
| Supervised | 17 | 13 | 10 | 7 | 1 | 0 |
| Uniform tester | 14 | 15 | 13 | 6 | 0 | 0 |
| Self-play | 16 | 13 | 13 | 6 | 0 | 0 |

The first four actions all use an intact S8 and H16 mask 963. **Both game policies varied only the mounting.** The original model picked a cut driver on 33 groups. After supervision it did so on just one. Self-play disagreed with supervision on 15 groups and with the uniform tester on nine. No group had an exact tie for first place under the primary calculation.

**How sensitive are the choices to the last block?** Performing the [full calculation](#what-enters-the-language-model) changed five of 192 choices. Supervision switched on groups 3 and 24, the uniform tester on 13 and 23, and self-play on 25. The original model kept all its choices. On group 25, self-play picked Mount by 0.393 over Known using the final query alone. With all query positions, Known led Mount by 0.281. The largest absolute difference in a Yes minus No logit was 0.684. Some differences are larger than a near tie. We report how using these alternate choices affects the mean, while keeping the original calculation for the planned test.

### Why did five choices change?

A [follow-up numerical check](../reports/drive-selector-precision.json) replayed both calculations on the Spark using only the committed prompts and weights. All 1,152 Yes minus No scores in each calculation matched the saved values exactly. The two calculations share the first 35 layers. This isolates differences in the last layer on this hardware.

For the last prompt token, a router selects four of the layer's 128 experts. **The two calculations selected different sets for 17 scores. Every change swapped expert 50 with expert 76.** For 16 of these scores, fourth and fifth place tied in the router in at least one calculation. On 11, even the incoming residual vector after attention was identical. The difference was still possible because normalization and routing used arrays of different shapes.

To test the effect of that swap, keep the final-query calculation's residual vector, normalized input and router logits. Replace the list of experts with the full calculation's list wherever the set differs. Recompute the four mixture weights from the retained logits and evaluate the experts. As a control, supplying the original lists must exactly recover the original scores.

| Policy | Different sets / 288 | Different choices / 48 | Choices still different after matching sets |
| --- | ---: | ---: | ---: |
| Base | 0 | 0 | 0 |
| Supervised | 8 | 2 | 1 |
| Uniform tester | 4 | 2 | 0 |
| Self-play | 5 | 1 | 0 |

For those 17 scores the mean absolute difference fell from 0.55821 to 0.00631. In group 25, switching the last expert for Mount from 50 to 76 moved its self-play score from 6.94138 to 6.26271, close to 6.25705 with all queries. Only the supervised decision on group 24 still differed. The original two leading options were 0.00406 apart there.

In one group the intervention also changed a score whose own expert list was fixed. The change was 0.0000153 for Opening in group 29 under the uniform tester. Restoring that score made no difference to any choice. Regrouping tokens can change the dimensions of the expert computations.

The intervention diagnoses numerical sensitivity. It changes no deployed picks and uses no test outcomes. To reproduce it with the [exported factors](#what-the-export-preserves) and the pinned checkpoint, run the following on a compatible GPU. Add `--guard-service` on a shared host. Supply `--root runs/drive-selector` to use the original training files instead. To inspect a different GPU or software stack, use `--out runs/precision.json` in place of `--verify`. The latter requires an exact match.

```sh
python scripts/workshop/check_selector_precision.py --verify
```

## Did the opponent improve selection?

**We did not detect an improvement over supervision.** Each answer picked one of six complete machines for four installations. In the [test on 48 new groups](../reports/drive-selector.json), self-play scored higher on seven groups, tied on 33 and scored lower on eight. Its mean change was −0.00098 with a paired 90% interval of −0.01302 to +0.01107.

| Policy | Mean score | All eight / 192 | Speed passes / 768 | Torque passes / 768 | Score after randomly reassigning its choices |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original GPT-OSS-120B | 0.35352 | 8 | 694 | 328 | 0.36033 |
| Supervised | 0.36003 | 12 | 670 | 340 | 0.36013 |
| Uniform tester during updates | 0.36491 | 12 | 688 | 337 | 0.36156 |
| Self-play | 0.35905 | 11 | 673 | 342 | 0.36145 |
| Opening on every group | 0.36165 | 12 | 639 | 376 | 0.36165 |
| Uniform over the six options | 0.35829 | 10.5 | 682.5 | 334.2 | 0.35829 |
| Highest score on each group in hindsight | 0.44141 | 31 | 717 | 391 | 0.36304 |

Uniform action counts are expectations. The last column keeps each policy's choice frequencies and averages over random assignments to groups. For self-play this was 0.00240 above the actual score. There is little evidence here that it learned which mounting suited which conditions. **Choosing with hindsight left room to improve** even on this small menu. That row uses all the test outcomes to maximize joint score. It was unavailable to every deployed policy.

The uniform tester during updates is a control for the additional training. It outscored self-play by 0.00586 (90% interval +0.00098 to +0.01172). Opening outscored self-play by 0.00260 (−0.02279 to +0.02572). These are secondary comparisons on the same groups. They do not include variation from training another model.

### How sensitive was the ranking?

The [original answers](https://github.com/NTitterton/atompile/commit/bb52bae5eb15f00f41d0009a2a06d0ea4afdd1d3) stay fixed throughout. On the same six groups, reducing the step from 5 to 2.5 fs reversed the sign of the mean difference. In the longer repeat, three groups scored worse under self-play and five tied.

| Repeat | Groups | Self-play minus supervised at 5 fs and 16 pitches | On repeat |
| --- | ---: | ---: | ---: |
| 2.5 fs, 16 pitches | First 6 | −0.00521 | +0.02344 |
| 5 fs, 48 pitches | First 8 | −0.00391 | −0.02148 |

Only three groups had different scores under the two policies in each of these comparisons. In group 3, counting from zero, the difference changed from −0.12500 to +0.04688 under refinement. These are sensitivity checks on overlapping subsets.

Using all query positions in the [last attention block](#why-did-five-choices-change) would have raised the primary self-play and supervised means to 0.36133 and 0.36230. Their difference was unchanged. It would have lowered the uniform-tester result to 0.36263, making its margin over self-play 0.00130.

The [next study](shims.md) offers each model one correction per installation and uses 1,536 independent training installations. This changes the information available at deployment and the allowed actions. Compare its policies to one another.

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

## Replay the selector without a model

[Inspect one group](../examples/assembly/choices.html) or use the [AtomPile reader](data.md#install-just-the-reader). The reader checks the [published logits](../reports/drive-selector-choices.json) against the chosen actions, joins all four installations in each group to the physical measurements, and reports the paired score change. It keeps the four installations together when resampling.

```sh
atompile compare two-drives --selector --download
atompile compare two-drives --selector --right direct
atompile compare two-drives --selector --right fixed --json
atompile compare two-drives --selector --panel refine
atompile compare two-drives --selector --panel endurance
atompile compare two-drives --selector --repeats
```

The default comparison is self-play (`league`) minus `supervised`. The comparison also accepts the frozen `base`, uniform-tester training (`direct`), the validation winner (`fixed`), expected uniform play (`uniform`) and hindsight selection (`oracle`). The repeats hold the decisions fixed. The oracle and the expected uniform choice are comparison values.

With a C11 compiler, [launch all eight starts](two-drives.md#simulate-one-of-the-nine-candidates) on the first installation. The model's decision covers installations 0 through 3. Only the requested member of the group runs.

```sh
nanollm drives artifacts/league-choice --selector league --installation 0 --download
nanollm drives artifacts/supervised-choice --selector supervised --installation 0
```

On the Spark the [exported adapter](https://huggingface.co/nicktitterton/nanollm/tree/drive-selector) picked the third option, Mount, for the first group. A fresh single-menu prediction matched all six recorded self-play scores exactly. The second calculation also picked Mount. Other batch shapes or GPU kernels can affect the result.

Only **installation 0** passed all eight starts on all three panels for the self-play, supervised and uniform-tester policies. All three chose Mount for that group. The unmodified model picked Catalog for the group and passed all three panels on installation 5 in the following group. Using the fixed validation choice everywhere passed all three on installation 11. These counts cover just 24 installations with both repeats. The [individual machines](two-drives.md#which-passes-lasted) sometimes succeeded on different sites.

## Try the selector

The [reader](../src/nanollm/workshop/drive_player.py) accepts two to six complete machines and four or eight distinct installations. The model picks one machine to use on every installation. Its action is a zero-based position in the displayed menu, ordered by the SHA-256 of each compact machine description. Reordering the input JSON list does not give an option priority.

Recorded choices require the [deployment report](../reports/drive-selector-choices.json). Fresh inference requires the verified selector export and the [GPU setup](training.md#execution). The `--demo` example also uses the `rl` extra. Both use a source checkout with the `train` extra and a new directory for each answer.

```sh
python scripts/workshop/select_machine.py artifacts/pick --recorded 0
nanollm drives artifacts/first-trial --request artifacts/pick/request-0.json
```

The recorded path checks the committed logits on CPU. It does not load the 120B weights. The second command runs eight starts at the first installation. The remaining files `request-1.json` through `request-3.json` use the other three installations with **the same machine**. Set `--policy` to `base`, `supervised`, `direct` for the uniform tester, or `league` for self-play. The default is `league`.

Run a fresh prediction on the [live example](two-drives.md#try-your-own-machines) and rescore its menu with the supervised control. Add `--guard-service` to each invocation on a shared host running vLLM on port 8000.

```sh
python scripts/workshop/select_machine.py artifacts/live-pick --demo
python scripts/workshop/select_machine.py artifacts/live-sft \
    --menu artifacts/live-pick/menu.json --policy supervised
```

Use `menu.json` as a starting point for your own designs. The `machines` entries use [row masks, shaft spacing, axial displacement and tooth registration](two-drives.md#change-the-teeth-or-mounting). The `installations` entries use physical units. To change the operating conditions, remove the optional `normalized` field before editing. Keeping both representations preserves full precision when returning to the simulator. The reader checks that they agree.

Read `choice.json` to see every prompt, logit difference, decision, alternate final-block calculation and simulator request. Ties go to the first maximum. A fresh GPU call on one menu can differ from a call in a larger batch because changing padding and matrix shapes can alter low-precision arithmetic. The recorded choices define the comparison.

For an existing [two-player game](two-drives.md#play-against-an-installation-tester), take the information from `reset`. This runs the model on a GPU and submits the selected action at the same time as the tester. The example tester always chooses the first installation.

```python
from nanollm.posttrain.backbone import CHECKPOINTS
from nanollm.workshop import drive_player
from nanollm.workshop.drive_duel import DESIGNER, TESTER
from nanollm.workshop.drive_package import STAGE

obs, info = env.reset(seed=17)
menu = drive_player.from_info(info[DESIGNER])
choice, pin = drive_player.predict(menu, "league", CHECKPOINTS, STAGE)
_, rewards, _, _, details = env.step({DESIGNER: choice["action"], TESTER: 0})
print(choice["action"], rewards, details[DESIGNER]["request"])
```

## What the export preserves

The [exporter](../scripts/workshop/export_selector.py) takes the original float32 factors unchanged. The root is the self-play adapter. `supervised/` and `direct/` are complete alternatives. Load exactly one on the original model. Each has four attention updates and leaves the vocabulary projection alone. `architecture.json` records the chat template and answer tokens. The included example is request zero under self-play, chosen by index regardless of its outcome.

The [audit](../src/nanollm/workshop/drive_package.py) reconstructs the input token checksums, supervised targets, training traces, tester distributions, policy objectives, deployments and group comparisons. It uses `members/train`, `panels/train` and `panels/test` from Two Drives. It also loads each adapter into the Transformers GPT-OSS module tree with the base weights omitted, tests the projection updates at their full dimensions, and checks the tokenizer on the example. These checks can run on CPU. A new forward pass requires the base weights.
