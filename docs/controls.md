# Does updating the designer improve the machine?

A transmission can improve during [120B self-play](repair-training.md) even if the designer learns nothing. Each round retains an incumbent whenever a proposed repair fails to beat it. Keeping winners through 24 rounds alone may find a good design. The opponent is also learning which installations expose weaknesses.

This comparison changes **whether the designer updates its weights**. Starting from the same supervised GPT-OSS-120B, let both searches keep the better physical designs. Give each a challenger that continues to learn. Compare the two winning transmissions on the same fresh installations, without any additional repairs.

We specified this [protocol](../configs/designer-control.json) after seeing the uninterrupted league, which designs won the [earlier selection](permanent.md#which-machine-won-validation) and how the first 96 retry experiments turned out. The earlier endurance tests and [two-round resets](repair-training.md#does-returning-to-the-starting-machines-help) were in progress. The installations used to choose and score these machines are new.

## Give every search the same number of launches

| Search | Candidate generator | How it changes |
| --- | --- | --- |
| `online` | GPT-OSS-120B after supervised training | The [original run](../reports/repair-league.json) updated its designer once per round |
| `frozen` | The same supervised GPT-OSS-120B | No designer updates. Every prompt includes the current measurements |
| `local` | [Discrete local mutations](../src/nanollm/rival/policy.py) | Independently mutate cuts and change the mounting, favoring small changes |
| `known` | Local mounting mutations with cuts 000/059 | Uses a known good tooth choice taken from previous experiments |

Run 12 parallel sequences, two from each of six starting designs. At each round the challenger chooses an installation from 32 candidates for each machine. Give the designer the four launches of that machine. Sample four proposals, run all four starts for each and retain the winner among the five. Ties go to the earliest. Use the same [training score and dynamics](rivals.md#one-round-in-the-workshop) throughout. There is no continuous displacement after the discrete moves.

**Each search costs 5,760 simulated launches.** The two model searches share the first 240 because their weights and histories are still identical. The [frozen search](../src/nanollm/workshop/designer_control.py) verifies that round against the original commitment, including every conditional draw, before continuing. Only the last 23 rounds need more inference. With two mutation searches the additional total is 17,040 launches. The GPU time and prior knowledge differ across methods.

All four searches use the same uniforms for the six fields and the same offers. For a given field, a different distribution can turn the same uniform variate into a different move. When physical designs differ, each tester may also choose a different installation. This measures the effect of allowing designer updates in a **closed loop** with a learning tester. It leaves open what would happen against an unchanging sequence of tests.

The mutation arms copy the true first fault into their diagnosis field. It is a label and plays no role in retaining a machine. Exclude these fields when scoring diagnosis accuracy. We record the corresponding prompts and token lengths even for these controls, so that the same observations can be reused to train a language policy.

## How far did the searches move?

Each of the 288 decisions compares the current machine with four replies. Changing a diagnosis alone does not move the machine. An accepted change replaces the incumbent for the next decision in its lane. The last column counts distinct driver and follower cut pairs across the twelve lanes at the end.

| Search | Changed machines out of 1,152 proposals | Accepted changes out of 288 decisions | Final cut pairs |
| --- | ---: | ---: | ---: |
| [Updating GPT-OSS](../reports/repair-league.json) | 273 | 64 | 1 |
| [Frozen GPT-OSS](../reports/designer-frozen.json) | 795 | 169 | 4 |
| [Local changes to teeth and mounting](../reports/designer-local.json) | 1,097 | 201 | 12 |
| [Local changes with known cuts](../reports/designer-known.json) | 1,082 | 215 | 1 |

Updating the designer concentrated its choices. All twelve final machines used cuts 000/059. Keeping the designer frozen produced the same cuts in nine lanes and left three different driver cuts in the others. All twelve frozen machines used follower cut 059. The unrestricted local search finished with twelve different cut pairs and missed 000/059. Each search finished with twelve distinct machines.

**The gap in exploration grew over time.** Each group of six rounds contains 288 proposals and 72 decisions. The last column counts how often the two testers chose the same installation for the same lane in the same round. The machine in that lane could differ.

| Rounds | Changes proposed, updating | Changes proposed, frozen | Changes accepted, updating | Changes accepted, frozen | Same installation |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0–5 | 139 | 203 | 27 | 36 | 67/72 |
| 6–11 | 68 | 200 | 17 | 42 | 46/72 |
| 12–17 | 42 | 197 | 13 | 48 | 48/72 |
| 18–23 | 24 | 195 | 7 | 43 | 30/72 |

Over the last six rounds, GPT-OSS with updates proposed just 16 different physical machines per round on average, counting across all 48 replies. Frozen GPT-OSS averaged 40.5. The testers chose the same installation in 191 of 288 decisions. The counts alone cannot tell us whether the designer learned to keep a good machine or stopped exploring too soon.

After the shared first round, the Spark took 167 minutes to finish the frozen search alongside its inference service. Those 5,520 new launches used 174,959,071 integration steps. Together the three controls added 536,917,339 steps. Retained machines reuse one of the five measurements at each decision.

To check the counts, sum `outcomes.changed` and `outcomes.promoted` over `rounds` in the linked reports. Average `outcomes.distinct` for diversity. Compare `outcomes.stress` by round and lane for installation matches. Each entry of `final` gives the two cuts, span and axial offset in Å, then the register.

### When were all four replies the same?

At **133 of 288 decisions** the updating model made four replies that all kept the parent machine. The frozen model did this twice. Even when sampling produced a variety of machines, the training reward sometimes favored one with a smaller physical score. The reward includes a small bonus for near misses. The score in this table excludes that bonus.

| Search | Four copies of the parent | Four distinct proposals | Accepted changes that raised the score | Accepted changes that lowered it |
| --- | ---: | ---: | ---: | ---: |
| Updating GPT-OSS | 133 | 31 | 60 | 1 |
| Frozen GPT-OSS | 2 | 165 | 158 | 3 |
| Local changes | 0 | 278 | 168 | 7 |
| Known cuts | 0 | 273 | 208 | 1 |

To reproduce the last two columns, join `decisions.choice` to `replies.candidate` within each decision. Ignore choice zero. Compare the selected reply's `grade` with its parent's, treating differences within 10⁻¹² as ties.

These are observations of two evolving searches. After the shared opening round, just 26 of 276 corresponding decisions gave the two models identical prompts. In those 26 decisions, the two models produced the same machine on 41 of 104 paired draws. Differences in the remaining prompts include previous decisions and can affect later exploration.

## Choose once and remount

1. Evaluate the twelve final builds of each search on 24 new validation installations. Also choose the best of the six starting designs. Include starting design 5 on its own as the fixed rule. Shared machines get a single measurement. Keep every lane, including duplicates, in the mean across the final population.
2. Select the highest mean unshaped score per group, breaking ties in lane order. Publish the choices. There is no mounting adjustment after selection.
3. Test the fixed selections on 192 new installations at 5 fs. Within an installation, half the score comes from the mean of the four credited fractions and half from the worst one. Failed launches contribute zero.
4. Recheck the first 24 at 2.5 fs and the first 32 over three output turns. The same 192 installation draws supply both prefixes.

The **primary comparison** is the mean score of the online winner minus the frozen winner on the 192 installations. Use 8,192 paired bootstrap samples over whole installations and report the middle 90%. Also report load work and supplied energy on common passes, complete installations and the effects of longer and finer simulation. There is one seed for training. An interval over installations cannot tell us how often a new training run will find an equally good machine.

## Which machines won validation?

The rankings depend on whether we keep an entire population or just its winner. Across twelve lanes, local mutations with known cuts had the highest mean. **The best single machine came from updating GPT-OSS.** Comparing winners on the same 24 installations that selected them can overstate their performance.

| Method | Mean across lanes | Best score | Lane | Driver / follower cuts | Span (Å) | Axial offset (Å) | Register |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Updating GPT-OSS | 0.47461 | 0.64328 | 4 | 000/059 | 81.500 | −5.75 | 5 |
| Frozen GPT-OSS | 0.46090 | 0.61369 | 3 | 010/059 | 81.500 | +6.15 | 10 |
| Local mutations | 0.28985 | 0.50378 | 4 | 010/059 | 81.875 | +4.75 | 7 |
| Known cuts | 0.50510 | 0.61545 | 3 | 000/059 | 81.750 | −5.10 | 15 |
| Best opening | 0.35422 | 0.56529 | 3 | 028/059 | 79.750 | +6.00 | 0 |
| Fixed rule | 0.43825 | 0.43825 | 0 | 000/059 | 81.600 | −4.00 | 0 |

Indices start at zero within each group. The opening group has six machines, and the rule has just one, opening 5. The 54 distinct candidates took 5,184 validation launches. Every selected machine uses follower cut 059. The updating model's winner matches the earlier [Fixed Gears selection](permanent.md#which-machine-won-validation). The opening winner changed from 000/059 to 028/059.

We recorded all six [choices and per-lane scores](../reports/designer-selection.json) before running the three test panels. The SHA-256 of the selection file is `6da11142238f0998f13b5572e13819ae0f33195070cbdb237ca8242aafc8686a`.

## Did updating GPT-OSS improve the machine?

**The updating model found a more reliable transmission than the best opening. The comparison with frozen GPT-OSS was inconclusive.** On 192 installations, the updating model's winner gained 0.02004 over the frozen winner. The middle 90% of paired bootstrap differences ran from −0.01091 to +0.05121. Local mutations that kept a known pair of tooth cuts matched the updating model's all-four count and had a slightly higher mean score.

| Designer | All four starts passed / 192 | Passing starts / 768 | Score |
| --- | ---: | ---: | ---: |
| Updating GPT-OSS | 144 | 687 | 0.56921 |
| Frozen GPT-OSS | 137 | 669 | 0.54917 |
| Local mutations | 126 | 642 | 0.51414 |
| Known cuts | 144 | 689 | 0.57111 |
| Best opening | 105 | 586 | 0.46214 |
| Fixed rule | 98 | 596 | 0.42165 |

The two model searches produced machines with different strengths. The updating model won 86 installations by score and lost 106. Its wins were larger on average. Of 768 starts, the two designs passed 607 together. The updating model alone passed 80 and the frozen model alone passed 62. That leaves 19 starts both failed.

**Work on the same 607 passes.** The updating model's design delivered 26,222 eV from 37,579 eV of input. The frozen model's design delivered 26,329 eV from 37,569 eV. Their respective fractions were 69.78% and 70.08%. The updating model's higher mean score includes the extra passes. It does not indicate a higher work fraction on common successes.

The comparison with the known-cut search gave −0.00190 [−0.02703, +0.02261]. Against the selected opening the gain was +0.10707 [+0.07669, +0.13724]. On the 544 starts that both the opening and the updating model's winner passed, the work fractions were 70.66% and 70.31%. This opening has different teeth from the baseline in [Fixed Gears](permanent.md#which-machine-worked-on-new-installations), where the change in work fraction was larger. Keep the two comparisons separate.

### What changed over smaller steps or more turns?

We [repeated the first installations](../reports/designer-control.json) with the same six machines. No new installation enters either comparison.

| Check | All four passed, updating | All four passed, frozen | All four passed, known cuts | Updating minus frozen score, middle 90% interval |
| --- | ---: | ---: | ---: | ---: |
| 5 fs, one output turn | 144/192 | 137/192 | 144/192 | +0.02004 [−0.01091, +0.05121] |
| 2.5 fs, one turn | 18/24 | 17/24 | 18/24 | +0.02804 [−0.05054, +0.10511] |
| 5 fs, three turns | 23/32 | 22/32 | 21/32 | +0.02630 [−0.06409, +0.11573] |

Halving the timestep changed 16 of 576 pass labels across all six machines. None changed for the updating model. The frozen model gained two passes and lost two. Extending the simulation to three turns cost 76 of 768 passes and recovered none. The updating model lost six, the frozen model nine, and the known-cut search fifteen. These checks used 5,952 launches and 1,088,509,128 integration steps including the main test.

The close counts and the intervals spanning zero leave open how much value the weight updates added to this search. On the earlier test, a different initial design provided the reference. Here mutations with a known cut pair were already competitive. Generalizing beyond this mesh or estimating reliability over retraining would require new comparisons.

## Compare the designs from the public tables

[Install the reader](data.md#install-just-the-reader) with the Hub extra. The following commands recover the scores and paired intervals on a CPU. The first downloads 1,656,090 bytes for two test tables, manifests and attribution files. The rest use those files offline. Choose any two of `online`, `frozen`, `known`, `local`, `original` and `rule`.

```sh
atompile compare designer-control --download
atompile compare designer-control --right known
atompile compare designer-control --panel refine
atompile compare designer-control --panel endurance --json
```

The [training tables](https://huggingface.co/datasets/nicktitterton/atompile/tree/designer-control) also let you count repeated proposals on a CPU. The two downloads below total 3,493,815 bytes. The original updating model uses the name `league` in [Repairs](https://huggingface.co/datasets/nicktitterton/atompile/tree/repairs). Append its shared first round to the 23 frozen rounds. Within each method, count how often all four proposals repeated the parent machine and how often all four proposed machines differed.

```python
from collections import defaultdict
from pathlib import Path
from atompile import tables
from atompile.snapshot import Snapshot

parents, replies = {}, defaultdict(list)
for name in ("repairs", "designer-control"):
    keys = [("decisions", "train"), ("replies", "train")]
    info = tables.obtain(name, tables=keys, limit_mb=32)
    db = Snapshot(Path("artifacts/tables") / name, sha256=info["manifest"])
    for batch in db.batches("decisions", "train", columns=["id", "parent"]):
        for row in batch.to_pylist():
            assert row["id"] not in parents
            parents[row["id"]] = row["parent"]
    for batch in db.batches("replies", "train", columns=["id", "build"]):
        for row in batch.to_pylist():
            replies[row["id"]].append(row["build"])

assert parents.keys() == replies.keys()
for arm in ("league", "frozen", "local", "known"):
    ids = [k for k in parents if k.startswith(arm + ".")]
    if arm == "frozen":
        ids += [k for k in parents if k.startswith("league.000.")]
    assert len(ids) == 288 and all(len(replies[k]) == 4 for k in ids)
    same = sum(all(b == parents[k] for b in replies[k]) for k in ids)
    four = sum(len({tuple(b.values()) for b in replies[k]}) == 4 for k in ids)
    print(arm, same, four)
```

## Reproduce the search

Install the [training dependencies and native kernels](../AGENTS.md#checks). Keep CPU math single-threaded inside each worker. The local and known controls need the [reference tokenizer](repair-training.md#check-the-peft-layout-on-cpu) for the prompt lengths. Frozen inference also needs the [supervised checkpoint and initial league round](repair-training.md#run-live-self-play), the pinned GPT-OSS weights and CUDA. Start with `--rounds 1` for a CPU-only replay of the shared round. Use the same output directory without that limit to resume.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python scripts/workshop/designer_control.py local --workers 3
python scripts/workshop/designer_control.py known --workers 3
python scripts/workshop/designer_control.py frozen --rounds 1
python scripts/workshop/designer_control.py frozen --workers 3 --guard-service
for designer in local known frozen
do
  python scripts/workshop/designer_control.py "$designer" --verify
done
```

The service guard is for the [shared Spark](repair-training.md#can-the-whole-model-stay-on-the-gpu). Omit it on a dedicated GPU. Replay checks the tester updates, commits, installation choices, stored categorical probabilities, edits, physics receipts and surviving machines. It does not run the 120B forward pass again.

Use the [comparison runner](../scripts/workshop/control_panels.py) after recovering all three control searches. Set `CHOICES` to the published digest of `reports/designer-selection.json` before the held-out tests. The measured validation records must still reproduce every winner.

```sh
python scripts/workshop/control_panels.py validation --workers 3
python scripts/workshop/control_panels.py select
for panel in test refine endurance
do
  python scripts/workshop/control_panels.py "$panel" --sha256 "$CHOICES" --workers 3
done
python scripts/workshop/control_panels.py measure --sha256 "$CHOICES"
python scripts/workshop/control_panels.py measure --sha256 "$CHOICES" --verify
```

## Replay the matched searches

The [archive](../cards/designer-control.md) keeps every proposed edit in the three new searches. The training tables contain only new measurements. For example, when analyzing `frozen` add round zero of [Repairs](https://huggingface.co/datasets/nicktitterton/atompile/tree/repairs) once. `receipts` includes that shared round so the following CPU replay needs only this archive, the checkout and the training dependencies.

Build with the original records available. For replay, set `DATA` to the SHA-256 of the dataset manifest and run just the second command.

```sh
python scripts/workshop/pack_controls.py build --selection-sha256 "$CHOICES"
python scripts/workshop/pack_controls.py audit --sha256 "$DATA" --verify
```

The [reader](../src/nanollm/workshop/control_archive.py) accepts only 294 named files of JSON evidence. It reconstructs the searches, including the learned tester, from a new directory. It also rebuilds the validation choices and test comparisons from the original installation records. It compares every column of all training and evaluation tables. This checks how reported probabilities and measured trajectories led to a winning machine. Independent checks of the language model or the simulator still require recomputing predictions or trajectories.
