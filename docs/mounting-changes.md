# Which mounting changes mattered?

Two permanent S8–H16 transmissions won [validation](permanent.md#which-machine-won-validation). Both kept the original S8 driver and used cut 059 on the follower. The winner from GPT-OSS self-play changed three mounting settings relative to the best starting machine. Test each change in the presence and absence of the other two.

| Setting | Starting winner | Self-play winner | What changes |
| --- | ---: | ---: | --- |
| Shaft span | 82.10 Å | 81.50 Å | The centers move 0.60 Å closer |
| Axial offset | −2.00 Å | −5.75 Å | The follower moves 3.75 Å along the shaft in the negative direction |
| Register | 0 | 5 | A different follower tooth starts at the mesh |

The [plan](../configs/mounting-changes.json) follows the earlier validation, nominal example and first repair comparison. At the time we specified this analysis the main [Fixed Gears](permanent.md#evaluate-without-further-edits) launches had run and the endurance tests were in progress. We reuse the 192 test installations. A successful mixed mounting on these tests would need a fresh panel before any claim that it performs better.

## Measure all eight combinations

Use three digits in span, axial, register order. A one means the setting came from the self-play winner. For example, `100` uses the narrower span at the original axial offset and register. The **000** and **111** endpoint observations already exist. The six other builds require 4,608 new launches. Use the same rigid rotors, mounting errors, load, speed, tooth draws and 5 fs timestep as the endpoints. A failure to seat earns zero.

## How to separate the changes

Start at 000 and change one setting at a time until reaching 111. In the order span, axial, register, the axial contribution is the score at 110 minus the score at 100. When axial comes first its contribution is 010 minus 000. The two can differ. Calculate all six orders, splitting the total score change according to the average contribution of each setting. The three contributions must add to the difference at **each installation**. Also show all four possible changes for each setting so that an average does not hide a reversal.

Repeat for passing all four starts, the fraction of starts that pass, and the mean credited work fraction including failures. Use the original 8,192 bootstrap samples of whole installations for 90% intervals. These intervals cover sampling variation in the operating conditions. They do not cover new model training runs, different teeth or the effects of testing several changes.

For the separate energy comparison, keep a given start only if **every mounting** passed it. Compare the total supplied energy, useful work at the load and their ratio with an identical set of starts throughout. A low pass count can make that subset small and unrepresentative.

## What worked?

**All three changes hurt on their own.** The starting machine passed all four launches on 124 installations. Narrowing the span alone reduced that to 114. Moving the follower along its shaft alone reduced it to 65. Doing both brought the total to **146**. Changing the starting tooth as well gave the self-play design its **149**.

| Mounting | What changed from 000 | All four out of 192 | Passes out of 768 | Mean credit per start | Score |
| --- | --- | ---: | ---: | ---: | ---: |
| 000 | Original | 124 | 657 | 0.53278 | 0.46473 |
| 100 | Span | 114 | 602 | 0.46381 | 0.40550 |
| 010 | Axial | 65 | 386 | 0.35814 | 0.29801 |
| 001 | Register | 103 | 610 | 0.49487 | 0.41339 |
| 110 | Span and axial | 146 | 693 | 0.61582 | 0.56429 |
| 101 | Span and register | 109 | 607 | 0.46552 | 0.39858 |
| 011 | Axial and register | 74 | 436 | 0.40423 | 0.33652 |
| 111 | All three | 149 | 708 | 0.63140 | 0.57774 |

The [additional runs](../reports/mounting-changes.json) used 627,836,092 integration steps. In 010, moving the follower axially at the original span led to 48 collisions, 331 clearance failures and 199 support overloads. In 110, at the same axial setting but a narrower span, there were zero collisions, 67 clearance failures and 17 overloads. A start can fail more than one test. Shorter center spacing alone increased overloads from 109 to 165.

A greedy search that required the mean score to increase at every step and tried only one of these three substitutions at a time would have stopped at 000. A search can propose two settings together, retain an intermediate setback or explore other intermediate settings. This result does not tell us which algorithm finds good settings most often. See the [comparison with and without designer updates](controls.md).

## When did each change help?

Averaging over all orders assigns +0.10257 of the +0.11301 score gain to span. That average combines changes of opposite signs. At the original axial setting, narrowing the span reduced the average score at both registers. At the new axial setting the same move improved the score at both registers.

| Setting changed | Before → after | Change in mean score, 90% interval | Change in complete installations |
| --- | --- | ---: | ---: |
| Span | 000 → 100 | −0.05923 [−0.07821, −0.04054] | −10 |
| Span | 001 → 101 | −0.01481 [−0.03485, +0.00585] | +6 |
| Span | 010 → 110 | +0.26627 [+0.23187, +0.30071] | +81 |
| Span | 011 → 111 | +0.24122 [+0.20640, +0.27604] | +75 |
| Axial | 000 → 010 | −0.16672 [−0.20512, −0.12817] | −59 |
| Axial | 001 → 011 | −0.07687 [−0.11694, −0.03804] | −29 |
| Axial | 100 → 110 | +0.15879 [+0.12865, +0.18849] | +32 |
| Axial | 101 → 111 | +0.17917 [+0.15122, +0.20745] | +40 |
| Register | 000 → 001 | −0.05134 [−0.07406, −0.02921] | −21 |
| Register | 010 → 011 | +0.03851 [+0.00693, +0.06997] | +9 |
| Register | 100 → 101 | −0.00692 [−0.02292, +0.00906] | −5 |
| Register | 110 → 111 | +0.01346 [−0.00655, +0.03345] | +3 |

Each interval resamples the same 192 installations in pairs, with no adjustment for examining multiple comparisons. For the three-way allocation, changes in the two rates below are in **percentage points**. Mean credit and score are fractions. The three separate contributions add to the endpoint change before rounding.

| Setting | Mean score, 90% interval | All four | Pass rate | Mean credit |
| --- | ---: | ---: | ---: | ---: |
| Span | +0.10257 [+0.08541, +0.11973] | +18.84 | +16.02 | +0.09079 |
| Axial | +0.01780 [−0.00822, +0.04367] | −3.04 | −9.18 | +0.00731 |
| Register | −0.00736 [−0.01820, +0.00363] | −2.78 | −0.20 | +0.00052 |
| Total | +0.11301 [+0.08723, +0.13775] | +13.02 | +6.64 | +0.09862 |

## Where the energy went

Only **227 starts from 86 installations** passed with every mounting. Those include 68 forward and 59 reverse starts at speed, and 58 forward and 42 reverse starts from rest. Keep that smaller group fixed for the table below. The [comparison of just the two endpoints](permanent.md#does-this-account-for-the-other-installations) retained 626 starts, so its ratios differ.

| Mounting | Total supply, eV | Total brake work, eV | Brake fraction |
| --- | ---: | ---: | ---: |
| 000 | 15,280.66 | 9,534.43 | 62.40% |
| 001 | 15,262.73 | 9,514.61 | 62.34% |
| 010 | 13,328.37 | 9,539.78 | 71.57% |
| 011 | 13,207.08 | 9,478.98 | 71.77% |
| 100 | 16,368.36 | 9,647.74 | 58.94% |
| 101 | 16,543.61 | 9,672.73 | 58.47% |
| 110 | 13,859.58 | 9,456.52 | 68.23% |
| 111 | 13,852.50 | 9,452.96 | 68.24% |

The two largest fractions belong to the two least reliable mountings. With register zero and the new axial setting, narrowing the span lowered the fraction on common passes from 71.57% to 68.23% while recovering 81 complete installations. Selecting only by work fraction on common passes would miss the value of a mounting that works in more conditions.

## Check the interaction in two small tables

The 12 comparisons above were planned. As an additional check after seeing their signs, ask how often the shorter span helped more with the axial shift than without it. At register 0 this was true on **158 of 192** installations. At register 5 it was true on **147**. The mean change in the effect of span was +0.32551 and +0.25604 respectively.

This check needs only the `panels` table from [Fixed Gears](https://huggingface.co/datasets/nicktitterton/atompile/tree/fixed-gears) and [Mounting Changes](https://huggingface.co/datasets/nicktitterton/atompile/tree/mounting-changes). The two downloads total 1,486,466 bytes including manifests and source notices. Use the [installed reader](data.md#install-just-the-reader) with its Hub client. Keep the same starting tooth for both subtractions within an installation. The final digit `z` specifies the choice of register.

```python
from pathlib import Path
from statistics import fmean
from atompile import tables
from atompile.snapshot import Snapshot

scores = {}
for name in ("fixed-gears", "mounting-changes"):
    info = tables.obtain(name, tables=[("panels", "test")], limit_mb=2)
    db = Snapshot(Path("artifacts/tables") / name, sha256=info["manifest"])
    for batch in db.batches("panels", "test"):
        for row in batch.to_pylist():
            if not row["id"].startswith("test."):
                continue
            for key in row["labels"]:
                if name == "fixed-gears":
                    key = {"original": "000", "trained": "111"}.get(key)
                if key:
                    s = scores.setdefault(row["id"], {})
                    assert key not in s
                    s[key] = row["score"]

assert len(scores) == 192 and all(len(s) == 8 for s in scores.values())
for z in ("0", "1"):
    paired = [(s["11"+z] - s["01"+z]) - (s["10"+z] - s["00"+z])
              for s in scores.values()]
    print(z, round(fmean(paired), 5), sum(d > 0 for d in paired))
```

## Reproduce the six mixed builds

Start in the [training checkout](../AGENTS.md#checks) on the computer used for the [original 5 fs measurements](permanent.md#reproduce-the-choice). Keep the original simulator libraries. `plan` needs only the committed selections and the training dependencies. `run` needs the saved original panel. It will resume a partially recorded study.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python scripts/workshop/mounting_changes.py plan
python scripts/workshop/mounting_changes.py run --workers 3
python scripts/workshop/mounting_changes.py run --verify
```

The [runner](../scripts/workshop/mounting_changes.py) checks the recorded platform, library digests and simulator source of the two endpoints against the new simulations. The CPU verification command can read these measurements on a second machine.

### Recover the effects

Supply the manifest SHA-256 of Fixed Gears as `FIXED`. The [analysis](../src/nanollm/workshop/mounting_effects.py) reads only its `evaluations` test table. The new mixtures have their own candidate numbers. Match them to the endpoints by installation and the saved build definitions.

```sh
python scripts/workshop/mounting_scores.py --fixed-sha256 "$FIXED"
python scripts/workshop/mounting_scores.py --fixed-sha256 "$FIXED" --verify
```

In the output, `attribution.score.settings.axial.changes` contains the four changes in mean score due to moving the follower along its shaft. Each edge is labeled with the before and after settings. The separate `range` spans those four estimates. The `interval` on the average contribution comes from resampling complete installations. The common energy calculation skips draws containing no common passes and reports the number of draws retained.

### Check an archive

The [Mounting Changes tables](../cards/mounting-changes.md) follow the Fixed Gears schema. They contain only the six additional machines. The same ID on both sides denotes the same installation, while candidate indices refer to different machines. Use `labels` to identify a mounting.

When building from raw records, run the first command. An external reader needs just the second command, with `MOUNTINGS` set to the new manifest digest and `FIXED` set to the parent digest.

```sh
python scripts/workshop/pack_mountings.py build --fixed-sha256 "$FIXED"
python scripts/workshop/pack_mountings.py audit --fixed-sha256 "$FIXED" --sha256 "$MOUNTINGS" --verify
```
