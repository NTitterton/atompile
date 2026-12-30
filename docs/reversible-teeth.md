# Can the same gear improve in both directions?

The [finer tooth search](angular-resolution.md#does-it-help-in-both-directions) reduced RMS torque error by 0.14% when the load was equally likely to turn in either direction. It actually made things worse at positive torque. Is that tradeoff necessary? A designer may only know that 40% to 60% of the load cases will be positive. A more demanding customer could require lower error even if **all** the loads point in either direction.

Use the same 115,570.736 Da pair, four allowed cuts on each of sixteen teeth, shaft locations, centering tolerance and ±925 pN nm loads. The reference repeats tooth 0, the best uniform pattern at equal shares. We already know the earlier winners and their performance at the midpoints. This follow-up uses a [separate grid](../configs/reversible-teeth.json) for verification.

## Choose a design for an uncertain mix

On the 4,096 original fine-grid positions, let $P$ and $N$ be the sums of squared input torque error in the positive and negative directions. Use the same readings for the reference, written $P_0,N_0$. For a positive share $w$, the ratio of mean squared errors is

$$
R(w)=\frac{wP+(1-w)N}{wP_0+(1-w)N_0}.
$$

The denominator is positive. The sign of the slope depends only on $PN_0-NP_0$. The largest value anywhere in an interval must therefore occur at one of its ends. Use exact integer fractions. Ties go to lower total squared error, then the smaller pattern code.

| Question | Positive share | Quantity to minimize |
| --- | ---: | --- |
| Equal shares | 50% | $R(0.5)$ |
| A modest imbalance, the main challenge | 40–60% | $\max(R(0.4),R(0.6))$ |
| Either direction alone | 0–100% | $\max(R(0),R(1))$ |

The original gear competes. Also nominate the best distinct challenger for each question among those that at least match its total. A win requires a strict reduction. Repeating the reference is a valid decision when no change helps.

## How to check every contender

All three intervals contain 50%. A gear with $P+N>P_0+N_0$ is already worse than the reference at that point. We can discard it without missing a winner. We counted 27,850 assignments with a strictly lower pooled sum before checking individual signs or centering.

The [enumerator](../src/atompile/reversible_teeth.py) divides the teeth into two arcs of eight. Positions touching the boundary of the arcs determine all interactions between the halves. For each combination of boundary teeth, sort the two lists of interior losses independently. For any choice on one side, the acceptable matches on the other side form a prefix of the sorted list. Recover the full codes, including exact ties. Recompute their losses separately by sign. Apply all 17,619 balance exclusions and check the [independent count](../src/atompile/tooth_counts.py) on another division of the ring.

Repeat with the cut between arcs shifted by five teeth. Both passes must yield the same sorted entries, decisions and atomic descriptions. Check the reference and equal-share winner against the previous search. The candidate file stores rows of `[integer code, positive squared ticks, negative squared ticks, eligible]`. One tick is 0.001 pN nm. In the result’s `signs` field a plus means lower error in that direction and a minus means higher. Read the positive torque result first. Ties have a separate count.

## Give the challengers new positions

Freeze the drawings before the contact runs. Evaluate each complete gear at $(4k+1)/1024$ input pitches for $k=0,\dots,4095$. This grid shares no angle with the 4,096 search positions or their 4,096 midpoints. At every position, test both signs using 1,401 lag samples and 32 bisections. Compare at the original 8.150 nm spacing first. Repeat at **8.145 and 8.155 nm** to see how much an error in the distance between the shafts matters. Keep the register and axial offset fixed.

The primary test is the distinct 40–60% nominee against the unmodified reference at the original spacing. Both gears must hold both loads throughout the turn. Require lower squared error at both ends of the interval. Also compare that nominee to the equal-share choice and report the other intervals and spacings. Keep failures separate from numerical errors. These are stationary rigid contact tests. A design that works in both directions still needs a test of the actual reversal in motion.

## Repeat the selection

Use the [research environment](../AGENTS.md#checks) and the published [contact library](../reports/angle-library.json). Use `--record` for the first pass with new output paths. Use `--verify` on a published selection.

```sh
python scripts/workshop/reversible_teeth.py --verify
```

## Which teeth survived the two directions?

**Only one change beat the reference throughout the 40–60% range.** Keep fifteen zeros and give tooth 10 the second permitted cut, counting from zero. At 40% positive torque the advantage in RMS error was only 0.000125%. That is about 0.00022 pN nm, comparable to the change from refining the equilibrium calculation on the earlier drawings. The result is exact for the measured table. Its physical significance is uncertain.

Neither direction alone could improve without costing something in the other. The two independent passes on the Spark found 27,851 assignments at or below the pooled reference sum out of 4,294,967,296. All 27,851 passed the balance check. Only the reference tied. Among the 27,850 improvements, **11,466 helped positive torque and hurt negative torque**. The other **16,384 helped negative torque and hurt positive torque**. No pattern reduced error on both signs, even allowing a tie on the other. Any such pattern would also have qualified by its pooled sum.

The table gives the percentage change in RMS relative to the repeated tooth, rounded to six decimal places. A minus sign means lower error. These numbers use interpolation at the original angles. See the [nominations](../reports/reversible-teeth-plan.json) and [all 27,851 candidate scores](../reports/reversible-teeth-list.json.gz).

| Pattern | 0% positive | 40% | 50% | 60% | 100% |
| --- | ---: | ---: | ---: | ---: | ---: |
| `0011100033101000` | −1.020534% | −0.321058% | −0.142350% | +0.037936% | +0.775304% |
| `0000000000100000` | +0.014338% | −0.000125% | −0.003837% | −0.007588% | −0.023003% |

The winner with arbitrary proportions is the reference. The closest challenger in the pooled shortlist is the same single edit that wins at 40–60%. It breaks even at a positive share of 39.6615%. The seven-edit gear wins at equal shares but crosses the baseline at 57.9031%. All three complete drawings advance to the new angles.

## Reproduce the new measurements

Use a new directory in `WORK`, with the same native contact kernel as the original study. Each displacement in thousandths of an ångström has a separate directory. The repeated pass reverses positions within blocks of 256 and halves the batch size. Both inventories must match, including the largest residual torque in each block.

```sh
script=scripts/workshop/reversible_trials.py
plan=$(shasum -a 256 reports/reversible-teeth-plan.json | cut -d' ' -f1)
for d in 0 -50 50
do
  for step in record verify
  do
    python "$script" measure --root "$WORK" --plan "$plan" --delta "$d" --workers 2 --"$step"
  done
done
python "$script" pack --verify --root "$WORK" --plan "$plan"
python "$script" check --plan "$plan"
```

Use `pack --record` for fresh outputs. The last command needs only the published observations and nominations.

## What if we know the exact mix?

With the positive share known, the search can specialize. We tried eleven shares and then solved for the **complete set of transitions**. This is a follow-up on the stationary search data. We used all 4,096 angles and held the load magnitude fixed at 925 pN nm. We allowed the uniform design to change with the mix as well.

| Positive load share | Best pattern on the grid | RMS error, pN nm | Best uniform error, pN nm | Reduction |
| ---: | --- | ---: | ---: | ---: |
| 0% | `0000000033000000` | 173.2661 | 175.3871 | 1.2093% |
| 40% | `0000000033000000` | 172.9675 | 173.5685 | 0.3463% |
| 50% | `0011100033101000` | 172.8644 | 173.1109 | 0.1423% |
| 55% | `0011110033111111` | 172.7795 | 172.8082 | 0.0166% |
| 60% | `1111111111111111` | 172.4820 | 172.4820 | 0% |
| 100% | `1111111111111111` | 169.8503 | 169.8503 | 0% |

The best uniform cut switches from 0 to 1 at a positive share of 51.1888%. Letting each tooth vary gives **17 winning patterns** across the range. The equal-share winner is optimal only from about 48.1793% to 51.2937%. Above 59.5479%, repeating cut 1 on every tooth matches the best possible choice. Between adjacent winning patterns, fifteen transitions change a single tooth. The exception [changes teeth 7, 8 and 9 together](tooth-path.md) near 55.4547%.

We can find every transition without assuming a step size in the percentage. For each gear, the weighted sum of squared errors varies linearly with the positive share. Find the best drawing at each end of an interval. If the same drawing wins twice, it is optimal throughout. Otherwise, solve again where the two lines intersect. A lower line there gives two smaller intervals to check. If there is no improvement there, each original winner is optimal from its endpoint to the intersection. At an exact tie choose the smaller base-four code. Record that result separately, since a third pattern could win only at the crossing.

The [complete record](../reports/direction-changes.json) gives the endpoints as integer fractions, both signed losses and the physical description of each selected drawing. The [calculation](../scripts/workshop/direction_changes.py) reproduced them after reversing the order of tooth elimination. To repeat it in the research checkout, run `python scripts/workshop/direction_changes.py verify`. All choices use the original torque interpolation. Several gaps are very small. We have no motion or independent full-gear measurements for most of these optima.

## Choose your own mix

Get the [public tooth-directions tables](https://huggingface.co/datasets/nicktitterton/atompile/tree/tooth-directions) with the [reader installation](data.md#install-just-the-reader). Run these commands from the repository root.

```sh
python scripts/download_experiments.py tooth-directions
```

The [reader](../src/atompile/tooth_directions.py) only needs a CPU. For a smaller download, the two tables below are sufficient to score any eligible drawing and find a new optimum. This puts a partial copy under `artifacts/tables`. With that copy use `db = t.evidence()` in the first example. The later examples need the candidate and measurement tables from the complete download.

```sh
atompile download tooth-directions --table contacts search --table excluded geometry --limit-mb 8
```

```python
from pathlib import Path
from atompile import tooth_directions as t

db = t.evidence(Path("artifacts/experiments/tooth-directions"))
task = t.problem(db)
best = t.solve(task, positive=40)
print(best["word"], best["positive"]["rms"], best["negative"]["rms"])
# The combined RMS in evaluate always gives the signs equal weight.
print(t.evaluate(task, "0000000000100000")["combined"]["rms"])
```

The digits in a drawing correspond to cuts 451, 707, 835 and 899 in that order. Set `period` to 1 to require identical teeth or to 2, 4 or 8 for a short repeat. Set `per_pitch` to 16, 32, 64, 128 or 256. The full search uses all assignments except the 17,619 balance exclusions. Restricting it to the 27,851 candidates for an uncertain mix could miss a winner when the positive share is known.

```python
from fractions import Fraction

spans = list(t.original.rows(db, "changes", "search"))
assert t.selection(spans, 16, 40) == best["word"]
print(t.selection(spans, 16, Fraction(111, 2)))  # 55.5%
print(t.choose.decision(t.shortlist(db))["leaders"]["balanced"])
```

For one of the measured drawings, read the signed **full-gear** errors at the new angles. Rows follow the input shaft’s advance. The two columns are the positive and negative loads. Each tick is 0.001 pN nm. The summary gives RMS and peak in pN nm and counts stops separately.

```python
roster = t.roster(db)
for offset in (0, -50, 50):
    data = t.direct(db, "quarter", "0000000000100000", offset, index=roster)
    print(offset, t.results.summary(data[:, 0]), t.results.summary(data[:, 1]))
```

## Did a single tooth still help on new angles?

**Yes, by a very small amount.** At the original spacing, changing one tooth reduced the RMS error at both ends of the specified 40–60% interval. At 40% positive load the error fell from 173.568693 to 173.568477 pN nm. The difference, **0.000216 pN nm**, is smaller than the 0.001 pN nm rounding increment for one reading. The average uses thousands of readings. The ordering is exact on that rounded table, but the small gap makes a physical advantage uncertain.

The entries below are percentage changes from repeated cut 0 at the same spacing and mixture. Negative means less RMS error. Every starting angle is new to both the search and the earlier midpoint check.

| Spacing | Single edit at 40% | At 50% | At 60% | Seven edits at 40% | At 50% | At 60% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 8.145 nm | −0.000135% | −0.003867% | −0.007640% | −0.383970% | −0.195844% | −0.006004% |
| 8.150 nm | −0.000124% | −0.003837% | −0.007589% | −0.321127% | −0.142406% | +0.037892% |
| 8.155 nm | −0.000087% | −0.003782% | −0.007515% | −0.251272% | −0.083206% | +0.086322% |

Moving the shafts closer by 0.005 nm made the seven-edit design competitive across this whole interval. At the other two spacings it still beat the single edit for equal shares but lost even to the repeated cut at 60% positive load. Neither challenger improved both pure directions. This is a comparison of mixtures of stationary loads. It does not measure the transient when a moving gear reverses.

All 73,728 [direct readings](../reports/reversible-trials.json.gz) resolved and agreed across two passes on the Spark. The [complete results](../reports/reversible-teeth.json) include signed errors, exact squared-error ratios and comparisons against both reference choices.
