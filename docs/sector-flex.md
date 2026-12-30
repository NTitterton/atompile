# Does pushing on one arc of the gear change which shape wins?

The [Sectors players](sectors.md) choose between ways of moving a few carbons, trained on spring calculations. When a few teeth carry the load, the spokes beneath them may matter most. The earlier [atomistic twist](body-response.md) forces the rim to rotate as a single ring. It could miss local weakness. This check lets the rim flex and every hydrogen relax.

## Which shapes and loads?

Take one evaluation parent from each of the six original searches. The [selection](../scripts/workshop/select_flex.py) chooses the smallest SHA-256 of the seed `2731801`, a single space and the menu ID, encoded in UTF-8. It uses no stiffnesses or player actions. Compare the parent with all six equal-composition edits. Use two **opposite** 45° sectors on every member of that group, pushed one at a time.

| Parent | Parents available | Sector indices | Pair mass, Da | Carbon sites in follower |
| --- | ---: | --- | ---: | ---: |
| fixed.240317.0420 | 98 | 0 and 4 | 122,103.554 | 6,606 |
| fixed.240318.0348 | 87 | 1 and 5 | 122,698.226 | 6,654 |
| fixed.240319.0488 | 53 | 2 and 6 | 121,789.252 | 6,580 |
| updated.240317.0412 | 5 | 3 and 7 | 122,404.084 | 6,628 |
| updated.240318.0134 | 75 | 0 and 4 | 122,383.924 | 6,628 |
| updated.240319.0164 | 122 | 1 and 5 | 122,203.419 | 6,617 |

All 42 [drawings](../reports/sector-flex-plan.json) are distinct. Their supports, load sites and force vectors matched exactly. All use the tooth-edited H16 from Tom Moore’s [Diamond Machine Parts](https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3). Pair mass includes the S8 driver. Only the H16 follower is present in the force calculation.

## What is stiffness when the rim can bend?

Start from the drawing. Hold the 1,587 carbon sites within 10 Å of the axis at their original coordinates. On the rim at radii of at least 40 Å, distribute a tangential force over the carbon sites in one arc. Use the original positions to calculate the same unit-moment field $f$ as in [the spring problem](sectors.md#how-is-one-sector-measured). This gives 190 to 250 loaded sites, depending on the arc. The sector also exerts a net sideways force.

First relax at zero load. Call this geometry $y_0$. At a nominal torque $T$, start again from $y_0$. Apply constant forces in the original directions. Record the actual moment after deformation too. The dimensionless displacement is

$$
q(T)=\sum_i f_i \cdot (y_i(T)-y_{0,i}).
$$

This is a small angle in radians for a purely rotational motion about the original axis. It also measures local bending or translation. The work done by applying these forces along the displacement from the relaxed shape is $Tq(T)$. The [solver](../src/nanollm/workshop/sector_forces.py) minimizes the AIREBO energy minus this work after converting to eV. A graph-based change of coordinates helps the optimizer and contributes no energy.

For magnitudes 500 and 1,000 pN nm, [compute](../src/atompile/sector_flex.py) the slope between the two equally large opposing loads.

$$
K(T) = \frac{2T}{q(T)-q(-T)}.
$$

Compare an edit to its parent at each amplitude by $K_\text{edit}/K_\text{parent}-1$. In a purely linear response, twice the sum of changes in stored energy equals $T(q(T)-q(-T))$ and the two slopes are equal. We keep both departures from linearity. An energy mismatch may reflect nonlinear response or a transition between different relaxed shapes. Numerical convergence and structural damage get separate checks.

The two sectors can expose a bad trade. Passing both cannot establish that the other six pass. This exercise checks the spring approximation on a small, balanced panel of related bodies. It does not revise the original test score.

## Reproduce the drawing list

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python scripts/workshop/select_flex.py --verify
```

The [selection code](../src/nanollm/workshop/flex_panel.py) hashes the coordinates and normalized forces separately. It checks the composition and exact carbon indices after rebuilding every variant. The selection repeated on the Spark.

## How does the reference respond?

The unthinned tooth-edited H16 is outside the 42 drawings. We tried both numerical methods on this control with sector 0 loaded. We ran them twice each on the Spark.

- With a [simple graph metric](../reports/sector-reference.json), all five final refinements stopped after 512 steps. Force norms ranged from 0.00000201 to 0.00002563 eV/Å. These results are unresolved.
- With the [projected bond metric](../src/nanollm/workshop/sector_metric.py) all [five final refinements](../reports/sector-refined.json) reached the same $10^{-6}$ eV/Å target in 71 to 83 steps. The metric weights first-neighbor radial changes by 28 and second-neighbor changes by 4, with 0.01 times an isotropic term for conditioning. It includes hydrogens. It changes the optimizer's steps, leaving the same atoms, potential, applied forces and allowed motion.

| Nominal magnitude, pN nm | Actual positive moment | Actual negative moment | Secant, pN nm | Relative energy discrepancy |
| ---: | ---: | ---: | ---: | ---: |
| 500 | 486.112 | −486.087 | 1,362,704 | 0.00000233 |
| 1,000 | 972.250 | −972.147 | 1,362,641 | 0.00002834 |

Actual moments use pN nm and the deformed positions. Each load produces about **97.22% of its nominal moment**. A fixed force stays aligned with the original tangent even when a tooth moves. The two secants differ by about 46 parts per million. The energy discrepancy is twice the summed energy change divided by the work difference, minus one.

**The path to equilibrium matters.** The two unloaded calculations finished about 0.242 eV apart, with the projected metric lower. The lists of close pairs differed. The first result missed the convergence target, so it cannot serve as a second measurement of the stiffness. A small final force alone cannot establish that we found a unique minimum. We use the projected metric for the entire new panel and preserve both control runs.

## When does an edit pass?

The [measurement rules](../configs/sector-flex.json) require a final successful refinement at every point of both the parent and the edit for the arc being compared. The two arcs share the same zero for each drawing. We check the force residual, total force, moment, support balance, bond distances, inner contacts and sensitivity to a fresh force calculation. Keep failed calculations and damaged drawings as unavailable comparisons. Rebuild the work and forces from the coordinates in the original site order in a [separate check](../scripts/workshop/check_flex.py).

Use the same **2,000 parts per million** target as Sectors. Count a pass only if the increase reaches this level at **both** magnitudes. Count a miss if neither reaches it and a mixed result if exactly one does. We keep all 72 edit and arc pairs in the denominator. For each designer we also ask whether its chosen edit passes on both arcs of a given parent. The learned policies use all three seeds equally. The random comparison uses all six edits equally.

### Repeat the measurements

The scripts take a serial [LAMMPS build and potential](bevel-flex.md#reproduce-the-comparison). Use the shared library from that build for `LIBRARY`. The calibration reports bind the exact library and source files. The first reference command is expected to reproduce an unresolved result.

```sh
python scripts/workshop/flex_reference.py --library "$LIBRARY" --verify
python scripts/workshop/flex_conditioned.py --library "$LIBRARY" --verify
```

For the full panel use the SHA-256 digests of the original Sectors choices and spring report. The [measurement process](../scripts/workshop/sector_flex.py) receives all seven drawings in each group, with no indication of which a given player chose. Keep the state files until after both passes and the audit.

```sh
SPEC=3c77e2d4a4d52d2739e4e57e8c788fcc61c5498872781c82e3a79c5e402c4036
CHOICES=$(shasum -a 256 reports/sector-choices.json | cut -d' ' -f1)
SPRINGS=$(shasum -a 256 reports/sectors.json | cut -d' ' -f1)
set -- --specification "$SPEC" --choices "$CHOICES" --springs "$SPRINGS"
for root in runs/sector-flex runs/sector-second
do
    python scripts/workshop/sector_flex.py "$@" --root "$root" --library "$LIBRARY" --workers 2 --record
done
python scripts/workshop/compare_flex.py "$@" --first runs/sector-flex --second runs/sector-second --record --output runs/sector-comparison.json
python scripts/workshop/check_flex.py "$@" --library "$LIBRARY" --record --audit runs/sector-audit.json
```

Use separate, initially empty directories. During the first attempt to repeat in place, two records in the original panel had a solver stop for excessive displacement or invalid coordinates. One stopped at zero load, the other after five stored points. The old in-place verifier required an endpoint file **before** repeating a calculation. It stopped at the first absent file. A failed step has no such file.

We kept the first pass unchanged. The [comparison](../scripts/workshop/compare_flex.py) accepts the original panel only if a fresh second pass gives identical inputs, records and every stored state byte for byte, including any partial sequences. It rejects a link to an earlier result or an extra endpoint. Only then does it record completion for the original audit. A stop in either sequence still counts as an unavailable drawing. No solver or tolerance changed.

The [grader](../scripts/workshop/flex_report.py) uses the recorded measurements, audit and original Sectors decisions. It needs no simulator or model. Use `--record` with new reports and `--verify` for existing ones.

## Can the same gear settle into two states?

Yes, under these numerical conditions. We [resumed the stalled reference](../scripts/workshop/flex_minima.py) at **zero** load with the projected bond metric. Finishing relaxation moved no atom more than 0.000009 Å and lowered the energy by only $1.7 \times 10^{-9}$ eV. Both sequences now meet the same force target. They still finish **0.24208 eV apart** at zero load. The higher-energy state has the stiffer response in sector 0.

| Start for the projected metric | Secant at ±500 | Secant at ±1,000 |
| --- | ---: | ---: |
| Original drawing | 1,362,704 | 1,362,641 |
| Previously stalled zero | 1,396,516 | 1,395,628 |
| Difference relative to the first | +2.481% | +2.421% |

The [new measurements](../reports/sector-minima.json) use pN nm. Each of the four loaded calculations starts from its own path’s finished zero. We checked both branches twice on the Spark, matching stored positions and forces, with a fresh force calculation in the original atom order. We did not continue any of the four stalled **loaded** results.

The same drawing has **40 carbons and 81 hydrogens** more than 0.5 Å apart between relaxed states, with the hub fixed. The largest carbon displacement is 0.6965 Å. The two states each satisfy local force balance, which does not establish a global minimum. No time evolution or thermal sampling connects them here.

The difference in measured stiffness exceeds twelve times the threshold for a successful edit. This one control does not tell us whether a paired comparison cancels the effect. It does make a second starting state worth checking before attributing a small change to an edit. We keep the original 42-drawing comparison tied to the direct path.

Use a fresh directory to regenerate the states, then repeat against the committed report.

```sh
python scripts/workshop/flex_minima.py --library "$LIBRARY" --root runs/flex-minima --record --out runs/flex-minima-new.json
python scripts/workshop/flex_minima.py --library "$LIBRARY" --root runs/flex-minima --verify
```

We [fixed a second relaxation](sector-restarts.md) for the six original parents and the first letter of each shuffled menu. It asks whether absolute stiffness changes cancel when we compare an edit to its own parent. Both arcs count.

## Did the spring winners also pass with a free rim?

Of 36 edits, **seven** reached the 0.2% improvement target on both opposite arcs at both amplitudes. The spring calculation predicted fifteen two-arc passes. Just **three** of those passed in AIREBO. Four of the seven successful edits missed the spring target on both arcs. Two predicted successes could not be resolved at all. Six related parents are too few to treat this as a general transfer rate.

With each arc counted separately, the [paired comparisons](../reports/sector-flex.json) were as follows.

| Spring prediction at that arc | Passed both loads | Missed both | Passed one load | Unavailable | Total |
| --- | ---: | ---: | ---: | ---: | ---: |
| Improvement ≥0.2% | 14 | 14 | 1 | 4 | 33 |
| Below target | 12 | 24 | 3 | 0 | 39 |
| Total | 26 | 38 | 4 | 4 | 72 |

Two independent Spark runs [matched](../reports/sector-flex-repeat.json) all 365 stored states byte for byte. The [force audit](../reports/sector-flex-audit.json) includes the incomplete sequences. The solver stopped at zero on `fixed.240318.0348.A` and after five saved points on `fixed.240317.0420.F`. Neither earns credit at either arc. In the other 68 comparisons, the sign of the spring change agreed with the measured sign 40 times at 500 pN nm and 36 at 1,000. The mean absolute differences in the predicted and measured **changes** were 7.16 and 7.29 percentage points respectively.

### Did the player choices transfer?

In the original option order, six parents give six decisions per seed. The learned branches have three seeds each. We count how many times the chosen edit passes on **both** arcs. The uniform comparison averages all six actions for each parent.

| Designer | Spring | Free rim |
| --- | ---: | ---: |
| Unchanged GPT-OSS | 1/6 | 1/6 |
| Supervised | 10/18 | 4/18 |
| Uniform tester training | 9/18 | 3/18 |
| Self-play | 9/18 | 3/18 |
| Ridge | 5/6 | 1/6 |
| Uniform over edits | 15/36 | 7/36 |

The two game-trained branches chose the same six letters under all three seeds. Their three successes are repeated selections of the **same edit** on one parent. The [reordered prompts](sectors.md) changed the spring count for self-play to 15/18 and left the free-rim count at 3/18. This small panel supplies no evidence for a practical advantage from self-play. Its two opposite arcs do not replace the eight-sector spring score.

### Where is the response least like a spring?

Of 80 usable pairs of drawing and arc, 13 changed their secant by more than 2% between amplitudes. Of the 160 signed pairs of endpoints, twelve differed by over 10% from the harmonic energy relation. Eight had a **negative** sum of internal energy changes relative to the unloaded state. This can happen if relaxation under force takes the atoms into another region of the energy landscape. The endpoints alone cannot establish the path.

Each of the twelve large energy discrepancies occurred in the first or third fixed search. We kept all resolved cases in the original comparison. The [unloading test](rim-recovery.md#did-the-energy-check-give-a-warning) found that all twelve positive members of those pairs failed to return. All twelve negative members returned.

The [new tests](../tests/test_flex_panel_results.py) recompute both-arc counts, all measured comparisons and the separate [second relaxation](sector-restarts.md#what-changed-with-the-initial-state) from the corresponding response files.
