# How many parts of a gear should share a load?

A gear bent by [39.61–39.69 millidegrees](reinforce.md#how-much-material-did-the-lightest-pass-need) with its outer rim held together. When we freed the rim and [pushed on just one eighth](rim-arcs.md#what-changed-when-we-released-the-rim) at a time, it moved by **118–165 millidegrees**. The brief asks for 20–40. Is it enough to distribute the force more widely, while leaving every atom of the outer rim free?

Keep the three earlier drawings. Hold the same hub carbons. Give each drawing the same **nominal torque of 1,000 pN nm** in each direction. Now vary how we apply the force. The [main test](../configs/shared-load.json) is equal sharing over all eight sectors of the reinforced follower. We also test the parent before reinforcement and the earlier, slightly heavier design.

[Explore the sector loads and the measured limits](../examples/assembly/sharing.html). Select a gear, distribute the torque and check the results for each direction. The figure below shows the predictions at 1,000 pN nm.

[![Top views of the reinforced H16 with one sector, all sectors, or the four selected sectors loaded. Their projected responses are 165.23, 108.05 and 97.80 millidegrees.](../examples/assembly/sharing.png)](../examples/assembly/sharing.png)

*The same 9,170 atoms in all three views. Orange carbons receive the load, the central gray carbons stay fixed, and the arrows indicate the sense of the applied torque. These are predictions from separate pushes at ±500 pN nm. The drawing shows the original coordinates.*

## Read the whole rim after pushing on one part

Earlier we recorded every atom at both signs of 500 and 1,000 pN nm. The first score used each sector's own response. We can also read the movement of the other seven sectors during the same push. For each pair of sectors, multiply the measured displacement of each carbon on the receiving sector by its unit load vector and add those dot products. This measures the displacement along a hypothetical push on that sector. A tangential translation can contribute to it even if the rim hardly turns. We will fit an overall translation and rotation and report what remains.

One column of eight numbers describes a push at one place. Subtract the negative result from the positive at 500 pN nm. This gives the response over a range of 1,000 pN nm. Repeating for the eight places gives an eight-by-eight matrix $C$. If responses add linearly, the predicted motions at all sectors are $Cw$, where $w$ lists the eight fractions of the total torque. The displacement in the work done by the combined forces is the weighted average $w^T Cw$. For example, an equal split between sectors 0 and 4 uses their average movement, including any effect each push has on the other side.

We know from the original test that doubling a load changed single-sector stiffness by less than 0.15%. That observation concerns the diagonal of the matrix. We will check the rest, including the extent to which interchanging the force and the reading changes each response. Only the smaller loads will be used to select the allocation.

## Apply simultaneous forces

| Layout | Distribution of nominal torque |
| --- | --- |
| Opposite | Half to sector 0, half to sector 4 |
| Cross | A quarter to sectors 0, 2, 4 and 6 |
| Uniform | An eighth to every sector |
| Four | Choose up to four sectors and their shares, requiring zero net force |
| Eight | Choose up to eight sectors and their shares, requiring zero net force |

To select shares for the last two layouts, try every subset of sectors. Take the most resistant distribution predicted by the smaller loads, requiring nonnegative shares and canceling the net force in the plane. Two equal pushes on opposite sides need not cancel exactly on this atomic drawing. Breaking symmetry earns no extra credit. We will also report how far resistance could increase without the force constraint, within the same linear approximation.

Freeze these allocations and their predicted motions before applying the new loads. Relax each system again under the simultaneous forces. Report actual torque and local motion across **all** sectors, including the ones with no applied force. Neither sign may miss the deflection band or the original numerical and contact checks. On removing each load, every site must return to within 0.01 Å and the energy to within 0.00001 eV of the unloaded reference.

This experiment lets the investigator choose how to spread a load. A real mechanism would need contacts that deliver it. A design that takes several opposing pushes might need extra gears, additional input energy or more room. Those costs belong in an eventual machine comparison.

## Where did the movement come from?

For the reinforced follower under a single nominal 1,000 pN nm load, the mean reading in the applied direction was 141.96 millidegrees across eight sectors and both signs. Fit a common in-plane translation and a small rotation to the displacements of all the carbon sites used by any of the eight forces. Give each site equal weight and use its position at the relaxed zero as the lever arm. Project the fitted motion and the remaining displacement onto the original unit force at the loaded sector.

| Part of the reading | Average contribution, mdeg |
| --- | ---: |
| Rotation | 107.96 |
| Translation | 21.65 |
| Motion left after the fit | 12.35 |

Even the fitted rotation contributed far more than the 40 millidegree ceiling. The physical interpretation of the contributions depends on the set of sites in the fit. These numbers divide up the displacement reading, not the stored energy.

## Which sectors did the calculation pick?

**When allowed up to eight sectors, the optimizer chose four on every gear.** It chose sectors 1, 2, 5 and 6 on all three drawings. These are two pairs of neighboring sectors on opposite sides. The fraction assigned to each depends on the body. For example, the reinforced gear gets about 23.84%, 25.91%, 27.53% and 22.73% respectively, rounded separately. The fixed cross instead pushes on sectors 0, 2, 4 and 6.

The [frozen predictions](../reports/shared-load-plan.json) below give the expected reading in millidegrees at a total of 1,000 pN nm. They use the responses to single loads at half that magnitude. The first three columns are fixed assignments. The last two use selected force-balanced weights. The results for four and eight are the same selected load on each body. The trial includes both to check that they agree.

| Follower | Opposite | Cross | Uniform | Up to four | Up to eight |
| --- | ---: | ---: | ---: | ---: | ---: |
| Parent | 136.55 | 116.44 | 114.42 | 102.97 | 102.97 |
| Reinforced | 128.62 | 110.16 | 108.05 | 97.80 | 97.80 |
| Previous lightest pass | 114.50 | 97.75 | 96.03 | 87.25 | 87.25 |

At half load the largest difference between a push and reading in the reverse order was 0.237 millidegrees when scaled to the full torque. The largest change between the two estimates of any matrix entry from the two amplitudes was 0.254 millidegrees. All three symmetrized half-load matrices were positive definite. Even dropping the net force requirement, the [lowest predicted reading](../src/atompile/shared_load.py) on the reinforced body was 97.53 millidegrees. A failure of the equal eight-way split is the prediction. [Read the simultaneous atomistic check](#how-well-did-the-predictions-travel).

## How well did the predictions travel?

**The choice of sectors mattered more than using all eight.** On the reinforced gear the four selected sectors cut peak deflection by 9.57% relative to the uniform split. Neither reached the 20–40 millidegree target. With uniform sharing the primary drawing moved 107.82 millidegrees in the positive direction and 108.14 in the negative direction. The same four sectors also improved on a fixed cross by 12.43 millidegrees.

Each entry is the larger reading along the applied load out of two directions, in millidegrees. The last column shows how far the most mobile individual sector moved with the selected load. It can exceed the weighted reading.

| Follower | Opposite | Cross | Uniform | Selected four | Largest sector with selected four |
| --- | ---: | ---: | ---: | ---: | ---: |
| Parent | 136.51 | 116.47 | 114.47 | 102.95 | 115.68 |
| Reinforced | 128.62 | 110.22 | 108.14 | 97.79 | 106.99 |
| Earlier lightweight | 114.48 | 97.77 | 96.08 | 87.22 | 97.99 |

The two passes agreed on [all 30 pushes](../reports/shared-load.json) and [their releases](../reports/shared-load.json.gz). The four- and eight-sector searches gave the same answers at every measurement, leaving **12 distinct assignments** across the three gears. Counting the repeats of those assignments as planned, the mean absolute prediction error was 0.078 millidegrees. The worst error was 0.231. Absolute torque after relaxation ranged from 972.24 to 992.10 pN nm. All 30 cleared the contact and convergence tests, all missed the band on the high side, and all returned. The largest displacement left after release was under one millionth of an ångström.

For a design brief this leaves two separate questions. [How much torque can the current design carry](rim-thresholds.md) with these forces? What would we have to change in the gear itself to carry more? The four-sector solution optimizes one particular loading arrangement. It assumes the contacts exist and imposes no cost for providing them.

## Reproduce the predictions

The two passes read independent copies of the [original 195 states](rim-arcs.md#repeat-on-a-compatible-build). They visit designs, loads and subsets in opposite orders. For each allowed set of sectors solve the quadratic on the plane defined by the sum of shares and, when required, the two zero-force constraints. Keep strictly positive solutions. The smaller subsets cover boundary solutions. Resolve numerical ties by fewer contacts then sector number. Record fractions in billionths and check their actual force after rounding. The fractions sum to one exactly in these integer units.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
plan=eb8e2019bef4780cac8a7c78d81fe942179080fdfd345e606d6aac237c0ac987
python scripts/workshop/shared_load.py --check "$plan"
# If STATES was the directory containing first/ and second/ for the original rim test,
# it needs to be named rim-arcs under the directory supplied below.
python scripts/workshop/shared_load.py --root "$(dirname "$STATES")" --verify
```

Use `--record` on a fresh path to generate the report. The first command above only needs the published files and checks the diagonal responses, assignments and predictions. The detailed [response calculation](../src/nanollm/workshop/shared_load.py) uses all the atomic measurements.

## Test a selected layout

Use the [original projected bond method](sector-flex.md#how-does-the-reference-respond) and both directories of starting positions from the local test. Each job loads its own verified copy of the common initial zero. Recompute its forces and energy before using it. Then push and release separately in each direction. The second pass uses the other copy of the starting state and reverses the job list and force signs.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
job=scripts/workshop/shared_cycles.py
set -- --plan "$plan" --root "$SHARED" --starts "$STATES" --library "$LIBRARY"
python "$job" measure "$@"
python "$job" repeat "$@"
python "$job" pack "$@" --verify
python "$job" check --plan "$plan"
```

Supply a new directory under `SHARED`. Use `pack --record` before verification to generate new result files in a checkout without them. Use only the last command to check published figures from the scalar records. The [state check](../src/atompile/shared_states.py) recovers the net force, moment and work from the full arrays. After release, compare each site with the common zero in the same order. A stopped calculation cannot pass.

## Can any distribution satisfy the brief?

**In this linear model, none can.** Even if the shaft can carry a lateral force and all eight contacts are available, the best predicted response on the stiffest of the three drawings is 87.13 millidegrees at 1,000 pN nm. The maximum allowed is 40. The calculation assumes each sector pushes in the driving direction or contributes nothing.

How far could the load increase before crossing that ceiling? Scale each reading in proportion to the nominal torque. The table gives the lowest deflection at 1,000 pN nm and the largest whole number of pN nm predicted to put the response inside the 20–40 millidegree band. The force-balanced result requires zero lateral resultant on the original drawing.

| Follower | Minimum, mdeg | Limit, pN nm | Force-balanced minimum, mdeg | Force-balanced limit, pN nm |
| --- | ---: | ---: | ---: | ---: |
| Parent | 102.66 | 389 | 102.97 | 388 |
| Reinforced | 97.53 | 410 | 97.80 | 409 |
| Earlier lightweight | 87.13 | 459 | 87.25 | 458 |

These estimates use the signed 500 pN nm measurements. Replacing them with the single-sector responses at 1,000 pN nm gives the same six integer limits. Allowing an unbalanced force buys one extra pN nm on each gear. The reinforced follower would need the shaft to take about 25.5 pN of lateral force at the original 1,000 pN nm to reach the unconstrained minimum.

<details>
<summary>How can we rule out a better choice among infinitely many splits?</summary>

For a load distribution $w$ the response is $w^T Cw$. Replacing $C$ by its symmetric part $S=(C+C^T)/2$ preserves that number. Use the decimals in the released matrices as exact fractions. The [independent calculation](../src/atompile/rim_bounds.py) checks positive pivots throughout symmetric elimination, so $S$ is positive definite.

Write the constraints as $Bw=b$. The first row adds the shares to one. Two optional rows cancel the net x and y force. Take the four selected sectors as a guess. Solve for the shares on those sectors along with multipliers $u$ that make $q=Sw-B^Tu$ zero there. Check that the shares are positive on the four sectors, the constraints hold and every other entry of $q$ is nonnegative. For any other permitted split $v$, the excess response is

$$
v^TSv-w^TSw=(v-w)^TS(v-w)+2q^Tv.
$$

Both terms are nonnegative. The first is positive for every different split. This certifies the unique minimum for each fitted matrix. The [twelve calculations](../reports/shared-load-bounds.json) include the exact shares, multipliers, unused-sector residuals and values at both consecutive loads. Run `python scripts/workshop/rim_bounds.py --verify` to check the arithmetic.

The guarantee concerns the stored response matrix. It cannot rule out nonlinear behavior in the full atomistic model. At a boundary a fraction of a millidegree can change the answer. [The boundary trial](rim-thresholds.md#which-signs-actually-passed) confirmed the crossing for two gears. On the reinforced gear one direction exceeded the target at 409 pN nm.

</details>
