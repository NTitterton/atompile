# Can we reach the stiffness target by removing more material?

**Below 118,081.240 Da for the pair, no cut in this family can keep 80% of the reference spring score.** This is a necessary mass of at least 86.61% of the 136,335.168 Da starting pair. We can rule out plans that require 80% retention at 85% mass before trying to build a shape. There is still room to search at 90% mass.

This is a bound on a **carbon spring model**. It says nothing definitive about the atomistic force field, a different type of gear or the torque of a moving machine. The [six shapes with measured twists](body-topology.md#did-updating-the-map-help) all kept less stiffness in the atomistic simulation than their spring scores suggested.

| Pair mass at most | Maximum possible spring score, Å² or less | Fraction of reference, at most | Can this rule out 80% retention? |
| ---: | ---: | ---: | --- |
| 90% | 431.662 | 88.26% | No |
| 87% | 396.552 | 81.08% | No |
| 86% | 382.442 | 78.20% | Yes |
| 85% | 367.409 | 75.12% | Yes |
| 80% | 271.830 | 55.58% | Yes |

We rounded the upper bounds **up**. At 90% mass the [first six site searches](body-topology.md#six-designs-selected-for-the-twist-test) reached just over 79.08% in the spring model. A [later exchange of carbon chains](material-swaps.md#did-either-ordering-reach-80-in-the-spring-model) produced a legal cut with over 80.10%. That places the best attainable spring fraction **between 80.10% and 88.26%**. The lower end comes from one actual construction, rounded down.

We first tested the method at 80% and 90% of the initial mass, then added three intermediate budgets and repeated the calculations. For a given budget the proof covers every permitted set of missing carbons, including those that a particular search algorithm would never propose. The 87% calculation gives the strongest lower limit on the mass needed for 80% stiffness.

## Why this applies to all permitted cuts

We keep the S8 driver and the [original tooth-edited H16](body-topology.md) as the source of the carbon sites. A candidate can delete any allowed sites and cap the broken bonds. It cannot move the surviving carbon centers, change the hub and rim constraints or add new carbon bonds. This is exactly the setting for the [spring prediction](body-response.md#what-the-score-means). The AIREBO relaxation uses a different energy and permits atomic motion.

There are 3,100 editable carbon sites. Checking one subset after another would miss almost all possibilities. Instead, fix **one trial displacement** of the full drawing that respects the hub and rim. Keep that displacement on the surviving sites of every candidate. Each candidate can only score lower when it relaxes its free displacements to minimize its energy.

For a unit twist, each spring contributes its stiffness times its squared extension, with no factor of one half in the score. Deleting material removes terms from this sum. We need to show that cutting enough mass always removes at least a certain amount of the sum, even when neighboring cuts share springs.

### Account for the mass of hydrogen

Let $r$ count deleted carbons and $d$ count carbon bonds that disappear. Count a bond between two deleted sites once. Each carbon has four neighbors and each hydrogen caps one carbon. The number of hydrogens is four times the carbon count minus twice the number of carbon bonds. The saving $B$ in integer millidaltons is therefore

$$
B = 16{,}043 r - 2{,}016 d.
$$

The carbon mass is 12,011 mDa and hydrogen is 1,008 mDa. The subtraction accounts for the additional caps exposed by the cut. We checked the formula against the generated atom lists.

### Put a limit on overlapping cuts

For each spring record which editable sites would make it disappear. For a direct bond either endpoint suffices. For a second-neighbor link include its endpoints and its intermediate carbon if the path is unique. There are 36 second-neighbor pairs with more than one two-bond path. For those we only count the endpoints. Omitting a possible loss can only weaken this bound.

Use an integer scaling factor $S=2{,}000{,}000$. Let $U$ be the sum of the full drawing’s scaled terms, each rounded **up**. Choose an integer price $p$ and allocate nonnegative integer amounts from sites to the springs that would disappear if we removed them.

- Each editable site allocates at most $p$.
- A spring receives at most its scaled term rounded **down**. For a direct carbon bond add an allowance of $\lfloor 2{,}016p/16{,}043\rfloor$ to this limit.

Let $F$ be the total allocated and $N=3{,}100$. Sites that remain can account for at most $(N-r)p$ of the total. **Everything else must be on springs that disappear.** If the unscaled lost spring contribution is $L$, the second rule then gives

$$
F-(N-r)p \leq S L + \frac{2{,}016p}{16{,}043}d.
$$

Substituting the mass formula gives an upper bound for any relaxed score $K$ with saving at least $B$.

$$
K\ \leq\ \frac{U-\max(0,F-Np+pB/16{,}043)}{S}.
$$

For positive $p$ we can also solve this inequality for the maximum saving compatible with a target $K$. Use the strongest of these necessary limits. They do not guarantee that a working design exists at the boundary.

### Find a useful bound and check it separately

We use [maximum flow](../src/nanollm/workshop/body_limit.py) to find the allocations. At a given price the cut separates a set of sites and the springs those sites would remove. We use different prices to bracket the requested saving. We combine the resulting removal patterns fractionally and solve a weighted elastic problem to suggest another trial displacement. Up to 64 trials per budget were allowed. Conditioning uses a minimum weight of 0.001 during this search only.

A trial displacement is a mathematical test. Its associated removal pattern can be unbalanced or disconnected. The [checker](../scripts/workshop/body_limit.py) needs no assumptions about the quality of this search or whether the computed flow is maximal. It reconstructs every term and all limits from the witness. A poor choice gives a weaker bound.

- The mobile displacement components are integers in units of $2^{-22}$ Å per radian. The hub stays fixed and the rim follows the derivative of an exact rotation at zero angle.
- Treat the stored floating-point coordinates as exact binary fractions. For each link with separation $x$ and relative displacement $u$, compute $(x\cdot u)^2/(x\cdot x)$ with integers, divide by four for a second neighbor, scale and round outwards.
- Check the allocations and the mass inequality before converting to decimal for display. The reference for percentages is the previously recorded **489.1174024 Å²**. The absolute bounds use no numerical estimate of a reference minimum.

## Reproduce the calculation

The first command checks the [reported limits](../reports/body-limit.json) from the [integer data](../reports/body-flows.json.gz) on a CPU without solving a flow problem or relaxing a spring. The second repeats the original search. It can depend on sparse linear algebra and flow tie breaking. We repeated the calculations on the same Spark.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/workshop/body_limit.py --check
python scripts/workshop/body_limit.py --verify
```
