# Where would a few extra atoms help?

The two closest [Regrow misses](regrow.md#how-close-did-the-repairs-come) met every recovery requirement. Each pair weighed 113,514.414 Da, including the driver. The worst measured deflections were 40.407 and 40.438 millidegrees. At 1,000 pN nm the upper limit was 40. The [lightest previous pass](lighter-gears.md#how-light-was-the-best-passing-pair) weighed 115,154.128 Da. We have room to add a little material and still beat it. How much of the 1,639.714 Da gap do we need?

The [protocol](../configs/reinforce.json) takes these two known failures from one family. One came from a supervised GPT-OSS player, the other from two engineering rules that chose the same final drawing. The new search is an engineering method. It gets more spring evaluations than any original player and knows the two starting outcomes. Do not add the follow-up to the original model scores.

## How can a hollow gear grow?

Keep the axle, driver and working teeth fixed. Allow only reversible changes at the exposed edges of holes in the H16 follower. A short chain of n carbon sites replaces n inward-pointing caps. Once the chain is back, finish all carbon valences with hydrogen. The net change is n carbons, two hydrogens and 2n−1 carbon bonds. For a chain of six sites that costs **74.082 Da**. Check the actual composition of every feasible drawing.

A step may also restore two chains at once. They cannot share any site, edge or carbon neighbor. Each has to be removable again. Balance the finished pair of changes together. This can reach shapes that would become unbalanced if edited one side at a time. The finished follower still needs a connected lattice, suitable cap clearance and a change of lateral mass center of at most 0.05 Å.

We first checked the inventory on the known misses without solving a new child's stiffness. The first had 425 potential exchanges, 59 open chains and 1,677 separated pairs. The second had 475, 64 and 1,976 respectively. Those counts precede geometry, mass and balance checks.

## What determines the order of changes?

Use two branches on each parent. In one, start growing immediately. In the other, first try up to 18 rounds of [equal-mass exchanges](material-swaps.md). In each exchange round order the moves by their estimated spring improvement. Try at most 18 feasible candidates and accept the best strict increase. Stop exchanging when none improves.

During growth rank each possible addition by the estimated gain in the [whole-rim spring score](body-response.md) divided by its added mass. In each round evaluate at most six feasible single chains and six feasible pairs. Keep the best positive measured improvement per unit mass across the two groups, then regenerate the openings. Compare exact ratios of integer increments in 0.0000001 Å² and millidaltons. Break ties by carbon indices. Stop at the first round with no improvement or at 60 rounds.

The estimate holds every old displacement in place and lets each new chain relax. The new chains in a pair are far enough apart to make their added spring energies independent at these fixed displacements. The complete spring calculation can only lower the energy by allowing more sites to relax. We can therefore skip a candidate if even its estimate plus 0.00001 Å² would lose. Check this bound at every solve. The per-round limits and greedy acceptance rule leave plenty of scope for better designs.

## What counts as progress?

Measure the last accepted drawing within each cumulative budget of **0, 100, 200, 300, 400, 550, 750, 1,000, 1,250 and 1,500 Da** over the original mass. Keep the same drawing in several slots if necessary. The zero allowance compares each original gear with the result of the exchange phase. Fix all 40 slots and repeat the search before measuring any new shape with AIREBO.

Each distinct gear gets two signed load and release cycles, repeated on the same Spark. Use the [original compliance limits](compliance.md#the-design-brief) including the 0.5° angle guard. Unresolved measurements stay in the results and cannot pass. Count a mass improvement only for a measured, recovered design. List each branch's lightest pass and the lightest overall. This is a static check of a single isolated follower at zero temperature. It does not test rolling contact.

## Reproduce the decisions

A checkout with the [pinned study reports](../configs/reinforce.json) can rebuild the menus and scores. For a new run first use `--record` in a directory with no existing outputs. For a published run the following commands recompute both parent searches.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/workshop/reinforce.py --workers 2 --verify
```

The [search](../src/nanollm/workshop/reinforce.py) checks chemistry and carbon site identities. The separate [replay code](../src/atompile/reinforce.py) can check the accepted moves, gain ranking among solved candidates, mass increments and nominations without a solver.

## Test the submitted drawings

The [force procedure](../scripts/workshop/reinforce_response.py) uses the same solver, load schedule and [independent torque checks](regrow.md#how-does-the-final-test-work) as the original repairs. Both known misses are controls. A repeated gear must reproduce every original reading. Reconstruct each fixed support and rim from the final site list and require identical positions and elements on the clamps. Give a new drawing a directory named for its carbon digest.

For the original experiment, use the [serial build](bevel-flex.md#reproduce-the-comparison) for the first two phases. Run `--record` before `--verify` when making new measurements. Set `LIBRARY` to the matching LAMMPS shared library and `STATES` to the directory containing the saved-state directories. One can rerun `grade` with the archived reports alone.

```sh
study_digest() { shasum -a 256 "$1" | cut -d' ' -f1; }
set -- --choices "$(study_digest reports/reinforce.json)"
python scripts/workshop/reinforce_response.py measure "$@" --verify --library "$LIBRARY" --root "$STATES"
set -- "$@" --loads "$(study_digest reports/reinforce-loads.json)"
python scripts/workshop/reinforce_response.py audit "$@" --verify --library "$LIBRARY" --root "$STATES"
python scripts/workshop/reinforce_response.py grade "$@" --verify --audit "$(study_digest reports/reinforce-audit.json)"
```

## Which shapes reached the force test?

The search repeated on the Spark. The 40 [nominations](../reports/reinforce.json) describe **18 distinct drawings**, including two known misses. The two strategies became identical within each parent. All 18 exchange candidates tested per parent failed to improve the spring score. We kept both branches in the [decision history](../reports/reinforce.json.gz). These are repeat observations, so there are only two distinct growth paths.

| Source of the parent | Accepted growth steps | Steps adding two chains | First addition, Da | Last addition total, Da | First and final scores, Å² |
| --- | ---: | ---: | ---: | ---: | ---: |
| Supervised player | 12 | 6 | 148.164 | 1,489.619 | 276.882 → 295.385 |
| Estimated gain rule | 13 | 6 | 74.082 | 1,491.635 | 276.992 → 295.915 |

The two paths took different first steps. The first design still occupies its 100 Da slot unchanged. The second design's first edit occupies both its 100 and 200 Da slots. Both paths nominated drawings with exactly 222.246 Da restored under the 300 Da allowance. They have different site sets. Including both branches, the four searches and two exchange attempts used 606 candidate solves. All returned scores. The cheap model suggests improvement. It gives no guarantee on the original angle test.

## How much material did the lightest pass need?

**26 carbon atoms and 10 extra hydrogens** took the second starting drawing from too flexible to a pass. The restored chains added 322.366 Da. Including the original driver, this pair weighs **113,836.780 Da**. That saves 16.50% against the 136,335.168 Da reference pair and 1,317.348 Da against the previous lightest pass. It is the lightest measured pass in this search. Smaller intermediate or alternative additions remain possible.

[See the five additions on the gear](five-chains.md) and how the two-carbon chain changes the balance of the other four.

[Three of the 18 drawings passed](../reports/reinforce-results.json). All four loads had to move the rim by 20–40 millidegrees in the applied direction. After each load, the rotation had to come back to within 0.2 millidegrees of the unloaded state and every site to within 0.001 Å. These were tests of the follower alone with the outer rim held together, using AIREBO at zero temperature.

| Parent | Added, Da | Pair, Da | Loaded range, millidegrees | Largest return angle, millidegrees | Largest site shift on return, Å |
| --- | ---: | ---: | ---: | ---: | ---: |
| Estimated gain | 322.366 | 113,836.780 | 39.609–39.685 | 0.00711 | 0.000261 |
| Supervised | 506.563 | 114,020.977 | 39.169–39.188 | 0.00072 | 0.000016 |
| Estimated gain | 508.579 | 114,022.993 | 39.304–39.335 | 0.01144 | 0.000335 |

The parent labels refer to the earlier Regrow search. The same engineering algorithm made all three improvements. On the first path, adding 222.246 or 320.350 Da produced deflection failures and left residual displacements after unloading. On the second path, a 74.082 Da addition still bent as far as 40.277 millidegrees. Including both initial controls, **five** drawings failed.

**Ten remained unresolved.** Two calculations stopped after the first return. Their first positive deflections were already 40.190 and 40.042 millidegrees. The other eight touched the 0.5° numerical travel limit. In seven of those eight, even the initial zero-load result reached the limit. Avoid interpreting their small or zero angle differences as stiffness.

A second run on the Spark reproduced all [150 stored points](../reports/reinforce-loads.json), including both controls and the interrupted paths. The [independent force and energy check](../reports/reinforce-audit.json) examined 1,380,408 atom records. The largest difference between torque from the atomic forces and the finite difference of energy was below 0.07241 pN nm. Both repetitions used the same host and interaction model.

## Does the numerical limit explain the unresolved trials?

Follow the [earlier travel check](compliance.md#what-changed-at-15). Repeat all ten unresolved drawings and the lightest passing control with an angular search limit of 1.5° either way from the **drawing**. Keep the allowable deflection from the **relaxed state** at 20–40 millidegrees. No changes to the contact, force, numerical convergence or recovery requirements. Retain the original grades above. The [plan](../configs/reinforce-guard.json) fixes the selection and limits before running these additional calculations.

Use a fresh directory for `WIDE` with the same serial LAMMPS library. Run `--check` alone to recover the scores from the saved measurements and audit.

```sh
for stage in record verify check
do
  python scripts/workshop/reinforce_guard.py --"$stage" --library "$LIBRARY" --root "$WIDE"
done
```

The [free-rim check](rim-arcs.md#what-changed-when-we-released-the-rim) changed the result. The five chains increased local stiffness by 2.04–9.09% over the parent. Even so, all eight sectors exceeded the deflection limit on both the reinforced design and the previous lightest pass. All recovered when the load came off.

## What did a wider travel limit change?

**Eight of the ten unresolved designs passed** with the 1.5° search range. All eight were heavier than the lightest pass. Its nine atomic states were identical to the original trial. The two lighter drawings stopped again at the beginning of the first negative load, with the same three states as before. They remain unresolved. The [full diagnostic](../reports/reinforce-guard.json) contains the stopping reasons and both grades.

Consider the 115,004.033 Da pair. With no applied torque the rim settled at **621.19 millidegrees** from the drawing. The first search had stopped at its limit of 500. The extra rotation on loading was just **38.07–38.09 millidegrees** in the direction of the applied torque. A large offset from a drawing can coexist with a small change under load. In the 114,193.163 Da pair the unloaded value was below 500, but the positive load carried it past that limit.

| Newly resolved pair, Da | Unloaded angle from drawing, millidegrees | Deflection under ±1,000 pN nm, millidegrees |
| ---: | ---: | ---: |
| 114,193.163 | 478.64 | 39.009–39.020 |
| 114,195.179 | 500.63 | 39.123–39.124 |
| 114,441.447 | 559.21 | 38.805–38.808 |
| 114,475.464 | 566.57 | 38.497–38.502 |
| 114,647.650 | 613.33 | 38.365–38.368 |
| 114,735.759 | 520.36 | 38.498–38.500 |
| 115,004.033 | 621.19 | 38.074–38.086 |
| 115,006.049 | 586.60 | 38.112–38.113 |

Across those eight pairs the largest residual angle was below 0.0012 millidegrees and the largest residual displacement below 0.000056 Å. Applying the old numerical limit to the wider calculations still left all eight ungraded. The Spark repeated all 87 states across the eleven drawings, including the partial results. The independent energy derivative agreed with the holding torque within 0.0724 pN nm.

The original measurement and repeat used [this version of the driver](https://github.com/NTitterton/atompile/blob/86873187b7b012d55a61d44dc9b588a40985bf7e/scripts/workshop/reinforce_guard.py). JSON stores the drawings in hash order. The offline check now restores the planned mass order before comparing the forces. It retains the measured file and its original driver digest.
