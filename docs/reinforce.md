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
