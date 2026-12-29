# Does the repair need all five chains?

A 322.366 Da repair brought a hollow gear [inside the deflection limit](reinforce.md#how-much-material-did-the-lightest-pass-need). That repair includes four six-carbon chains and one two-carbon chain. The shortest addition is on the opposite side of the axle. Can we remove it? Could a different combination weigh even less and still pass both signed cycles?

## The 32 possible drawings

Start from the 113,514.414 Da pair in the estimated-gain branch. Name the additions in the order of the [three accepted growth steps](../reports/reinforce.json.gz) that took it to 113,836.780 Da. Names in the same step follow the carbon indices in the saved drawing. Each chain costs its own carbons plus a net gain of two hydrogens after we rebuild the caps.

| Chain | Step | Sites in the H16 reference | Extra mass, Da |
| --- | ---: | --- | ---: |
| A | 1 | 1456, 1457, 1460, 1463, 1464, 1467 | 74.082 |
| B | 2 | 448, 449, 456, 466, 469, 472 | 74.082 |
| C | 2 | 674, 675, 677, 678, 681, 682 | 74.082 |
| D | 3 | 640, 641, 648, 660, 663, 667 | 74.082 |
| E | 3 | 2557, 2558 | 26.038 |

The [enumeration](../reports/five-chains.json) starts with 32 subsets. Build each one directly from the starting carbon list and finish it with hydrogen. The lateral center of mass must stay within 0.05 Å of the reference. **E alone and ABCD both exceed this allowance.** Every other subset clears this and the remaining geometry checks. In the full ABCDE repair the center shifts 0.04854 Å. This means E makes the four longer chains feasible together. Its effect on compliance is a separate question.

The geometry screen and four previous measurements were available before we fixed this [comparison](../configs/five-chains.json). The controls are the parent, A, ABC and ABCDE. Require identical readings and grades for the controls. For the remaining 26, submit every admissible subset without using a spring estimate to select the designs.

## What would count as an improvement?

Use the same [whole-rim test](compliance.md#the-design-brief) on each isolated follower. Require 20–40 millidegrees under each signed load of magnitude 1,000 pN nm, full return within the original tolerances and valid numerical checks. Preserve the 0.5° guard and the original treatment of interruptions. Repeat all saved states on the Spark. Recompute the holding torque from forces and from changes in energy before grading.

Keep all ties for the lightest passing pair, including the driver and all hydrogens. For each of the five chains there are 16 possible comparisons that change just that chain. Report how many are available after the geometric and numerical checks. For two resolved members, subtract the larger absolute excursion of the starting drawing from that of the drawing with the chain. Negative values mean less travel. We also count how often a failed design starts passing, and the reverse. The same gear occurs in multiple comparisons.

The design space contains only five preselected additions to a single known gear. A minimum here still leaves open partial chains, other positions and other kinds of lightweight body. This is a follow-up to an engineering search. Keep it separate from the held-out player scores.

## Reproduce the comparison

Use the [serial LAMMPS build](bevel-flex.md#reproduce-the-comparison). Set `LIBRARY` to the shared library and `STATES` to a directory for the per-drawing states. For a fresh run, record each missing stage with `--record` before verifying it. The plan and grade checks work from the committed reports.

```sh
chain_digest() { shasum -a 256 "$1" | cut -d' ' -f1; }
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
script=scripts/workshop/five_chains.py
python "$script" plan --verify
set -- --choices "$(chain_digest reports/five-chains.json)"
python "$script" measure "$@" --verify --library "$LIBRARY" --root "$STATES"
set -- "$@" --loads "$(chain_digest reports/five-chains-loads.json)"
python "$script" audit "$@" --verify --library "$LIBRARY" --root "$STATES"
python "$script" grade "$@" --verify --audit "$(chain_digest reports/five-chains-audit.json)"
```
