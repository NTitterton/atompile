# Does the repair need all five chains?

A 322.366 Da repair brought a hollow gear [inside the deflection limit](reinforce.md#how-much-material-did-the-lightest-pass-need). That repair includes four six-carbon chains and one two-carbon chain. The shortest addition is on the opposite side of the axle. Can we remove it? Could a different combination weigh even less and still pass both signed cycles?

[![A hollow gear with three restored carbon chains across an upper spoke, one on an upper stub and two carbons on a lower stub. The enlargements show the bonds to existing carbon.](../examples/assembly/chains.png)](../examples/assembly/chains.png)

*The 16 teeth have kept their regular spacing. Inside the rim the remaining material takes a much less regular route. The enlarged side views show the additions in orange, their immediate carbon neighbors and the hydrogens that change. The illustration uses the original drawing coordinates. The caption gives the measured result of the [first full repair](reinforce.md#how-much-material-did-the-lightest-pass-need).*

## The 32 possible drawings

Start from the 113,514.414 Da pair in the estimated-gain branch. Name the additions in the order of the [three accepted growth steps](../reports/reinforce.json.gz) that took it to 113,836.780 Da. Names in the same step follow the carbon indices in the saved drawing. Each chain costs its own carbons plus a net gain of two hydrogens after we rebuild the caps.

| Chain | Step | Sites in the H16 reference | Extra mass, Da |
| --- | ---: | --- | ---: |
| A | 1 | 1456, 1457, 1460, 1463, 1464, 1467 | 74.082 |
| B | 2 | 448, 449, 456, 466, 469, 472 | 74.082 |
| C | 2 | 674, 675, 677, 678, 681, 682 | 74.082 |
| D | 3 | 640, 641, 648, 660, 663, 667 | 74.082 |
| E | 3 | 2557, 2558 | 26.038 |

The [enumeration](../reports/five-chains.json) starts with 32 subsets. Build each one directly from the starting carbon list and finish it with hydrogen. The lateral center of mass must stay within 0.05 Å of the reference. **E alone and ABCD both exceed this allowance.** Every other subset clears this and the remaining geometry checks. In the full ABCDE repair the center shifts 0.04854 Å. This means E makes the four longer chains feasible together. The shift is 0.05871 Å without E and 0.05374 Å with E alone. Its effect on compliance is a separate question.

The [drawing code](../scripts/workshop/chain_view.py) locates the 26 original hydrogen caps removed by these changes and the 36 hydrogens present in their place. Each carbon uses its original site index. Each new cap uses the two ends of the cut bond as its identifier. Switching these sites on and off reproduced every element, position and bond of all 30 admitted drawings before any rounding for display. The two excluded drawings are geometric reconstructions using the same rule. They have no force measurements.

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

## How many chains were necessary?

**Two were enough.** Keeping only C and D gave a pair of **113,662.578 Da**, 16.63% below the reference mass. Their twelve carbons and four net additional hydrogens weigh 148.164 Da. This saves 174.202 Da relative to putting back all five chains. All nine admissible drawings below that mass failed. The three unresolved ones were heavier. This establishes the minimum within the 32 listed subsets.

[![The lightest passing follower. Two six-carbon chains in orange join the existing material at the top of the right spoke.](../examples/assembly/two-chains.png)](../examples/assembly/chains.html)

[Inspect the 32 drawings](../examples/assembly/chains.html). Save the page locally and open it in a browser. Select **Lightest pass** to show CD. Try adding A or B to the pair. The highlights mark every added carbon. The small views show immediate neighbors, even when a chain is absent. Save a figure at any setting.

Each row below gives the largest deflection across both signs of the 1,000 pN nm load and both cycles. The required range was 20–40 millidegrees for **every** push. All six two-chain combinations that use two long chains have exactly the same composition.

| Chain selection | Pair mass, Da | Peak deflection, mdeg | Result |
| --- | ---: | ---: | --- |
| No additions | 113,514.414 | 40.438 | Too far |
| D alone | 113,588.496 | 40.172 | Too far |
| AB | 113,662.578 | 42.549 | Too far |
| AC | 113,662.578 | 42.562 | Too far |
| AD | 113,662.578 | 40.103 | Too far |
| BC | 113,662.578 | 42.426 | Too far |
| BD | 113,662.578 | 42.392 | Too far |
| **CD** | **113,662.578** | **39.913** | **Pass** |
| ACD | 113,736.660 | 42.167 | Too far |
| BCD | 113,736.660 | 41.987 | Too far |
| ABCDE | 113,836.780 | 39.685 | Pass |

### Why the individual contributions are misleading

D alone lowered the peak by 0.266 millidegrees. Together C and D brought the peak below the limit. Putting A back on top of CD then **raised** the peak by 2.254 millidegrees. Removing one chain at a time from ABCDE would reveal no lighter pass. ABCD exceeded the balance allowance, and the other four single deletions bent too far. Finding CD required looking beyond the immediate neighbors of a successful design.

For CD the four deflections spanned 39.90448–39.91316 millidegrees. The greatest residual angle on release was below 0.00150 millidegrees and the largest site shift below 0.000125 Å. The center shift of the original drawing was 0.01890 Å. The remaining margin at peak is just **0.08685 millidegrees**. A second calculation with the same potential checks repeatability. The [next check](paired-chains.md) changes the interaction model on this same six-drawing panel.

Of 32 combinations two failed the mass-center check, 25 failed the response test, two passed and three were unresolved. The solver stopped on ABC and ADE. On CDE the residual force or torque tests failed. The two Spark runs agreed on the 255 saved states and the original four controls. See [all loaded and released readings](../reports/five-chains-loads.json), [the audit](../reports/five-chains-audit.json) and [the result for each subset](../reports/five-chains-results.json).

The outer edge moved together in this isolated-follower test. We have not established how much torque CD can sustain while driving or whether localized pushes would keep it in range. In the [previous comparison](rim-arcs.md#what-changed-when-we-released-the-rim) ABCDE recovered from local forces but bent too far.
