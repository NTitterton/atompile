# Does the decision at 409 depend on solver precision?

The [reinforced 16-tooth gear](rim-thresholds.md#which-signs-actually-passed) bent 40.00143 millidegrees in one direction and 39.99931 in the other. The standard relaxation stops when the norm of the forces left on all mobile atoms is at most 0.000001 eV/Å. At such a narrow margin it matters whether taking a few more steps would change which way the result falls.

This [follow-up](../configs/torque-precision.json) was chosen **after** that split appeared. Keep the original grade. Hold the gear, AIREBO build, support, applied torque and the four sector shares fixed. Change how closely we seek a stationary point.

1. Read the saved unloaded equilibrium and the six loaded equilibria for both signs of 408, 409 and 410 pN nm. Check the force and energy at each one.
2. Continue the [local solver](../src/nanollm/workshop/sector_forces.py) to a force norm of 10⁻⁸ eV/Å. Read motion relative to the refined unloaded state. Continue each calculation again to 10⁻⁹ eV/Å, always comparing with the unloaded geometry at the same stage.
3. For both signs at 409, start again from the most tightly relaxed unloaded state. Run the original coarse search before the final refinement to 10⁻⁹ eV/Å. Compare these fresh readings with the continued ones.
4. Repeat all sixteen calculations with the other copy of the earlier states and reverse the order of the signed pushes. Compare all coordinates and internal forces. Check every saved equilibrium with a fresh call in the original atom order.

A result that stops short of the requested tolerance cannot confirm the decision. The [check](../src/atompile/torque_precision.py) tests membership in the 20–40 millidegree band using full precision and reports the remaining distance to the upper limit. The earlier returns remain separate. There is no new test of unloading, temperature, the force model or material strength here.

## Does the split survive?

**Yes.** Tightening the force target a thousandfold left the positive push at 409 pN nm **0.001375 millidegrees above** the limit and the negative push **0.000751 millidegrees below**. Starting from the refined unloaded coordinates changed either reading by less than 0.000000006 millidegrees. The two signs still fall on opposite sides. Rounding to two decimal places before testing would turn that failure into a pass.

All entries except torque and the verdict are absolute angles in millidegrees. The column headings give the stopping force in eV/Å. A dash means that no new start was requested.

| Torque in pN nm | Original 10⁻⁶ | Continued 10⁻⁸ | Continued 10⁻⁹ | Fresh 10⁻⁹ | All runs |
| ---: | ---: | ---: | ---: | ---: | --- |
| +408 | 39.90364240 | 39.90357137 | 39.90357134 | — | Pass |
| −408 | 39.90140759 | 39.90145812 | 39.90145839 | — | Pass |
| +409 | 40.00143299 | 40.00137499 | 40.00137490 | 40.00137491 | Fail |
| −409 | 39.99930785 | 39.99924856 | 39.99924865 | 39.99924865 | Pass |
| +410 | 40.09924760 | 40.09917855 | 40.09917854 | — | Fail |
| −410 | 40.09711110 | 40.09703885 | 40.09703891 | — | Fail |

All 16 states, including two unloaded references, reached their respective force targets. The [14 loaded comparisons](../reports/torque-precision.json) all preserved the original decision. Across the six settings the largest absolute change from the original reading was 0.00007226 millidegrees. A second traversal on the Spark matched the coordinates and internal forces. See the [state checks](../reports/torque-precision.json.gz).

For the benchmark, **408 is the highest tested integer here that passes in both directions**. The result describes this force model and mounting. The small numerical change on refinement gives no error bound for a different interaction model, a shifted support or thermal motion.

## Repeat after Rim Thresholds

Use the same unmodified serial library and the directories from [Rim Arcs](rim-arcs.md) and [Rim Thresholds](rim-thresholds.md). Each input needs both copies of the states. Use a new output directory for the refinement study.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
job=scripts/workshop/torque_precision.py
set -- --starts "$STATES" --inputs "$TRIALS" --root "$REFINEMENT" --library "$LIBRARY"
python "$job" measure "$@"
python "$job" repeat "$@"
python "$job" pack "$@" --verify
python "$job" check
```

Use `pack --record` with the same arguments before verification in a checkout without result files. The last command checks the scalar results on a CPU.
