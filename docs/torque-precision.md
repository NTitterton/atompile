# Does the decision at 409 depend on solver precision?

The [reinforced 16-tooth gear](rim-thresholds.md#which-signs-actually-passed) bent 40.00143 millidegrees in one direction and 39.99931 in the other. The standard relaxation stops when the norm of the forces left on all mobile atoms is at most 0.000001 eV/Å. At such a narrow margin it matters whether taking a few more steps would change which way the result falls.

This [follow-up](../configs/torque-precision.json) was chosen **after** that split appeared. Keep the original grade. Hold the gear, AIREBO build, support, applied torque and the four sector shares fixed. Change how closely we seek a stationary point.

1. Read the saved unloaded equilibrium and the six loaded equilibria for both signs of 408, 409 and 410 pN nm. Check the force and energy at each one.
2. Continue the [local solver](../src/nanollm/workshop/sector_forces.py) to a force norm of 10⁻⁸ eV/Å. Read motion relative to the refined unloaded state. Continue each calculation again to 10⁻⁹ eV/Å, always comparing with the unloaded geometry at the same stage.
3. For both signs at 409, start again from the most tightly relaxed unloaded state. Run the original coarse search before the final refinement to 10⁻⁹ eV/Å. Compare these fresh readings with the continued ones.
4. Repeat all sixteen calculations with the other copy of the earlier states and reverse the order of the signed pushes. Compare all coordinates and internal forces. Check every saved equilibrium with a fresh call in the original atom order.

A result that stops short of the requested tolerance cannot confirm the decision. The [check](../src/atompile/torque_precision.py) tests membership in the 20–40 millidegree band using full precision and reports the remaining distance to the upper limit. The earlier returns remain separate. There is no new test of unloading, temperature, the force model or material strength here.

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
