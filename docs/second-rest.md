# Does a changed tooth stay put?

Three separate pushes left [one tooth](load-steps.md#did-three-releases-reach-one-shape) on a four-cut wheel in what appears to be a second resting shape. The largest shift was 0.16861 Å. The new shape has about 0.01837 eV less potential energy under this model. Starting at that shape, would the same tooth shift again?

## Two unloaded shapes

Keep all 10,095 atoms of the follower missing chains 4, 7, 14 and 15. The [test plan](../configs/second-rest.json) fixes two starting arrays from the [earlier release comparison](../reports/released-shape.json).

- **A** is the original relaxed wheel.
- **B** is the exact unloaded state after the positive 2–6 load in two steps, applied to A. We take the first named release. We leave the other two releases out of this comparison.

Both use the same atom indices, fixed hub, boundary conditions and force directions. Reset to A or B before **every** path. B may affect compliance as well as recovery. Measure the twist, the displacement after release and the change in energy relative to that path’s own start.

## Two questions

1. **Does B persist?** Minimize each initial shape again at zero torque. Then test all eight signed loads from each shape. Use 535 and 1,070 pN nm in the selected direction and release directly to zero. Keep incomplete attempts. The primary check requires the two zero-load controls to stay in their respective shapes and all eight loaded paths from B to finish back at B. Every point must resolve without damage. A match requires every atom to be within 0.00001 Å and the energy within 0.00001 eV. If the release matches neither shape, keep it as a separate outcome. Missing or invalid releases remain unknown.
2. **Does B perform better?** Compare the number of ordinary passes from each starting shape. Use the original 20 to 40 millidegree band, the 0.01 Å recovery limit and the 0.00001 eV energy limit. This question allows more displacement on return. A wheel can recover perfectly and still twist too far.

Require every recorded step of the eight trials from A to match the earlier [two-step calculation](../reports/load-steps.json.gz). Repeat the 18 trials in reverse order on the same Spark. Check forces at fresh calls to the potential and save the complete arrays, including the two load increments wherever available.

We selected this drawing because it had an unusual response. A repeatable local minimum in a static calculation cannot tell us how long the wheel would stay there while warm or turning. This study does not revise the original [Four Cuts](four-cuts.md) score.

## Repeat the trials

Use the same [LAMMPS build](bevel-flex.md#reproduce-the-comparison) and force library as for [Load Steps](load-steps.md#repeat-the-calculation). Set `LIBRARY` to the shared object and `WORK` to a fresh work directory. Use the project root for the following commands.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
resting_shape() {
    python scripts/workshop/second_rest.py "$1" --library "$LIBRARY" --workers 2 --root "$WORK"
}
for phase in inputs measure repeat verify
do
    resting_shape "$phase"
done
python scripts/workshop/second_rest.py check
```

Use `record` before `verify` for a new result. With both published files, `check` uses the saved coordinates and bare forces without running new minimizations. The [runner](../scripts/workshop/second_rest.py) requires exact agreement across traversals. The [scorer](../src/atompile/second_rest.py) reconstructs the changes relative to each start and checks the raw arrays against the recorded digests.
