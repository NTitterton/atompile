# Can the simulator rotate fewer atoms?

On 64 public [Shims](shims.md) training starts, updating only the sites in the current neighbor list took **7.6% less thread CPU time** inside the two integration calls. We matched the complete binary traces, including the cases in which a start failed. The study kernels and all released outcomes are unchanged.

## Why it can work

The [speed](../src/nanollm/gears/trajectory.c) and [torque](../src/nanollm/transmission/torque.c) kernels use a list of atom pairs out to 0.85 Å beyond each physical cutoff. After each step the sum of the two maximum arc displacements since the last list build bounds the relative movement. Before that bound consumes the margin, no previously absent pair can contribute.

The [alternative](../scripts/workshop/active_rotation.h) remembers each distinct atom in the list once. It updates only these sites until the next rebuild. On a rebuild it rotates the entire candidate set from the original coordinates, before searching. It keeps the same pair order, cutoff calculation, load, rounding settings and accumulation order. Both kernels run in temporary directories in a single background process. Neither replaces an installed library.

## What we timed

Use training sites 4 and 5, actions E and A and all eight starts at both step limits. Warm each entry point with up to 256 steps. Then run two complete rounds per start with method order reversed in the second round. Time the call from Python into C and back. Skip preparation, buffer initialization and trace checks in the timed region. Sum the median time per start for each method.

| Step limit | Starts | Integration steps | Original CPU seconds | Selective CPU seconds | Speed ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| 20 fs | 32 | 978,004 | 47.64 | 45.26 | 1.053 |
| 5 fs | 32 | 3,911,960 | 93.31 | 85.03 | 1.097 |
| Both | 64 | 4,889,964 | 140.94 | 130.29 | 1.082 |

The [timing report](../reports/rotation-cost.json) gives both clocks, compiler flags, source digests and each trace digest. The 61,068,500 double-precision outputs matched between the two temporary builds in both rounds. The grade also matched each original Shims pass decision. A new pair of temporary builds matched the recorded traces and took 121.94 and 112.34 CPU seconds. Both measurements used one CPU thread on a shared DGX Spark while other simulations were running.

These are two selected installations. Speeds can change with processor load, compiler, number of contacts and the motion. No full training speedup was measured. A change to the production kernels would require a separate build and broader checks across geometries and compilers, including the handling of fused operations. Keep the pinned binaries for the current comparisons.

## Reproduce

Use the [standard build](../AGENTS.md#checks), a C11 compiler and the Hub extra. The raw timers vary. Verification recomputes the timing summaries in the saved report, and checks the new trace digests, source hashes, inputs and host description against the saved ones.

```sh
atompile download shims --table games train --table games resolution --limit-mb 10
python scripts/workshop/profile_rotation.py --sites 4 5 --letters E A \
  --panels train resolution --rounds 2 --verify reports/rotation-cost.json
```

To measure on a different build, replace `--verify reports/rotation-cost.json` with `--record local-times.json`. A mismatch between the temporary kernels stops the run before a timing report is written.
