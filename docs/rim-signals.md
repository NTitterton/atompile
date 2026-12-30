# Can a moving rim tell you which way you pushed?

A single reading is a list of 151 angular displacements at 10 fs intervals. It starts at zero. The hidden quantity is the sign of the torque applied at that instant. Use the final 40 readings for the original sign estimate or supply your own rule. If the initial motion already carries the rim in one direction, even a push the other way can leave it moving forward.

The same release connects this [short thermal test](warm-rim.md) to the [simultaneous static force test](shared-load.md). Two of the gears have identical atoms, bonds and site order in both studies. They have different supports and zero coordinates.

| Drawing | Atoms | Time series name | Static name | Pair mass, Da |
| --- | ---: | --- | --- | ---: |
| Uncut interior | 11,274 | `stock` | — | 136,335.168 |
| Earlier light gear | 9,298 | `lighter` | `previous` | 115,154.128 |
| Before reinforcement | 9,134 | — | `parent` | 113,514.414 |
| Five chains restored | 9,170 | `reinforced` | `reinforced` | 113,836.780 |

Both setups use an isolated H16. S8 contributes to the quoted mass. The transient calculation fixes **all** hub atoms and constrains the outer rim to rotate. The static calculation fixes only hub carbons and distributes a force over specified fractions of the outer carbon sites. Keep the two initial equilibria separate. Comparing a static angle to a displacement at 1.5 ps mixes the effects of the material, time, loading and supports.

## Guess the sign

[Try it on 24 simulated traces](../examples/benchmark/README.md#guess-a-torque-direction) or [review the two angle rules](torque-reading.md#did-fitting-the-curve-help). Each attempt uses one random sign per heated start. The published comparison includes both signs at every start.

Get the [public rim-signals tables](https://huggingface.co/datasets/nicktitterton/atompile/tree/rim-signals) with the [reader installation](data.md#install-just-the-reader). Run these commands from the repository root.

```sh
python scripts/download_experiments.py rim-signals
export ROOT=artifacts/experiments/rim-signals
export DATA=17b824acfe95ab1982a3f3bfe1aaf7d269aa5155d51dbff9a442be385a88e77d
```

The examples use the [Rim Signals reader](../src/atompile/rim_signals.py) with a verified copy of the data. Set `ROOT` to this snapshot and `DATA` to the trusted SHA-256 of its manifest. The three tables needed here are `plans/settings`, `branches/transient` and `samples/transient`.

```python
import os
from atompile import rim_signals, rim_traces

db = rim_signals.evidence(os.environ["ROOT"], sha256=os.environ["DATA"])
recordings = rim_signals.motions(db)
print(rim_traces.assess(recordings))

def final_frame(trace):
    angle = trace.angles_mdeg[-1]
    return int(angle > 0) - int(angle < 0)

print(rim_traces.assess(recordings, final_frame))
```

The [observer](../src/atompile/rim_traces.py) sees immutable times in femtoseconds and displacements in millidegrees relative to the start of that branch. Make one guess at a time. Return an integer +1 or −1. A zero, or a stopped trajectory, gets no credit. The grader keeps those cases in the denominator. The job schedule and branches are public. A stateful strategy could exploit their order. Treat this as practice and use fresh initial conditions for a new benchmark.

Each of the 24 main starts supplies a positive, negative and zero branch from the **same** thermal state. Only the signed trials count. Two hits from one prepared state mean the observer told the two directions apart there. Always guessing positive gets eight correct on each gear if both signs finish at every start, with no such pairs. Do not give the observer the opposite or the zero branch, an ID, the preparation, the velocities or the energy. Even the work column contains information about the direction. Keep all variants together when splitting examples, including half-step repeats. The cold controls and finer integrations do not increase the number of independent heated starts.

## Follow the same atoms between experiments

Use `rotors/geometry`, both `starts` tables and `plans/settings` to match the two overlapping gears. Rotor hashes include elements, positions and bond order. The bond indices are zero based and the atomic arrays stay in the original order throughout each experiment.

```python
print(rim_signals.matched(db))
selected = rim_signals.fixtures(db, "transient")
gear, zero, original = selected["reinforced"]
print(len(gear["atomic_numbers"]), zero.shape)
```

The zero array stores x, y, z in Å and internal forces in eV/Å. For each completed transient branch the [endpoint checker](../src/atompile/rim_traces.py) reads nine columns with three velocities in Å/ps between the positions and the forces. It checks the byte representation, kinematics, generalized coordinates, kinetic energy and projected forces against the last scalar sample. Intermediate samples contain ten scalars at each time. The tables cannot reconstruct every individual atom at intermediate times.

```python
job, branch, point = next(rim_signals.endpoints(db, recordings))
print(job["id"], branch, point.shape)
print(point[0, :3], point[0, 3:6], point[0, 6:])
```

## Where to push

Read `cycles/shared` and `loads/shared` with `plans/settings` to recover the two signs of all 15 assignments. These came from 12 distinct choices of drawing and load distribution. Four selected sectors and up to eight selected sectors gave identical assignments on each drawing. Count repeated assignments only once when measuring generalization.

```python
plan, records, grade = rim_signals.shared(db)
for layout, row in grade["outcomes"]["reinforced"].items():
    print(layout, row["predicted_mdeg"], row["maximum_mdeg"], row["returned"])
```

Use `states/shared` and the same geometry and starts as above to check the force moments and work on each signed loading and its release. The sign on a release row identifies the preceding load. The **actual applied force at release is zero**. In the signed static rows `along_mdeg` reports motion along the applied load. The individual sectors in `readings_mdeg` retain their signs in the original positive-torque convention. `shares` are integer billionths of the total nominal torque. A weight of zero on a sector does not fix that sector.

```python
for info, state in rim_signals.load_points(db):
    if info["gear"] == "reinforced" and info["layout"] == "uniform":
        print(info["sign_pN_nm"], info["step"], state.shape)
```

## Build from both studies

The [packager](../scripts/workshop/pack_signals.py) requires both completed measurement and repeat inventories and their published scalar records. For the temperature study use the original starting files under the paths in the [thermal inventory](../reports/warm-rim-plan.json), followed by `warm-rim/measure` and `warm-rim/repeat` under the same directory. Add `rim-arcs` and `shared-load`, with their own first and second passes.

```sh
python scripts/workshop/pack_signals.py build --root "$STATES" --folder "$ROOT"
python scripts/workshop/pack_signals.py audit --folder "$ROOT" --sha256 "$DATA"
python scripts/workshop/pack_signals.py audit --folder "$ROOT" --sha256 "$DATA" --verify
```

Build on a fresh path with the release card present and no prior receipts. Use the emitted digest for the two audits. The reader has no dependency on a LAMMPS installation or a language model. These numerical results concern a short preparation in a classical force field and a separate static test. They cannot establish the lifetime or power delivered by a moving machine.
