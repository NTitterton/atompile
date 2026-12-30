# After a gear changes shape

A load bends a gear and leaves it in a different shape. Can a push in the opposite direction restore it? How does the energy change if some atoms move around an obstacle on the way back?

**Rim Histories** follows every resolved change from [Rim Recovery](rim-recovery.md). Start from the original unloaded shape A. Apply the first positive torque to a patch on the rim. Turn the load off and let the shape relax to B. In these 17 cases the resulting shift exceeded the return tolerance and the potential energy fell. This subset was selected for a change. To measure how often changes occurred, return to [all 512 releases](rim-responses.md).

Two experiments start from those same coordinates.

- [Rim Reversal](rim-reversal.md) tries to recover A from B. It follows the actual sequence of loads, including releases at zero torque and failed attempts. Each new branch starts afresh from B.
- [Shape Change](shape-change.md) examines configurations between A and B. One path is straight in Cartesian coordinates. The other relaxes seven points while holding a measure of progress fixed. Both run **from A to B**. Neither says which route a real gear would take or how quickly it would move.

## Follow one push

Get the [public rim-histories tables](https://huggingface.co/datasets/nicktitterton/atompile/tree/rim-histories) with the [reader installation](data.md#install-just-the-reader). Run these commands from the repository root.

```sh
python scripts/download_experiments.py rim-histories
```

The [small reader installation](data.md#install-just-the-reader) suffices for the first two examples. Select the [gear with a large shift](rim-recovery.md#one-large-shift) and the experiment that began with a positive torque of 1,000 pN nm in sector zero. All the steps of a branch retain their own load, state digest and starting digest.

```python
from pathlib import Path
from atompile import rim_histories as h

directory = Path("artifacts/experiments/rim-histories")
db = h.evidence(directory)
trials = h.trials(db)
trial = next(t for t in trials if t["history"] == "direct.fixed.240317.0420.D.0.1000")
limits, _, _ = h.protocol(db)
arms = h.branches(db, trial, limits)
for step in arms["cycle"]:
    print(step["sector"], step["load"], h.pulses.status(step, limits))
print(h.pulses.grade(trial["step"], arms, limits)["first"])
```

The `cycle` branch requests −T, +T, −T and +T, each followed by removal of the load. A return to A on the first release answers the primary question. To demonstrate two full switches, the four releases must visit A, B, A and B in that order and both controls must return to B. A different relaxed shape, a structural failure, a numerical stop and an unattempted later step are separate outcomes.

### Compare the paths

Each completed path has 65 samples, numbered 0 to 64. For the bent path only the seven interior knots at multiples of eight were relaxed within their planes. A high energy between them can still determine the sampled maximum. A scalar row with `index = 32` lies halfway along the chosen progress coordinate. It need not lie halfway along the distance travelled by any one atom.

```python
scores = h.score(db)
comparison = scores["paths"]["histories"][trial["history"]]
if comparison["resolved"]:
    print(comparison["changes_eV"]["internal"])
    for name, path in comparison["paths"].items():
        print(name, path["peak_eV"]["internal"], path["at"]["internal"])
else:
    print(comparison["stop"], comparison["paths"])
```

A positive difference means that allowing a bend lowered the largest sampled energy relative to the straight path. Energies are in eV. The internal and forward potentials use A as the origin. Reverse and opposite use B. The latter three include the work of an imposed field evaluated on the **same** points. The four values represent different calculations on a single configuration.

### Inspect individual atoms

Add ASE to inspect the atoms at the largest sampled internal energy. The stored forces are internal forces in eV/Å. The imposed forces and the reactions from the supports are separate. Each state retains hydrogen identities, including on the cut surfaces.

```python
from atompile import history_states as states

a, pushed, b = states.points(db, trial, "origin")
print(len(a.data), b.record["energy_eV"] - a.record["energy_eV"])
if comparison["resolved"]:
    at = comparison["paths"]["bent"]["at"]["internal"]
    peak = next(p for p in states.points(db, trial, "bent") if p.index == at)
    atoms = peak.ase()
    print(peak.index, atoms.get_potential_energy(), atoms.get_forces().shape)
```

Use `states.points(db, trial, "pulse")` for the subsequent push and release states and `h.branches(db, trial)` for the full sequence of attempts. A stopped solve may have no array. Each path has independent offset `first_path` within its own split. The matching full state and scalar sample have the same offset within those splits. A pulse row may lack a state, so use `first_branches` for the scalar attempts and `first_pulse` for the measured states.

## How much of this is independent?

All 17 histories come from just **six carbon drawings**. They share eight initial states. Five triggers used 500 pN nm and twelve used 1,000 pN nm. The 51 preparation arrays contain 42 distinct position and force digests. The two paths also share endpoint coordinates. A fresh force calculation in a different site order can change the last bits of a force, even when positions agree exactly.

For generalization to a new geometry, keep all histories of one `drawing` and the matching `carbon_sha256` in [Rim Responses](rim-responses.md) in the same partition. A stronger test can keep every descendant of a parent cut together. Never split neighboring points of the same path between training and evaluation. For a prediction from A, exclude B, the recovery decision, future pulse states and both path summaries from the input. These examples are public for practice.

## Build and verify

The archive joins the [original response tables](rim-responses.md), the completed branch directories from [Rim Reversal](rim-reversal.md) and the seven saved interior knots from [Shape Change](shape-change.md). The builder regenerates forces for every path sample, including both endpoints, using the same serial library and checks the full records against the measurement digests. It uses a fresh output directory and receipt. Keep the three source directories separate. Set `STATES` to the folder containing `rim-reversal/measure` and `shape-change/measure`.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
script=scripts/workshop/pack_histories.py
python "$script" build --root "$STATES" --library "$LIBRARY" \
    --responses artifacts/experiments/rim-responses
python "$script" audit --sha256 "$MANIFEST" --verify
```

Use the digest printed at build time for `MANIFEST`. Omit `--verify` to create a new audit. The audit uses the scalar reports, original plans, drawing and state tables. It checks the branch order, geometry at every interpolation, projections, references, signed work and both scores without running the simulator again.
