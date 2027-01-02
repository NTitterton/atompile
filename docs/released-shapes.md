# Released Shapes

Select any of six 16-tooth gears. Inspect it as drawn, relaxed in isolation, loaded in contact and relaxed again after removing the load. The [starting poses](released-rims.md#choose-three-positions) are separate equilibrium attempts. The point of comparison is the state reached from the same drawing with no driver present.

[Download Released Shapes](https://huggingface.co/datasets/nicktitterton/atompile/tree/released-shapes) for all signed pair counts, isolated controls and release comparisons. The verified manifest SHA-256 is [`0d27939c2f2965b67be6f09779e725caf796e7cd8d69c555e4ef70fc099baba1`](https://huggingface.co/datasets/nicktitterton/atompile/blob/22d96fc8f6fb5caa75aeded587b3c80bac17ac6a/manifest.json).

## Compare a release

To read the eighteen decisions alone, download one table.

```sh
python scripts/download_tables.py released-shapes --table trials release --limit-mb 5
```

```python
from atompile import released_shapes as rs

db = rs.evidence()
print(rs.coverage(db))
for row in rs.trials(db):
    if row["drawing"] == "0" * 16:
        print(row["key"], row["status"], row["maximum_A"], row["delta_eV"])
```

The maximum is the largest distance in Å between corresponding atoms in the two isolated results. The signed energy difference in eV is the potential after release minus the potential in the isolated control. The same hub stays fixed in both.

## Follow two carbon sites

The full download includes the new isolated and released atom arrays, and the starting coordinates in the same reference frame. No model, simulator or earlier table download is required.

```sh
python scripts/download_experiments.py released-shapes
```

```python
from atompile import released_shapes as rs

db = rs.evidence("artifacts/experiments/released-shapes")
trial = rs.case(db, "157-m-" + "0" * 16)
print(trial.distances(1585, 4124))
if trial.released is not None:
    distance = trial.shifts()
    i = int(distance.argmax())
    print(i, trial.body.z[i], distance[i])
    print(trial.released[i, :3], trial.released[i, 3:])
print(rs.replay(db)["outcomes"])
```

The first three distances should round to **2.23022, 2.41296 and 1.99969 Å** in the drawing, isolated control and loaded configuration respectively. The fourth comes from the released state. Both six-column atomic arrays hold coordinates in Å followed by internal forces in eV/Å. The loaded start has three columns. It contains the output wheel in its own frame, after removing the rigid shaft motion. The signed torque on the original assembly was −925 pN nm.

## How the tables fit together

| Table | Join key | Contents |
| --- | --- | --- |
| `rotors / geometry` | `id` | Tooth counts, atomic numbers, original coordinates, bonds and fixed central sites on seven individual rotors |
| `pairs / signed` | `key` | Follower carbon pairs for all 384 [signed requests](held-shapes.md), with status and digests. A missing endpoint has a null count. The driver had no extra pairs. |
| `trials / release` | `key` | Three signed positions on each follower, with the original loaded state digest, control digest and release result |
| `starts / loaded` | `key` | Aligned mobile positions and fixed anchors at the start of each release |
| `states / isolated` | `key` equals rotor ID | Endpoints of the seven relaxations starting from drawings |
| `states / released` | `key` equals trial key | Every available endpoint starting from the aligned coordinates |

The lists `site_i`, `site_j` and `distance_A` in the signed table are parallel. Indices are zero-based within the local rotor. Read the [original signed measurements](held-shapes.md#read-a-loaded-gear) with the same key for the full pair before alignment. Keep all observations and rotations of a drawing together in any evaluation split. These [close pairs](close-carbons.md) are a geometric screen. The archive does not label new chemical bonds.

To build the tables from the published reports and the two [earlier public archives](close-carbons.md#reproduce-the-comparison), see the [packer](../scripts/workshop/pack_released_shapes.py). It reconstructs the starts from the original two-gear arrays, compares the geometry with the underlying drawings, checks the isolated state digests and recomputes every release decision.
