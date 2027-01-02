# Will a different nominal spacing work for every start?

[Split Mount](split-mount.md#two-additional-starts-across-all-three-spacings) found two failures on the lighter wheel. Both occurred in reverse with the shafts far apart. If we bring the shafts closer together, do we recover those starts without creating new failures at the near edge?

## Move the whole tolerance window

Set the nominal shaft spacing to **80.25 Å**. Compare it to the earlier 80.50 Å setting on the same split wheel. Keep the allowed shift of ±0.25 Å and test every 0.125 Å, including the center and both endpoints.

| Center | −0.25 Å | −0.125 Å | 0 | +0.125 Å | +0.25 Å |
| --- | ---: | ---: | ---: | ---: | ---: |
| Proposed 80.25 Å | 80.000 | 80.125 | 80.250 | 80.375 | 80.500 |
| Intermediate 80.375 Å | 80.125 | 80.250 | 80.375 | 80.500 | 80.625 |
| Original 80.50 Å | 80.250 | 80.375 | 80.500 | 80.625 | 80.750 |

We selected the proposed center using the earlier 5 fs and 1.25 fs results at 80.25, 80.50 and 80.75 Å. We fixed the [protocol](../configs/mount-window.json) before looking at the 0.625 fs outcomes or measuring any of the other four spacings. The intermediate center and the results for parent 032 are secondary comparisons. We report all three centers even if a different one scores best.

A **win** requires three things on the [split wheel](split-paths.md#the-repaired-start).

1. All 32 starts must work at all five spacings and all three time steps for the proposed center.
2. This count must exceed the count at the original center.
3. Mean credited brake work per kDa must increase. Compare the same 160 combinations of opening, direction and relative shift in each window.

## How to score a start

Use the same eight-tooth driver and the 16-tooth follower. For every spacing, seat both rotors and launch them from rest at all 16 openings in both directions. Failed seating earns zero. Use the 535 pN nm motor, 1,070 pN nm brake, −5.75 Å axial offset and the [original controller](common-drive.md#same-brake-same-motor). Keep feedback every 2 ps for 84 ps and allow the rotors to move through three consecutive 672 ps intervals with no reset.

Apply the [same limits](finer-mount.md) separately to every interval at 5, 1.25 and 0.625 fs. A failure in any interval at any step counts as a miss. On a pass, take the smallest of the three per-step mean brake works. Divide the sum across all 160 cases, with zero for misses, by 160 and by the moving mass in kDa. To see how a change affects delivery, pair the starts by direction, opening and **relative shift**. Count recovered and lost starts separately from the change in work where both pass.

Reconstruct the 576 signed launches on the earlier three spacings from Split Tolerance and [Finer Mount](finer-mount.md). Reuse each common spacing wherever it appears in the table. The four new spacings require 768 launches across the two wheels, up to 1,341,849,600 integration steps and 55,910,400 additional controller steps. Run the set again in reverse order on the same host. Count each launch once.

A perfect result here would cover only the sampled points. A rigid trajectory measures the effect of the geometry and moments of inertia on the drive. The existing flexible twist tests run separately with the gears stationary. Neither test establishes durability.

## Replay the drive

Run `python scripts/download_experiments.py split-tolerance` for the [Split Tolerance files](split-mount.md#replay-a-drive-at-three-spacings) and the project Python environment. Set `PREVIOUS` to the SHA-256 of `reports/finer-mount.json` and `WINDOW` to that of `reports/mount-window.json` when the corresponding studies finish.

```sh
export PYTHONPATH=src
run=scripts/workshop/mount_window.py
manifest=2b61a5f8cf3a8ff12860ee2556aa3b61ff53e3669bc1b9dedd2f845c8ccce598
python "$run" inputs --manifest "$manifest"
python "$run" check --manifest "$manifest" --previous "$PREVIOUS" --sha256 "$WINDOW"
```

The [reader](../src/atompile/mount_window.py) reconstructs the earlier 576 results from Split Tolerance and the third step archive. A new trial shares its nominal input’s wheel, forward or reverse command, clock, feedback law and time step. The [simulation](../src/nanollm/workshop/mount_window.py) solves for a new starting angle at each spacing. All six releases at the same opening and spacing on one wheel must agree exactly, across both signs and all three steps.

For a new measurement use the contact build and a fresh working folder. Exact replay depends on the recorded native build. Run the four historical controls before measuring. Keep all working files for the reverse pass. To create the archived pair of outputs use `record` before `verify` in a checkout where the two mount-window reports are absent.

```sh
sh scripts/build-contacts.sh
for phase in control measure repeat
do
    python "$run" "$phase" --manifest "$manifest" --workers 4 --root runs/window || exit 1
done
python "$run" verify --manifest "$manifest" --root runs/window --previous "$PREVIOUS"
```
## Inspect an opening across spacings

[Download Shaft Windows](https://huggingface.co/datasets/nicktitterton/atompile/tree/shaft-windows) to replay the complete comparison with the [reader](../src/atompile/shaft_windows.py). The verified manifest SHA-256 is [`feec9d7c279c62e2fc2679e3501126f83b8c65744f4efb6e678348a9155e2129`](https://huggingface.co/datasets/nicktitterton/atompile/blob/3af93b471c8a242a4ffc3e39d8608f48ad7ce79c/manifest.json).

To count working starts at all three centers, use the [table downloader](data.md) from a checkout with the hub dependencies installed.

```sh
python scripts/download_tables.py shaft-windows --table coverage recorded --limit-mb 5
```

```python
from atompile import shaft_windows as sw

db = sw.evidence()
for wheel in sw.test.WHEELS:
    for center in sw.test.CENTERS:
        starts = sw.matched(db, wheel, center)
        print(wheel, center, sum(s["passed"] for s in starts), "of", len(starts))
        for start in starts:
            if not start["passed"]:
                print(start["position"], start["direction"], start["patterns"])
```

The five strings run from the near edge to the far edge. Within each string the digits mean pass (1) or fail (0) at **5, 1.25 and 0.625 fs**, in order. At a given spacing the same signed launch can appear in three window summaries. Use `coverage` for distinct spacing cases and `windows` to compare nominal settings.

For the underlying movement, download the full [experiment](data.md) with `python scripts/download_experiments.py shaft-windows`. This example shows how to look up the reverse launch at opening zero and replay the grades using only the released data.

```python
from atompile import shaft_windows as sw

db = sw.evidence()
for spacing in sw.test.SPANS:
    key = (sw.test.CHILD, spacing, 0, "cold_reverse", "0.625fs")
    trial = sw.inspect(db, key)
    print(spacing, trial["source"], trial["score"]["failed"], trial["score"]["work_eV"])
print(sw.replay(db))
```

For a fresh simulation use the original launch commands above. The controller settings, earlier trials, atom geometry and measurement history travel with the archive. Each of the 576 earlier launches appears once in this comparison. The 384 starts from [Split Tolerance](split-mount.md) also appear in that earlier archive.

## The near edge costs more than the far edge

**Keep 80.50 Å among these three choices.** At the proposed center of 80.25 Å, only 17 of the 32 starts on the split wheel worked across the five spacings and all three time steps. The [original window](../reports/mount-window.json) kept 29. Neither window worked for every start.

| Center, Å | Parent starts / 32 | Split starts / 32 | Parent work, eV/kDa | Split work, eV/kDa |
| ---: | ---: | ---: | ---: | ---: |
| 80.500 | 25 | 29 | 0.297261 | 0.307183 |
| 80.375 | 25 | 26 | 0.291151 | 0.301168 |
| 80.250 | 18 | 17 | 0.271166 | 0.273378 |

A center can look excellent in isolation. At exactly 80.25 Å and 80.50 Å the split wheel passed **32 of 32** on all three grids. At 80.00 Å it passed just 18, against 30 at the opposite outer edge of 80.75 Å. Comparing the same opening, direction and relative shift across 160 cases, moving the center inward gained three passes and lost 20 on the split wheel. The original center also did better when we required only the two shortest time steps, 30 starts to 17.

| Shaft spacing, Å | 80.000 | 80.125 | 80.250 | 80.375 | 80.500 | 80.625 | 80.750 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Parent | 19 | 26 | 31 | 32 | 31 | 29 | 29 |
| Split | 18 | 27 | 32 | 31 | 32 | 32 | 30 |

All 128 new seats were available. Both traversals reproduced the 768 new launches, covering 1,341,849,600 integration steps per traversal in addition to the controller steps. Reconstructing the seven spacings independently recovered the same pass sets and work comparisons.
