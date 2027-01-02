# Can a selected gear hold its load when the teeth bend?

The model's two cuts change teeth 0 and 11 on [the repeated rim](five-brake-design.md). We want to know whether the new gear can hold every sampled load that the original can hold, and how close its input torque comes to the ideal. We will apply the [Loaded Mesh](loaded-mesh.md) static test to the same nominees as [Third Grid](third-grid.md). Those motion tests ask a different question about starts and delivered work.

## Freeze the comparison

The [protocol](../configs/flexible-finals.json) was written after the one model answer was public and before relaxing any of the new drawings. The historical reference measurements were already known. Take the two-cut model and search answers from the fine field selection and the league and local final drawings from [Eight Moves](eight-moves.md). Keep every nomination regardless of its direct-motion performance. If different methods nominate an identical oriented wheel, run it once and keep the names attached. Leave a missing nomination empty.

Take 32 of the original 256 input angles. Number the driver pitches from 0 to 15. In pitch `p`, choose the phase `(5*p) % 8` in sixteenths of a pitch, then the phase half a pitch later. This gives two points in each pitch and visits each sixteenth twice. At each angle apply both +925 and −925 pN nm to the follower. Sign refers to a static output moment. The 64 requests per drawing are related views of a single machine.

## Compare the same loaded positions

1. Use the original lightweight S8 and H16 pair with 13,880 atoms. The output hub is at (81.5, 0, −5.75) Å relative to the input. Seat each drawing independently with the rigid contact calculation. Repeat the bisection in the reverse order and compare both historical drawings with their saved seats.
2. Hold the driver at the specified angle. Give the output hub one angular degree of freedom. Allow the other atoms to relax using the same LAMMPS AIREBO energy, applied work, stopping criteria and checks as Loaded Mesh. Start every request from its own rigid seat. Keep stops and rejected solutions.
3. Repeat each new calculation in another process on the Spark and require exact agreement of every available coordinate and force. Audit each endpoint twice, including a comparison of force moments to energy differences. Reuse the original signed records on exactly matching historical drawings.
4. Report how many of Uniform’s usable poses each candidate retains and which it gains or loses. On the exact signed poses usable on both, compute the RMS deviation of input torque from half the signed load. Report it at the initial seats and after relaxation. Also split by direction and report a sensitivity check excluding extra carbon neighbors.

The **primary test** is the two-cut model against Uniform. Require usable Uniform poses in both directions, zero lost poses and a strictly smaller matched relaxed RMS error. Show full coverage separately. Other comparisons, including the historical Indexed drawing, are descriptive. Since different candidates can have different usable subsets, also compute all torques on the subset common to every drawing.

These are zero-temperature checks of local equilibria. They say little about a gear completing a turn, working at temperature or surviving repeated use. A stopped solver leaves a question open. We count it against coverage without assigning that gear an invented torque.

## Reference check on the Spark

Before any new measurements, a fresh minimization and energy audit at position zero under the positive load recovered the archived Uniform positions, forces and diagnostic records exactly. The solve took about 91 seconds with 620 energy evaluations. It rotated the follower by 0.04093 radians from its initial seat. A separate replay at index 2 under positive load recovered the recorded solver stop. Both are known controls.

## Reproduce the calculation

Use the [contact build](../AGENTS.md#checks), [pinned LAMMPS library and potential](bevel-flex.md#reproduce-the-comparison), and a clean work directory. Set `LIB` to the full path of the calibrated `liblammps.so`. The [runner](../scripts/workshop/flexible_finals.py) checks the library and calibration sources against the old receipts. `solve` repeats the two controls above. It also rebuilds all 128 reference seats in both orders. These checks passed on the Spark.

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
test_script=scripts/workshop/flexible_finals.py
python "$test_script" solve --library "$LIB"
```

Set `TWO` and `EIGHT` to the published SHA-256 values of `reports/brake-refined.json` and `reports/eight-results.json` respectively. The two calculations below rebuild the selection and rigid seats before any new solve. Use `plan` only for a new run with an empty destination. Set `PLAN` to the SHA-256 of `reports/flexible-finals-plan.json` and `WORK` to a directory with space for the states.

```sh
python "$test_script" plan --two "$TWO" --eight "$EIGHT"
python "$test_script" review --two "$TWO" --eight "$EIGHT"
for phase in measure repeat audit recheck pack verify
do
    python "$test_script" "$phase" --plan "$PLAN" --library "$LIB" \
        --root "$WORK" --workers 5 || exit 1
done
```

To regrade a published set of records, use `python "$test_script" check --plan "$PLAN"`. This rebuilds the [comparison](../src/atompile/flexible_finals.py), including the selection and seats, from the archived numerical evidence. It needs the rigid kernels and no new minimizations. The per-atom checks require the original endpoint states or a new run.

The first three digits of a pose key give the input index. `p` and `m` indicate positive and negative load. The drawing follows in its original orientation. Historical states keep their original keys in `source_key`. The new compressed file contains only newly measured requests. Each endpoint hash covers six little-endian 64-bit floats per atom, with position in Å followed by force in eV/Å. An endpoint can exist even if the pose did not qualify for the torque comparison.

[Held Shapes](held-shapes.md) describes the reusable tables of poses, forces, failed attempts and linked reference states. Its small measurement table supports scoring without an optimizer.

## Which teeth enter this test?

The [frozen set of signed poses](../reports/flexible-finals-plan.json) has six distinct wheels. The two selection reports fix four new ones. All six use the same angle schedule and the same driver.

| Source | Oriented follower | Signed poses |
| --- | --- | ---: |
| [Two Cuts designer](brake-players.md) | `1000000000010000` | 64 |
| Two Cuts search | `0000000103000000` | 64 |
| [Eight Moves designer](eight-moves.md#which-individual-designs-go-to-direct-contact) | `1010100000010101` | 64 |
| Eight Moves local rule | `0010000001000000` | 64 |
| Uniform, historical | `0000000000000000` | 64 |
| Indexed, historical | `3010100233132320` | 64 |

Both seat calculations on the Spark produced the same plan. Regrading the old requests gave 32 usable poses for Uniform, 13 failures and 19 unresolved cases. Indexed kept the 32 and gained five. On the 32 shared poses its relaxed RMS torque error was 160.02 pN nm, above Uniform's 131.31 pN nm. Those are reference values for the four new comparisons.

## Could the flexible model hold the same poses?

**The learned two-cut gear lost two of Uniform’s 32 usable poses.** Its relaxed torque error on the 30 shared poses decreased from 134.53 to 133.18 pN nm, but the lost cases at `243-m` and `251-p` rule out a win. The [full report](../reports/flexible-finals.json) includes both directions and every unresolved attempt.

| Wheel | Usable | Failed | Unresolved | Gained / lost vs Uniform | Common rigid RMS | Common relaxed RMS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Uniform | 32 | 13 | 19 | 0 / 0 | 166.46 | 136.64 |
| Learned two cuts | 30 | 15 | 19 | 0 / 2 | 166.55 | 135.27 |
| Search two cuts | 34 | 14 | 16 | 2 / 0 | 166.49 | 136.44 |
| Whole rim, self-play | 29 | 16 | 19 | 0 / 3 | 166.56 | 135.60 |
| Whole rim, local | 32 | 13 | 19 | 0 / 0 | 166.45 | 136.99 |
| Indexed | 37 | 15 | 12 | 5 / 0 | 187.92 | 166.74 |

The last two columns compare torque errors in pN nm at the **29 signed positions shared by all six wheels**. The pairwise comparisons use more positions when possible. Search kept all 32 of Uniform’s positions, gained two negative loads and reduced the matched RMS by just 0.08 pN nm. Splitting the load signs shows a decrease of 0.32 for negative and an increase of 0.31 for positive. This small difference comes from a secondary comparison.

No wheel covered all 64 signed poses. The extra carbon-neighbor screen excluded **every usable pose**, including Uniform’s. We cannot estimate the torque change on an unaffected subset. A close pair within the outer cutoff alone does not demonstrate a new bond.

The Spark repeated the 256 new requests. Of those, 255 returned atom states. We audited each twice. With the 128 earlier requests there were 382 endpoints containing 5,302,160 atom records. The largest discrepancy between force and energy torque checks on the new states was 0.00202 pN nm. A numerical check of the forces leaves the underlying equilibrium and material assumptions open.

[Remove the driver and the external torque](close-carbons.md#which-pairs-also-appeared-in-isolation) and the same seven close pairs still occur on each follower. All seven occurred together in each of the 194 usable poses above. Another pair appeared in 78 of those poses.
