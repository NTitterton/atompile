# Will a consistent start survive direct contact?

Out of [229 initially successful repairs](repair-sensitivity.md#which-setting-changed-the-verdict), eight gained a start and lost none in **every** combination of grid, timestep and inertia calculation. A separate 1.25 fs check left four of them. Only two recovered a specific start under all nine settings. Both proposals changed the same tooth, and both restored start 3 in the estimates.

Those simulations used interpolated contact fields. The [direct test](../configs/common-gains.json) evaluates the contacts during the motion of the complete rigid gears. It asks a question the screens cannot answer. Do both edits restore start 3 while preserving **every working start** at each of the two direct step sizes?

## Which edits earned a test?

The [saved choices](../reports/common-gains-plan.json) identify the following eight drafts by their zero-based index in [Preserve](protected-starts.md). The column for a common gain shows the intersection of starts recovered across the nine settings. A gain remains visible even on an edit that broke a different start. Tooth and start indices begin at zero.

| Draft | Proposed by | Tooth and change | Won at 1.25 fs | Common gain | Primary |
| ---: | --- | --- | --- | --- | --- |
| 244 | Both | 9, 1 → 0 | Yes | 3 | Yes |
| 257 | Both | 8, 1 → 0 | No | 115 | |
| 415 | Both | 10, 0 → 1 | Yes | None | |
| 928 | Self-play | 9, 1 → 0 | No | 123 | |
| 1,257 | Estimate | 7, 0 → 1 | Yes | None | |
| 1,539 | Both | 10, 0 → 1 | No | 13 | |
| 1,739 | Both | 9, 1 → 0 | Yes | 3 | Yes |
| 1,790 | Both | 8, 1 → 0 | No | 115 | |

“Both” means the combined statistical estimate and the protected self-play ensemble proposed the same edit. These eight cases were selected for stability in the estimates. They cannot be used to rank designers.

## What counts as a direct win?

Start 3 is the reverse start from rest with prescribed speed at opening zero. Require the unedited gear to fail that start and the edit to pass it at **both 5 and 1.25 fs**. A lost pass anywhere in the 128 launches at either resolution disqualifies the repair. We count the primary test as a success only if both nominated edits meet both requirements. An edit recovering a different start at both steps gets credit in a separate count.

Use the same S8 driver, H16 cut family, mounting and 925 pN nm brake setting as in [the original tests](indexed-motion.md). Run both motors, both directions and both initial speed conditions at each of 16 opening positions, before and after every edit. Report mean torque for matched launches that pass with both drawings at both steps. This check still uses rigid parts, a single installation and numerical integration. It cannot establish physical durability.

## Check the selection and repeat the launches

Build the [native kernels](../AGENTS.md#checks) and use a fresh `WORK` directory. The [runner](../scripts/workshop/common_gains.py) reconstructs the 229-edit panel from its masks. It rejects overlap with the earlier direct panels. A new selection uses `plan` first. Use the following with the published selection.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
p=3edfb2e76745dab99575b625b5838e46edef97a8908cdbd1f660f69842c63e42
direct() {
    python scripts/workshop/common_gains.py "$@" --plan "$p" --root "$WORK" --workers 2
}
direct inspect
for phase in measure repeat verify check
do
    direct "$phase"
done
```

To write fresh measurements run `direct record` before `verify`. Each traversal has 4,096 launches grouped by drawing, timestep and opening. Repeat the 512 groups in reverse order on the same host. With published measurements, `direct check` runs the [scorer](../src/atompile/common_gains.py) without another integration.

## Did the two repairs work?

**Both recovered start 3 without losing a single working start.** The [direct measurements](../reports/common-gains.json) confirm the predicted gain on both integration grids. Both edits change tooth 9 from pattern 1 to pattern 0. The wheel pairs each weigh **115,570.736 Da** before and after. The self-play ensemble and the statistical estimate proposed the same edits.

The original starts completed the motion, but the teeth came too close. At opening zero with a reverse speed ramp from rest, the minimum distance divided by the atom pair’s contact length σ must be at least 0.68. Read `min_r_over_sigma` on the fourth record of the opening-zero group in the [direct archive](../reports/common-gains.json.gz). The threshold applies to the closest encounter during the launch.

| Draft | Drawing before → after | At 5 fs | At 1.25 fs |
| ---: | --- | ---: | ---: |
| 244 | `2223200001111130` → `2223200000111130` | 0.677465 → 0.680462 | 0.677464 → 0.680462 |
| 1,739 | `2202011101102211` → `2202011100102211` | 0.677465 → 0.680462 | 0.677464 → 0.680462 |

Both clear the cutoff by about **0.00046**. The grid change moves the closest approach by less than one millionth on each drawing. A change in brake setting or installation could still reverse the result.

## Did another start pay for the repair?

**Six of eight** edits gained at least one common start without losing a pass at either step. All eight recovered a start on both grids. Two broke an existing pass on just one grid. In particular, draft 1,790 improves its total by three and still fails the preservation rule.

| Draft | Passed at both steps, before → after | Gains on both steps | Loss on either step | Matched | Torque change in pN nm |
| ---: | ---: | --- | --- | ---: | ---: |
| 244 | 110 → 112 | 3 | None | 110 | +0.59221 |
| 257 | 112 → 112 | 115 | 21 at 5 fs | 111 | +0.01984 |
| 415 | 111 → 113 | 4 | None | 111 | +0.01670 |
| 928 | 111 → 112 | 123 | None | 111 | −0.23308 |
| 1,257 | 112 → 114 | 125 | None | 112 | −0.26344 |
| 1,539 | 114 → 115 | 13 | None | 114 | +0.02419 |
| 1,739 | 111 → 114 | 3 and 13 | None | 111 | +0.33062 |
| 1,790 | 110 → 113 | 115 | 29 at 1.25 fs | 110 | +0.18108 |

The first column of results counts starts that pass on both grids. A common gain requires **two previous failures**. For example, draft 244 also gains start 29 at 1.25 fs. It already passed at 5 fs, so it raises the total without qualifying as another common gain. Each loss in the table was a late-speed failure. Both had a start on the other grid with the same grade before and after the edit.

Torque uses each drawing’s lower mean reading across the two grids per matched start. Subtract the original average from the edited average. The two primary edits both raised this quantity. Two other edits recovered a common launch while reducing it.

The Spark produced 4,096 launches in each order, **1,387,008,000 integration steps per traversal**. An independent calculation read the raw outcomes, applied the 80 eV supply cap, recovered all pass sets and recomputed the matched torque differences from the drag update. Its largest discrepancy was below 5 × 10⁻¹⁰ pN nm. The field estimates gave seven false passes and thirteen false rejections across the 4,096 decisions. This panel was deliberately enriched for repairs that survived earlier screens.

## Can another wheel use this repair?

The two primary repairs switch tooth 9 from cut 1 to cut 0. [Opposite Teeth](opposite-teeth.md) tests whether the useful edit moves to tooth 1 when the starting position advances eight pitches. It uses new backgrounds and keeps both old pairs as controls.
