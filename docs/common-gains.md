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
