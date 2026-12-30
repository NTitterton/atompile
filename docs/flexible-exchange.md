# Can the model make a flexible gear stronger without adding mass?

An [Open Exchange](open-exchange.md) player can take carbon from one exposed edge of a gear and fill a gap elsewhere. The teeth, mass and available material stay fixed. Training asks it to increase stiffness under eight separate pushes on the rim. The training environment treats the carbon bonds as springs. **Would the same edit help if every hydrogen and every carbon outside the hub could move?**

Here we let six methods choose one exchange each on the six previously tested [flexible gears](sector-flex.md#which-shapes-and-loads). We know the original gears’ responses and have seen the earlier menus of six edits. The new options exclude all of those edits. Keep the same supports, two contact sectors and signed loads on each parent and child.

| Starting drawing | Contact sectors | Legal choices | Mass of both gears, Da | Did the original return after all eight loads? |
| --- | --- | ---: | ---: | --- |
| fixed.240317.0420 | 0 and 4 | 285 | 122,103.554 | No |
| fixed.240318.0348 | 1 and 5 | 372 | 122,698.226 | Yes |
| fixed.240319.0488 | 2 and 6 | 192 | 121,789.252 | Yes |
| updated.240317.0412 | 3 and 7 | 242 | 122,404.084 | Yes |
| updated.240318.0134 | 0 and 4 | 185 | 122,383.924 | Yes |
| updated.240319.0164 | 1 and 5 | 327 | 122,203.419 | Yes |

The [parent record](../reports/flexible-exchange-parents.json) identifies each drawing, the number of options and the sectors. The measured part is the H16 follower. The mass includes the unmodified S8 driver. Every allowed trade must keep the carbon and hydrogen counts and the number of carbon bonds, pass the geometry checks and have an exact inverse. Rebuild the selected wheels and compare every support site, loaded site and applied force vector against the earlier fixture.

## Who gets to choose?

Use the original presentation of the chain inventory. Keep the first maximum in physical order for the base model and both engineering rules. **Estimate** adds the predicted effects at the two ends, holding the original displacement field fixed. **Linear** fits the training scores from the rounded chain features. Both decisions precede measurement of the revised gear.

For each trained strategy, three seeds gave us three individual designers. Give each designer one vote. Prefer the move with the most votes. When all three disagree, sum their scores for each of those three moves and take the largest. Break any remaining tie by physical order. This always returns one of the three actual proposals. The [voting rule](../src/atompile/flexible_exchange.py) uses no child outcomes and has no access to the two test sectors. Keep the individual choices in the record.

The three strategies are supervised training, further training against a uniform opponent and self-play. Count each of the six starting drawings once per method, even when several methods submit the same decision. Calculate the response of a shared choice only once per traversal.

## What counts as a successful change?

The [primary comparison](../configs/flexible-exchange.json) is the number of successful self-play choices minus the number of successful Estimate choices. Keep all six cases. Report every decision, including results on the five parents that returned and on the one that changed shape.

1. Relax the proposed gear at zero applied force using AIREBO with the original hub carbons fixed. Start eight independent pushes from this zero, applying ±500 and ±1,000 pN nm in each sector separately.
2. Use the [slope between opposite signs](sector-flex.md#what-is-stiffness-when-the-rim-can-bend) at each magnitude. All four measured stiffnesses must improve by at least **0.2%** over the parent at the same sector and load.
3. Release each push and relax again. In all eight cases [every site must return](rim-recovery.md#what-would-count-as-returning) within 0.01 Å of its own initial zero, and the internal energy within 0.00001 eV. A child can repair a parent that failed to return.
4. Require convergence, force and contact checks throughout. Repeat each calculation on the Spark. Keep any failure, including a solver stop, in the denominator.

Count successes in the spring model separately, first on the same two sectors and then on all eight. Report the extra half-sector rotation as a separate check. The original Open Exchange comparison across 440 drawings retains its own score. This is a small static transfer test. It cannot establish performance in moving contact, durability or thermal stability.

## Recreate the selection

From a checkout with the [simulation dependencies](../AGENTS.md#checks), verify the six parent geometries. The second step requires the GPT-OSS [Open Exchange proposals](open-exchange.md). It reads both sets of submitted scores to check their integrity, then uses only the original presentation for selection. Supply `--record` instead of `--verify` when building a fresh report.

```sh
job=scripts/workshop/flexible_exchange.py
python "$job" parents --verify
selection=$(sha256sum reports/flexible-exchange-parents.json | cut -d' ' -f1)
choices=$(sha256sum reports/exchange-choices.json | cut -d' ' -f1)
python "$job" nominate --selection "$selection" --choices "$choices" --verify
```
