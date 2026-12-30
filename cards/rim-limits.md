# AtomPile Rim Limits

**Public practice data, work in progress.** Find the lightest compliant gear that bends enough at the lower torque, stays inside its limit at the higher torque and returns to its original position in both directions. The gear has a rigid support and a free rim. Forces act at specified carbon sites.

[Play the mass challenge and inspect a failure](https://github.com/NTitterton/atompile/blob/main/docs/rim-limits.md) · [See the drawings](https://github.com/NTitterton/atompile/blob/main/docs/load-paths.md) · [Service trial rules](https://github.com/NTitterton/atompile/blob/main/docs/service-loads.md) · [Scores](provenance/service-loads.json)

**The lightest gear depends on the load.** A repeated cut won at 875 pN nm (124,663.512 Da per pair). At 1,070 the nine irregular openings won at 125,077.509 Da, 2.11% lighter than the best passing repeated design. At 1,265 only the intact control passed. Of ten nominated designs, one irregular gear met the deflection bounds for all 24 pushes but missed a single return. Its largest residual displacement was 0.223 Å against a 0.01 Å limit. Try changing the scoring rule and see which design you would pick.

{{COUNTS}}

## Inspect a signed load

```python
from datasets import load_dataset

rows = load_dataset("nicktitterton/atompile", "loads", revision="rim-limits",
                    streaming=True, split="threshold")
for r in rows:
    if r["gear"] == "reinforced" and abs(r["torque_pN_nm"]) == 409:
        print(r["torque_pN_nm"], r["deflection_mdeg"], r["passed"])
```

Compare unrounded values to the 20–40 millidegree band. The positive 409 pN nm push is above it. The negative one is inside it. Both round to 40.00. The return also has limits on energy and on each atom’s displacement. See the [precision check](https://github.com/NTitterton/atompile/blob/main/docs/torque-precision.md).

## Structure

- `rotors/geometry` has unrelaxed coordinates, atomic numbers and bonds. The driver by itself has its own mass in `pair_mDa`. Every follower includes that driver in the stated mass. `plans/settings` fixes the study assignments and predictions.
- `proposals/search` records every attempt to cut or restore material on two searches, including invalid and repeated drawings. One uses circular openings and the other can choose individual carbon sites. Positions of the teeth and hub are kept.
- `trials` stores the full scalar records. `loads` gives individual signed outcomes and the force fractions scaled by a billion. `states` stores arrays in the same site order as the drawing. Each site has coordinates in Å and internal forces in eV/Å. The external load and fixed support are separate.
- `opposed` includes four familiar controls. `conditioned` uses the release after the same negative push as a new starting point on two of those controls. Its two starting arrays repeat states in `opposed`. Keep the original failed trial with the later diagnostic. `paths` uses ten nominees at 1,000 pN nm. `service` uses those ten and two controls on a common three-level grid. `threshold` tests neighboring torques on three earlier bodies. `precision` continues or repeats a subset of the threshold cases with tighter force tolerances. There is no new release on those rows. The returned and overall pass fields are null.

Keep related shapes, load signs, reference states and tolerance refinements together when splitting data. A repeated endpoint can occur in more than one trial. Static deflection cannot establish the mechanical power or efficiency of a moving transmission. The variation under changes to a numerical tolerance is not a material uncertainty estimate.

New data © 2026 Nick Titterton, CC BY 4.0. Drawings derive from Tom Moore’s [Diamond Machine Parts](https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3). The reference drawings are `Diamondback Blocks/8T_gear.mmp` (SHA-256 `{{S8}}`) and `Diamondback Blocks/16T_gear_hex.mmp` (SHA-256 `{{H16}}`). Tooth and body edits include new cut surfaces and added hydrogen. Keep the [original notice](provenance/Diamond_Machine_Parts.LICENSE) and [source credits](provenance/catalog.json).
