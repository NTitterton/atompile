# AtomPile Shaft Windows

**Work in progress.** Can an inward shift of 0.25 Å keep a gear pair moving at every tested opening, direction and spacing? Compare the lighter split wheel with its parent on a shared eight-tooth driver.

[Study and examples](https://github.com/NTitterton/atompile/blob/main/docs/mount-window.md#inspect-an-opening-across-spacings) · [Reader](https://github.com/NTitterton/atompile/blob/main/src/atompile/shaft_windows.py) · [Protocol](provenance/rules-mount-window.json) · [Results](provenance/mount-window.json)

The split wheel passed all 32 starts at both the old and proposed shaft separations. Including the four surrounding positions reduced that count to 29 at the original setting and 17 at the proposed setting. Across the same five relative shifts it delivered 0.307183 and 0.273378 eV per kDa respectively. These are rigid launches at sampled positions.

## Where a start failed

```python
from datasets import load_dataset

records = load_dataset(
    "nicktitterton/atompile", "coverage",
    revision="shaft-windows", split="recorded", streaming=True,
)
for row in records:
    if not row["passed"]:
        print(row["drawing"], row["span_A"], row["position"], row["direction"], row["pattern"])
```

- **coverage** has 448 rows for two drawings, seven spacings, 16 openings and two directions. The three digits in `pattern` indicate passage at 5, 1.25 and 0.625 fs respectively. A miss at any step gives zero credit. Otherwise use the smallest of the three mean brake works in eV per 672 ps interval.
- **windows** groups the five spacings around each center from −0.25 Å to +0.25 Å. Each of the 192 rows covers one signed start at one center. The sampled windows overlap. Count a physical launch once.
- **launches** provides the settings ID, motion histories, controller readings and failures by interval. Join `id` to **starts** for the original template. For a unique launch use drawing, spacing, opening, direction and integration step together. The reader reconstructs the actual settings and allows a missing trajectory only for failed seating.
- **rotors** contains the three atom frames with bonds. **plans** contains the source settings, reports and digests.

There are 384 earlier feedback launches from [Split Tolerance](https://huggingface.co/datasets/nicktitterton/atompile/tree/split-tolerance) in `reference` and 192 additional launches at 0.625 fs in `finer`. The `moved` group contains 768 launches at four new spacings. Repeated runs check reproducibility. They add no independent samples. The earlier two timing settings informed the proposed center, so keep this family together for train and test splits. Rigid motion at these sampled spacings cannot establish continuous tolerance or lifetime.

## Tables

{{COUNTS}}

## Credits

New data © 2027 Nick Titterton, CC BY 4.0. Drawings derive from Tom Moore’s [Diamond Machine Parts](https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3). The reference drawings are `Diamondback Blocks/8T_gear.mmp` (SHA-256 `{{S8}}`) and `Diamondback Blocks/16T_gear_hex.mmp` (SHA-256 `{{H16}}`). Interior edits include new cut surfaces and added hydrogen. Keep the [original notice](provenance/Diamond_Machine_Parts.LICENSE) and [source credits](provenance/catalog.json).
