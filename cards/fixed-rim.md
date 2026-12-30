# AtomPile Fixed Rim

**Work in progress · public practice data.** Choose one gear for every shaft offset and signed load. See how a change that hurts on its own can help in combination. The S8 driver and H16 follower weigh 115,570.736 Da together. All 32 combinations change only five of the sixteen teeth. A further 17 drawings enter the experiment on gears selected separately for different mounting angles.

[Try a two-tooth move](https://github.com/NTitterton/atompile/blob/main/docs/fixed-tables.md) · [Inspect the drawing](https://github.com/NTitterton/atompile/blob/main/examples/assembly/five-teeth.png) · [Read the experiment](https://github.com/NTitterton/atompile/blob/main/docs/fixed-rim.md) · [Source training grid](https://huggingface.co/datasets/nicktitterton/atompile/tree/whole-pattern)

**The five edits helped on the training grid and hurt on the fresh test grid.** Compared with repeating cut 0, `3000000000033303` reduced worst squared torque error by 2.40% during selection. At the new settings it raised the worst error by 10.85% and the mean by 6.28%. The repeated cut won the test comparison among all 32 subsets. This makes the archive useful for testing whether a proposed repair transfers. The two grids differ in shaft placement, loads and angular sampling.

{{COUNTS}}

## Read a cost

```python
from datasets import load_dataset
rows = load_dataset("nicktitterton/atompile", "costs", revision="fixed-rim",
                    split="train", streaming=True)
sample = next(iter(rows))
print(sample["word"], sample["site"], max(sample["cost"]) / (256 * 1000**2))
```

## Tables

- `sites` gives the order of the drawings and loads for each installation, with the offsets into the other tables and a digest of the signed values. Shaft distances are in milliångströms. Positive and negative loads alternate in order of increasing magnitude.
- `costs` holds one row per installation and drawing. Divide each integer by the number of angles times 1,000² to obtain the mean squared input torque error in (pN nm)². For a single robust gear take the maximum across loads **and** installations after fixing a word. Smaller is better.
- `panels` holds the 60,325,888 signed responses. Each row lists the errors for one drawing at one angle. Divide `turn64` by 64 for shaft motion in tooth pitches. Divide signed ticks by 1,000 for pN nm, except for stop codes −2,147,483,648 through −2,147,483,642. These cost 6,000². Clip other errors to ±3,000 pN nm before squaring.
- `selections` lists the training winners for five allowed periods under nine choices of mounting information. `designs` describes the 49 unique drawings, of which 32 have a five-bit subset index. Each set bit replaces cut 0 with cut 3 on teeth 0, 11, 12, 13 and 15 in ascending bit order. A digit specifies the cut at a tooth.
- `rotors`, `edits`, `layouts` and `excluded` repeat the geometry kit from Whole Pattern. The layout list includes other controls used to reconstruct the shared core. Use `designs` to identify the drawings in this comparison.

The 256 training angles, 38 torques and 64 installations reuse Whole Pattern training data. The fresh simulation sampled 512 angles, 36 different torques and 64 installations at eight new offsets. The same 32 subset drawings appear on both grids. They were chosen after the training search. Never randomly split the angles to measure generalization. These equilibrium scores cannot establish motion under load, efficiency, flexibility or a real machine's lifetime.

New data © 2026 Nick Titterton, CC BY 4.0. Drawings derive from Tom Moore’s [Diamond Machine Parts](https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3), `Diamondback Blocks/8T_gear.mmp` (SHA-256 `{{S8}}`) and `Diamondback Blocks/16T_gear_hex.mmp` (SHA-256 `{{H16}}`). Tooth and body edits include new cut surfaces and added hydrogen. Keep the [original notice](provenance/Diamond_Machine_Parts.LICENSE) and [source credits](provenance/catalog.json).
