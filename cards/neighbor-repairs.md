# AtomPile Neighbor Repairs

**Public research edition, work in progress.** A gear has failed some of its starts. Which one of 16 teeth would you change? Choose a different cut without increasing mass, then keep it if the gear passes more starts under the same load.

This follow-up has 512 new questions and **25,088 trials**. Each group includes the unedited drawing and all 48 permitted replacements. The screen measures 128 starts for each drawing at a nominal brake setting of 925 pN nm. It uses rigid gears and an estimated contact field. All results are simulated.

[Read the study](https://github.com/NTitterton/atompile/blob/main/docs/neighbor-repairs.md) · [Predeclared rules](provenance/rules-neighbor-repairs.json) · [Saved choices](provenance/neighbor-choices.json) · [Grades](provenance/neighbor-results.json)

Fitting nearby pairs of teeth gained 1,919 starts after fallback, compared with 1,606 for a table of substitutions. Adding GPT-OSS-120B self-play gained three more, a difference of 0.006 per drawing with a paired 95% interval of −0.031 to 0.041. The two finer estimates together put the rule ahead of the learned correction by 18. On the first four requests the rule and corrected ensemble proposed identical repairs. Direct simulation confirmed a gain on all four, but three of them lost at least one previously successful start.

## Ask a question

```python
from datasets import load_dataset

problems = load_dataset(
    "nicktitterton/atompile", "requests",
    revision="neighbor-repairs", split="test", streaming=True,
)
q = next(iter(problems))
print(q["id"], q["prompt"])
```

Use only the requests table for evaluation prompts. IDs run from 656 to 1,167. The 512 training drawings are in the separate [Start Repairs training file](https://huggingface.co/datasets/nicktitterton/atompile/tree/start-repairs/data/trials/train). The entire neighborhood of a fresh drawing is disjoint from the previous training and evaluation neighborhoods, even under cyclic rotation. With the outcomes now public, a new blind comparison requires another draw.

{{COUNTS}}

## Reading the data

- In each group of trials, −1 marks the original. Move `j` changes tooth `j // 3` to choice `j % 3` in the sorted list of the three unused digits. The low bit of a mask describes the first start. Gain after fallback is the positive part of the net change in passes. Always inspect gains and losses together.
- Read the decisions by designer or tester. Observed uses the correct initial report. Swapped uses the next drawing’s report with wraparound. Both are graded on the same actual drawings. A tester names one of eight conditions. The 336 terms of the fitted estimate refer to the three-component coding of each cut. Divide the integer weight by its scale.
- Screening uses a 20 fs step. The smaller steps, 5 and 1.25 fs, cover the original drawing and the choices of the lookup table, neighbor estimate and corrected self-play ensemble. For a paired pass, the same start must work at both steps. An identical drawing is measured once per setting.
- The first four questions also have direct contact simulations. Their rotors use local coordinates in Å and zero-based bond indices. The archive stores per-launch outcomes, energy and force summaries. Reproducing every time step requires the simulator. Neither these four examples nor the larger screen establish a service lifetime, flexibility under load or operation in a physical prototype.

New data © 2026 Nick Titterton, CC BY 4.0. Drawings derive from Tom Moore’s [Diamond Machine Parts](https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3). The reference drawings are `Diamondback Blocks/8T_gear.mmp` (SHA-256 `{{S8}}`) and `Diamondback Blocks/16T_gear_hex.mmp` (SHA-256 `{{H16}}`). Tooth edits include new cut surfaces and added hydrogen. Keep the [original notice](provenance/Diamond_Machine_Parts.LICENSE) and [source credits](provenance/catalog.json).
