# AtomPile Start Repairs

**Public practice data, work in progress.** Can one changed tooth rescue more starts? Each question supplies a 16-tooth follower and the outcome of 128 simulated starts against an eight-tooth driver. Choose one of 48 equal-mass replacements. Accept the trial only if it passes strictly more starts at the nominal 925 pN nm brake setting.

[Reader and environment](https://github.com/NTitterton/atompile/blob/main/docs/start-repairs.md) · [Study rules](provenance/rules-launch-repair.json) · [Proposals](provenance/launch-picks.json) · [Grades](provenance/launch-repair.json)

On 128 new drawings, a table of average gains learned from the 512 training drafts added **425 passing starts**, the three-seed self-play ensemble added 321, and the best edit on each drawing in hindsight would add 768. Every accepted trial had to improve on its own draft. Requiring a pass at both finer timesteps gave the table 424 more starts and the ensemble 291. With direct contact forces, the table improved the first new drawing by one start at the intersection of the two finer steps. The ensemble lost one before fallback. Neither method improved the uniform example.

{{COUNTS}}

## Try the first question

```python
from datasets import load_dataset

rows = load_dataset("nicktitterton/atompile", "requests", revision="start-repairs",
                    split="test", streaming=True)
q = next(iter(rows))
print(q["prompt"])
```

The 512 training drafts, 128 fresh tests and 16 familiar examples have separate splits. Keep entire drafts together. Use only training trials to learn a policy. The test choices, feedback, follow-up checks and answers are public, so independent comparisons need new sealed examples. The full scoring game works on CPU.

## What can the data show?

Each group of 49 trials starts with the original drawing under action −1. For action `j`, change tooth `j // 3` to alternative `j % 3` among the remaining cuts in increasing order. The low bit of each hexadecimal mask represents the first start. The reserve mask uses tighter tolerances. The primary reward is the positive part of the net change in pass count. The original number gained and lost is also recorded. The eight conditions are repeated across 16 positions. The game adds an adversarial choice of condition for training.

The complete neighborhoods use an estimated force field at 20 fs. The two fine estimates cover the two prespecified policies and their drafts. Direct contact forces cover only two requests, one new and one familiar. Prior controls are reused. A reliable start in the follow-ups passes at both 5 and 1.25 fs. The rotor coordinates are stored in local frames in Å. Bonds use zero-based indices. These are short rigid-rotor simulations with one driver and setting. They cannot establish fatigue life, stability under heating or physical operation.

New data © 2026 Nick Titterton, CC BY 4.0. Drawings derive from Tom Moore’s [Diamond Machine Parts](https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3). The reference drawings are `Diamondback Blocks/8T_gear.mmp` (SHA-256 `{{S8}}`) and `Diamondback Blocks/16T_gear_hex.mmp` (SHA-256 `{{H16}}`). Tooth edits include new cut surfaces and added hydrogen. Keep the [original notice](provenance/Diamond_Machine_Parts.LICENSE) and [source credits](provenance/catalog.json).
