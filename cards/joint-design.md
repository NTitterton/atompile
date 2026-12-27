# AtomPile Joint Design

Can a designer improve a gear pair by changing the teeth and the mounting together? Choose one of eight assembled drives. A second player picks the operating condition to emphasize. Each pair of actions has a measured payoff, including when the gears collide, lose contact or never seat. This game uses one S8–H16 hydrocarbon pair, with an eight-tooth driver and a 16-tooth follower.

{{COUNTS}}

## What worked on the reserved installations?

Among the seven earlier GPT-OSS suggestions, the joint policy always kept the S8 driver intact. It chose cut 059 on H16 in 97 requests and 060 in the other 15. On 112 reserved requests it passed 149 of 448 launches, with 10 requests passing all four. The intact assembly passed 16 launches and no complete request. The mean score rose from 0.00936 to 0.12137. The 90% paired interval for the change was 0.09581 to 0.12933.

The simplest strong control used cut 059 for every request and still chose a mounting per request. It passed **154 launches** and the same number of complete requests, scoring 0.12262. Direct reward and the final selector without the extra GPT-OSS observation chose exactly the same assemblies as self-play. The evidence favors access to better teeth. It gives no measurable advantage to the learned opponent in this comparison. Halving the time step changed 16 of 1,180 pass flags across the refinement panel. See [results and controls](https://github.com/NTitterton/atompile/blob/main/docs/joint-design.md#what-changed-on-the-112-reserved-requests).

## Play from a single training batch

The two small training tables suffice. Join on `id`. Actions 0 through 7 use the suggested menu. Use `[0, 8, 9, 10, 11, 12, 13, 14]` for the equally sized control menu. Program 0 leaves the teeth intact and still chooses a mounting. The other 14 remove repeated rows on one rotor and cap the exposed bonds with hydrogen. A frozen selector proposes the mounting for each program.

```python
from datasets import load_dataset
import numpy as np

def first(name):
    rows = load_dataset("nicktitterton/atompile", name, revision="joint-design",
                        split="train", streaming=True)
    return next(iter(rows))

obs, grades = first("requests"), first("payoffs")
assert obs["id"] == grades["id"]
print(obs["prompt"])
d = np.asarray(grades["credit"])[:8]
game = (d.mean(axis=1, keepdims=True) + d) / 2
print("Eight designs by four stresses", game.shape)
print("Scores against the worst pure stress", game.min(axis=1))
digits = np.unravel_index(obs["actions"][0], (5, 5, 3))
print("First mounting code", "".join(map(str, digits)))
```

A design action selects a row. A tester action selects a column in nominal, near, far, reverse order. The cell gives the designer's reward and the tester receives its negative. For evaluation, commit the design first and take the smallest entry in its row. Credit is the fraction of charged work reaching the load on a successful launch and zero otherwise. A robust installation passes all four conditions. Count `passed` separately, since a small positive mean can hide failures.

## Train without opening the answers

- `requests` contains the original text, serialized brief, position in its operating group and the [GPT-OSS-120B](https://huggingface.co/openai/gpt-oss-120b) observation. The `hidden` vector has 2,880 channels. The 33 `request` numbers describe the task. Each of 15 `candidates` has 102 features from the two gears, the mounting and four approximate motion estimates. The 15 `actions` index the XYZ codes in [layout.json](provenance/layout.json). A code is a location within that brief's own grid.
- The designer and tester each see the same request and one eight-option menu. The frozen backbone saw a text request for the **intact pair**. The new designer uses the same recorded language state for every option and separate physical features for each cut. Measured outcomes and hidden errors belong outside both players' observations.
- `payoffs` contains 15 × 4 direct grades per request. The installation perturbations in `installations` are shared by every competing assembly on one request. The same mounting can behave differently on different installations. The game reuses physical simulations as often as needed, so a million sampled rounds do not represent a million independent trials.
- `choices/test` includes the submitted decisions, three physical searches, two diagnostic swaps and the strongest available option per menu **after** examining the direct outcomes. Filter out `hindsight` before ranking policies. Several policies can use one physical measurement.

Use only training rows to fit policies and normalize the features. The 160 training, 48 validation and 112 test requests retain whole operating briefs. They reuse text from the earlier Full Turns study of the intact pair with different perturbations. These 112 requests test new installations for this study. They cannot establish transfer to unseen language, gear sizes or materials. The [Edited Fields branch](https://huggingface.co/datasets/nicktitterton/atompile/tree/edited-fields) instead splits by edit. Its stationary fields for all 15 pairs are inputs here.

## Recover a physical launch

Join `launches` by split, `id`, `program`, three-character `code` and `case`. Filter to `first_stage` for the 15 proposals. The `test` split adds the unique assemblies needed for the controls and swaps. The `refine` split repeats a subset of those test assemblies at 2.5 fs instead of 5 fs. Use the matching test request, choice and installation. Keep both time steps together in any uncertainty calculation.

The simulator records the actual shaft spacing and axial offset in Å, the starting tooth index, pitch period in ps, signed viscous load in pN nm, step size in ps and diameter multiplier. The contact model uses rigid parts, ideal guides and prescribed input motion. `failed` lists violated limits. Unseated cases retain the setup and reason without motion readings. The `utility` column of a single launch is the legacy single-condition objective for its stated goal. Use `credit` for the four-condition game. Reported work and stored energy changes use eV. See the [motion checks](https://github.com/NTitterton/atompile/blob/main/src/nanollm/gears/mount_report.py) for the exact bookkeeping.

The three shared reference tables `programs`, `sites` and `bonds` cover all designs. `field_split` refers only to the separate stationary field release. The [reader](https://github.com/NTitterton/atompile/blob/main/src/nanollm/gears/joint_archive.py) reconstructs the starting pose of any seated launch. The drawings have zero-based atom indices within each part and positions in Å. These rigid simulations do not test lifetime under thermal motion or manufacturability.

[Method and replay instructions](https://github.com/NTitterton/atompile/blob/main/docs/joint-design.md) · [Protocol](provenance/joint-design.json) · [Menu](provenance/joint-menu.json) · [Frozen choices](provenance/joint-lock.json) · [Analysis](provenance/analysis.json) · [Per-decision scores](provenance/decisions.csv)

Derived from Tom Moore’s [Diamond Machine Parts](https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3), files `Diamondback Blocks/8T_gear.mmp` (SHA-256 `{{S8}}`) and `Diamondback Blocks/16T_gear_hex.mmp` (`{{H16}}`). Preserve the [original notice](provenance/Diamond_Machine_Parts.LICENSE). [Catalog](provenance/catalog.json) · [Objects](provenance/objects.csv)
