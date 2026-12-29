# AtomPile Rebuild

An eight-tooth gear turns a sixteen-tooth gear under load. A first design has just faced eight different starts. Given the installation, those eight verdicts and a menu of six machines, can a designer use **one retry** to improve reliability? A second player tries to identify a start that the installed machine will fail.

[Study and commands](https://github.com/NTitterton/atompile/blob/main/docs/rebuild.md) · [Plan](provenance/plan.json) · [Paired results](provenance/results.json) · [GPT-OSS players](https://huggingface.co/nicktitterton/nanollm/tree/rebuild-players) · [Reconstruct atoms](https://github.com/NTitterton/atompile/blob/main/docs/rebuild.md#restore-a-measured-start-as-atoms)

{{COUNTS}}

## Measured result

Across 384 test installations at 5 fs, the unmodified draft scored 0.40674. Self-play with one retry scored 0.43793 and supervised learning scored 0.43490. The paired self-play gain over supervision was +0.00304, with a 90% bootstrap interval from −0.00152 to +0.00803. A rule using nearby training installations scored 0.45703. It passed all eight starts on 61 of 384 sites, compared with 47, 50 and 48 sites for the three self-play seeds. Self-play trailed supervision on the smaller sets run at a finer time step and for three times as long. These are rigid-rotor simulations in one family of gear pairs.

The [fit](https://github.com/NTitterton/atompile/blob/0d5d85b9d5167b71f4bdc7c63083afa2d91e10ef/reports/rebuild-fit.json), [offers](https://github.com/NTitterton/atompile/blob/f9abd70193ecf7065503ac97b96fb89fc72056e6/reports/rebuild-choices.json) and [installations](https://github.com/NTitterton/atompile/blob/54ee16b387cfad2ef3cf14cfbdb9ea24f6ec13a4/reports/rebuild-final.json) were committed before the corresponding next measurement. Evaluation keeps each original choice, even after a new simulation reverses the decision. Intervals resample whole installations after averaging the paired differences across seeds.

## Play a game

The initial assembly compensates for errors in shaft location and uses an intact S8 gear. All seven machines drive the same H16 follower with cut mask 963. Option A chooses a different fixed mounting. B compensates for measured errors on that mounting. C and D use one more corrected mounting, with S8 masks 0 and 128. E and F use another, with S8 masks 0 and 832. D and F cut carbon rows and add terminal hydrogens. Keep one mounting and one set of teeth for all eight starts.

| Digits | Drive | Start order |
| --- | --- | --- |
| 0–3 | Prescribed speed | Moving forward, moving reverse, forward from rest, reverse from rest |
| 4–7 | Constant motor torque | The same four starts |

The designer proposes a letter while the tester chooses a digit. After a complete draft, skip the retry. Otherwise test the proposal once. Install it only when its score strictly exceeds the draft's. The score is half the fraction of passing starts plus half a point for passing all eight. In a game against a particular tester, replace the fraction with the verdict of the chosen digit. The tester earns the negative of this reward.

From a [source checkout](https://github.com/NTitterton/atompile), download the training games and compute the full six-by-eight reward matrix for the first observation. To train against a live opponent, see the [PettingZoo environment](https://github.com/NTitterton/atompile/blob/main/src/nanollm/workshop/rebuild_env.py).

```sh
atompile download rebuild --table games train --limit-mb 10
```

```python
from atompile import rebuild_game as game

row = next(game.training())
print(row["prompt"])
print(game.matrix(row))
```

## Split by installation

| Stage | Installations | Measured starts | Maximum step | Pitches |
| --- | ---: | ---: | ---: | ---: |
| train | 1,408 | 78,680 | 20 fs | 16 |
| screen | 384 | 21,440 | 20 fs | 16 |
| test | Same 384 | 21,440 | 5 fs | 16 |
| refine | First 32 | 1,760 | 1.25 fs | 16 |
| endurance | First 48 | 2,656 | 5 fs | 48 |

**125,976 starts** include 33,624 existing [Shims](https://huggingface.co/datasets/nicktitterton/atompile/tree/shims) starts and 92,352 new simulations. Training excludes the 128 installations in [Mounting Repeats](https://huggingface.co/datasets/nicktitterton/atompile/tree/mounting-repeats). All four remaining stages share the `test` split. Hold them out together. The proposal inputs are the installation, the menu and the draft's eight `feedback` bits at 20 fs. Do not supply alternative verdicts, work, scores, deployment indices or later measurements to a policy.

- `games` lists the draft and A–F in this order. The same prompt remains attached to its repeated measurements. Labels for a given stage are in `passed`.
- `decisions/test` records 30 actions per site, including both kinds of model feedback and four control rules. Tester logits are raw. Subtract the matching base digit logits in float32. Each designer's `installed` index counts from draft 0 to F 6. Its proposed `action` counts from A 0 to F 5.
- For `measurements` use the game `id` and its `candidate` for the chosen machine, then join `drive` and `case`. Two letters may refer to one candidate. The screen combines the initial `opening` panel with the separate alternatives.
- `receipts` stores compressed JSON for the new measurements. Original Shims starts carry their own source identifiers. `rotors/geometry` supplies two intact and three cut graphs, with local positions in Å, zero-based bonds, retained and removed atom IDs and cap endpoints. Work is in eV, load in pN nm and time in ps.

To inspect a deployment and measure it again, use `atompile rebuild --download --site 0 --request installed.json`, followed by `nanollm drives runs/first --request installed.json`. The latter needs a C11 compiler.

These are simulated rigid gears on prescribed axes with known installation errors. Numerical settings can change outcomes. There is no evidence here of fabrication, thermal durability or generalization to a different gear family.

The atomic geometries derive from Tom Moore’s [Diamond Machine Parts](https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3). The source files are `Diamondback Blocks/8T_gear.mmp` (SHA-256 `{{S8}}`) and `Diamondback Blocks/16T_gear_hex.mmp` (`{{H16}}`). We removed surface rows, capped broken bonds with hydrogen, adjusted the shaft positions and simulated the assembly. Retain the [original license](provenance/Diamond_Machine_Parts.LICENSE). [Catalog](provenance/catalog.json) · [Object list](provenance/objects.csv)
