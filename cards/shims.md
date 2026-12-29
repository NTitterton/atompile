# AtomPile Shims

Can you choose an atomic gear mounting that works in both directions, from rest and in motion, under two different drives? For each installation you get a starting tooth, two measured shaft errors, a load, a target pitch period and the contact scale. Choose one of **six mountings**. A second player chooses one of **eight starts** without seeing the first player's answer.

Each game contains every outcome, including failures. This branch holds **95,376 physical simulations** of one rigid gear family. The count includes repeated measurements at different step limits or durations. The geometries, installation values and motion summaries are simulated. These games have no experimental validation.

[Study](https://github.com/NTitterton/atompile/blob/main/docs/shims.md) · [Trained GPT-OSS players](https://huggingface.co/nicktitterton/nanollm/tree/shim-players) · [Play on CPU](https://github.com/NTitterton/atompile/blob/main/docs/shims.md#play-a-simultaneous-game) · [Check the comparison](https://github.com/NTitterton/atompile/blob/main/docs/shims.md#check-the-policy-results-without-a-model)

{{COUNTS}}

## What the players choose

The input gear has eight teeth. The 16-tooth follower uses [row mask 963](https://github.com/NTitterton/atompile/blob/main/docs/two-drives.md#how-much-can-the-teeth-change). A, B and C are fixed mountings. D, E and F keep their respective tooth registers and compensate for the installation's measured shaft errors. They subtract the spacing error rounded to 0.05 Å and the axial error rounded to 0.2 Å. This assumes the errors are known before assembly. Those increments are simulation settings.

Digits 0–3 use prescribed speed and digits 4–7 use steady torque. The order within each group is forward in motion, reverse in motion, forward from rest and reverse from rest. A mounting gets half a point if it passes all eight starts and another half if it passes the chosen start. The tester receives the negative of that reward. The score for a uniform tester is the mean across the eight columns.

## Which rows belong together?

| Split | Games | Starts | Use |
| --- | ---: | ---: | --- |
| `train` | 1,536 | 73,176 | Learn one game per installation at up to 20 fs per step |
| `resolution` | 128 | 6,096 | Check training indices 4 through 131 at up to 5 fs |
| `test` | 336 | 16,104 | Evaluate 256 unseen installations and repeat the first 32 at a finer step and the first 48 for longer |
| `geometry` | | | The two cut and capped rotor graphs, with positions in Å and zero-based bond indices |

- Use `games` for the prompt, normalized installation, machines, pass matrix, joint scores and work credit. Keep answers out of the observations. A zero correction makes D–F physically identical to A–C. Use the `candidate` mapping to index the distinct machines.
- For the primary comparison use `stage == "test"` in the test split. The other two stages are `refine` at up to 2.5 fs and `endurance` at up to 5 fs for 48 pitches instead of 16. The same numeric suffix identifies the same installation across these stages. Keep all decisions, seeds, starts and repeats at an installation together. Never count resolution games as new training sites.
- Join `measurements` by `id` and `candidate`. Each distinct machine has eight rows. Use drive and case to identify a start. The torque source supplies half the signed nominal load. The speed drive uses a smooth ramp from rest. Failures, including a failure to seat, earn zero work credit.
- `decisions` records four model choices per seed, the unmodified designer and four training rules per game. The tester logits are residuals above the frozen model. All deployment choices were [committed before evaluation](https://github.com/NTitterton/atompile/commit/6ebec764f04e1f30d4a1d56952169ac629a43827).
- `receipts` contains compressed, checksummed JSON. The [audit](https://github.com/NTitterton/atompile/blob/main/scripts/workshop/pack_shims.py) checks every assignment, scalar result and exported table. The [cold-start check](https://github.com/NTitterton/atompile/blob/main/docs/two-drives.md#why-two-verifier-versions-appear-in-the-receipts) explains the two code versions.

## Check a result or play a game

On **256 unseen installations** the self-play designer scored **0.41089** and the supervised designer scored **0.42285**. The paired difference was −0.01196, with a 90% interval from −0.02124 to −0.00326. Each site has equal weight after averaging over all three seeds.

| Policy | Mean score | Installations passing all eight starts |
| --- | ---: | ---: |
| Supervision, uniform-tester training or always E | 0.42285 | 23 |
| Self-play | 0.41089 | 21, 22 and 20 |
| 32 nearest training installations | 0.42969 | 27 |
| Best fixed mounting in training, A | 0.37744 | 18 |
| Best action at each site given all outcomes | 0.51733 | 58 |

Supervision and training with a uniform tester chose the same correction E at every site. Self-play changed that decision at 96 sites in at least one seed. Its tester put the highest weight on reverse from rest under torque everywhere. These policies have the same six physical options. The hindsight row needs the outcomes of all six. The lookup rule uses only training scores.

The lookup advantage over always E is uncertain. The paired difference on the 256 sites was +0.00684, with a 90% interval from −0.01172 to +0.02588. The [energy and repeat checks](https://github.com/NTitterton/atompile/blob/main/docs/shims.md) distinguish a change in the measured motion from a change in the tested sites.

In a [source checkout](https://github.com/NTitterton/atompile) with the Hub extra, read just the required tables and export the first self-play decision. The simulator needs a C11 compiler. This example uses no model weights.

```sh
atompile shims --download
atompile shims --site 0 --request first.json
nanollm drives runs/first --request first.json
atompile shims --resolution --download
```

To build an agent, start with the [PettingZoo environment](https://github.com/NTitterton/atompile/blob/main/src/nanollm/workshop/shim_env.py). It reads the training split alone.

Rigid shafts, a single gear family and a finite set of choices limit the conclusions. Finer integration can also change the labels. The comparison does not establish manufacturing feasibility or a validated molecular force field.

The atomic geometries derive from Tom Moore’s [Diamond Machine Parts](https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3). The source files are `Diamondback Blocks/8T_gear.mmp` (SHA-256 `{{S8}}`) and `Diamondback Blocks/16T_gear_hex.mmp` (`{{H16}}`). We removed surface rows, capped broken bonds with hydrogen, adjusted the shaft positions and simulated the assembly. Retain the [original license](provenance/Diamond_Machine_Parts.LICENSE). [Catalog](provenance/catalog.json) · [Object list](provenance/objects.csv)
