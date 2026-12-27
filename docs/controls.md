# Does updating the designer improve the machine?

A transmission can improve during [120B self-play](repair-training.md) even if the designer learns nothing. Each round retains an incumbent whenever a proposed repair fails to beat it. Keeping winners through 24 rounds alone may find a good design. The opponent is also learning which installations expose weaknesses.

This comparison changes **whether the designer updates its weights**. Starting from the same supervised GPT-OSS-120B, let both searches keep the better physical designs. Give each a challenger that continues to learn. Compare the two winning transmissions on the same fresh installations, without any additional repairs.

We specified this [protocol](../configs/designer-control.json) after seeing the uninterrupted league, which designs won the [earlier selection](permanent.md#which-machine-won-validation) and how the first 96 retry experiments turned out. The earlier endurance tests and [two-round resets](repair-training.md#does-returning-to-the-starting-machines-help) were in progress. The installations used to choose and score these machines are new.

## Give every search the same number of launches

| Search | Candidate generator | How it changes |
| --- | --- | --- |
| `online` | GPT-OSS-120B after supervised training | The [original run](../reports/repair-league.json) updated its designer once per round |
| `frozen` | The same supervised GPT-OSS-120B | No designer updates. Every prompt includes the current measurements |
| `local` | [Discrete local mutations](../src/nanollm/rival/policy.py) | Independently mutate cuts and change the mounting, favoring small changes |
| `known` | Local mounting mutations with cuts 000/059 | Uses a known good tooth choice taken from previous experiments |

Run 12 parallel sequences, two from each of six starting designs. At each round the challenger chooses an installation from 32 candidates for each machine. Give the designer the four launches of that machine. Sample four proposals, run all four starts for each and retain the winner among the five. Ties go to the earliest. Use the same [training score and dynamics](rivals.md#one-round-in-the-workshop) throughout. There is no continuous displacement after the discrete moves.

**Each search costs 5,760 simulated launches.** The two model searches share the first 240 because their weights and histories are still identical. The [frozen search](../src/nanollm/workshop/designer_control.py) verifies that round against the original commitment, including every conditional draw, before continuing. Only the last 23 rounds need more inference. With two mutation searches the additional total is 17,040 launches. The GPU time and prior knowledge differ across methods.

All four searches use the same uniforms for the six fields and the same offers. For a given field, a different distribution can turn the same uniform variate into a different move. When physical designs differ, each tester may also choose a different installation. This measures the effect of allowing designer updates in a **closed loop** with a learning tester. It leaves open what would happen against an unchanging sequence of tests.

The mutation arms copy the true first fault into their diagnosis field. It is a label and plays no role in retaining a machine. Exclude these fields when scoring diagnosis accuracy. We record the corresponding prompts and token lengths even for these controls, so that the same observations can be reused to train a language policy.

## How far did the searches move?

Each of the 288 decisions compares the current machine with four replies. Changing a diagnosis alone does not move the machine. An accepted change replaces the incumbent for the next decision in its lane. The last column counts distinct driver and follower cut pairs across the twelve lanes at the end.

| Search | Changed machines out of 1,152 proposals | Accepted changes out of 288 decisions | Final cut pairs |
| --- | ---: | ---: | ---: |
| [Updating GPT-OSS](../reports/repair-league.json) | 273 | 64 | 1 |
| [Local changes to teeth and mounting](../reports/designer-local.json) | 1,097 | 201 | 12 |
| [Local changes with known cuts](../reports/designer-known.json) | 1,082 | 215 | 1 |

GPT-OSS ended every lane with cuts 000/059. None of the twelve designs from the unrestricted local search ended with that pair. When given those cuts at every decision, the second local search accepted more than three times as many changes as GPT-OSS did. Each search finished with twelve distinct machines. The number of edits alone says little about the quality of the resulting designs, since both the incumbents and the testers change. Compare the machines under a common load before judging either designer.

To check the counts, sum `outcomes.changed` and `outcomes.promoted` over `rounds` in the linked reports. Each entry of `final` gives the two cuts, span and axial offset in Å, then the register.

## Choose once and remount

1. Evaluate the twelve final builds of each search on 24 new validation installations. Also choose the best of the six starting designs. Include starting design 5 on its own as the fixed rule. Shared machines get a single measurement. Keep every lane, including duplicates, in the mean across the final population.
2. Select the highest mean unshaped score per group, breaking ties in lane order. Publish the choices. There is no mounting adjustment after selection.
3. Test the fixed selections on 192 new installations at 5 fs. Within an installation, half the score comes from the mean of the four credited fractions and half from the worst one. Failed launches contribute zero.
4. Recheck the first 24 at 2.5 fs and the first 32 over three output turns. The same 192 installation draws supply both prefixes.

The **primary comparison** is the mean score of the online winner minus the frozen winner on the 192 installations. Use 8,192 paired bootstrap samples over whole installations and report the middle 90%. Also report load work and supplied energy on common passes, complete installations and the effects of longer and finer simulation. There is one seed for training. An interval over installations cannot tell us how often a new training run will find an equally good machine.

## Reproduce the search

Install the [training dependencies and native kernels](../AGENTS.md#checks). Keep CPU math single-threaded inside each worker. The local and known controls need the [reference tokenizer](repair-training.md#check-the-peft-layout-on-cpu) for the prompt lengths. Frozen inference also needs the [supervised checkpoint and initial league round](repair-training.md#run-live-self-play), the pinned GPT-OSS weights and CUDA. Start with `--rounds 1` for a CPU-only replay of the shared round. Use the same output directory without that limit to resume.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python scripts/workshop/designer_control.py local --workers 3
python scripts/workshop/designer_control.py known --workers 3
python scripts/workshop/designer_control.py frozen --rounds 1
python scripts/workshop/designer_control.py frozen --workers 3 --guard-service
for designer in local known frozen
do
  python scripts/workshop/designer_control.py "$designer" --verify
done
```

The service guard is for the [shared Spark](repair-training.md#can-the-whole-model-stay-on-the-gpu). Omit it on a dedicated GPU. Replay checks the tester updates, commits, installation choices, stored categorical probabilities, edits, physics receipts and surviving machines. It does not run the 120B forward pass again.

Use the [comparison runner](../scripts/workshop/control_panels.py) after recovering all three control searches. Set `CHOICES` to the published digest of `reports/designer-selection.json` before the held-out tests. The measured validation records must still reproduce every winner.

```sh
python scripts/workshop/control_panels.py validation --workers 3
python scripts/workshop/control_panels.py select
for panel in test refine endurance
do
  python scripts/workshop/control_panels.py "$panel" --sha256 "$CHOICES" --workers 3
done
python scripts/workshop/control_panels.py measure --sha256 "$CHOICES"
python scripts/workshop/control_panels.py measure --sha256 "$CHOICES" --verify
```

## Replay the matched searches

The [archive](../cards/designer-control.md) keeps every proposed edit in the three new searches. The training tables contain only new measurements. For example, when analyzing `frozen` add round zero of [Repairs](https://huggingface.co/datasets/nicktitterton/atompile/tree/repairs) once. `receipts` includes that shared round so the following CPU replay needs only this archive, the checkout and the training dependencies.

Build with the original records available. For replay, set `DATA` to the SHA-256 of the dataset manifest and run just the second command.

```sh
python scripts/workshop/pack_controls.py build --selection-sha256 "$CHOICES"
python scripts/workshop/pack_controls.py audit --sha256 "$DATA" --verify
```

The [reader](../src/nanollm/workshop/control_archive.py) accepts only 294 named files of JSON evidence. It reconstructs the searches, including the learned tester, from a new directory. It also rebuilds the validation choices and test comparisons from the original installation records. It compares every column of all training and evaluation tables. This checks how reported probabilities and measured trajectories led to a winning machine. Independent checks of the language model or the simulator still require recomputing predictions or trajectories.
