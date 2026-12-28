# Can a language model use a simulator to repair a machine?

Give the same model two tries at improving a gear pair. In one condition it sees the outcomes of four launches before each try. In the other it gets the geometry and duty alone. After choosing a design, shift the shafts and change the initial tooth and contact diameter. **Does the machine still work?**

This is a test of inference with an existing model. The [trained GPT-OSS adapters](training.md) and the [learned designer and tester](rivals.md) are separate experiments. We use the locally available [NemoChonk Nano 95B A7B Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview#usage) without changing its weights. No generated answers are used to train another model.

## Six numbers for a repair

[The interpreter](../src/nanollm/rival/program.py) takes exactly 18 digits. Each group of three is one token with both this tokenizer and the GPT-OSS tokenizer. For example, `005000059000003000` applied to a pair with intact teeth at 82.35 Å separation, zero axial shift and register zero means the following.

| Field | Token | Effect |
| --- | --- | --- |
| Diagnosis | 005 | Closest approach relative to the interaction diameter failed |
| Driver | 000 | Use the intact S8 driver |
| Follower | 059 | Remove the two flanks and upper and lower rows from each H16 tooth, recap exposed bonds with hydrogen |
| Center distance | 000 | Leave the shaft spacing at 82.35 Å |
| Axial shift | 003 | Shift by −0.75 Å |
| Register | 000 | Keep the same starting tooth register |

Diagnosis is the most frequent first failure among the failing launches. The lowest code breaks ties. Code 000 means all four pass. An incorrect diagnosis does not block the mechanical edit. The two cuts each have 44 choices. The last three fields index increments from the [design table](../configs/rivals.json). Clip translations to the allowed range and add register modulo 16. The model can never supply a coordinate array, a program to execute or an instruction for grading.

Both conditions include the number of sites, new hydrogen caps, outer radius, inertia and cuts on each side, the mounting, installation errors, load and period. With readings the model also sees the closest initial cold forward atom pair, including its separation vector, and a table of final status, work check, transmission ratio, peak phase error, support force, clearance, work residual and delivery. Neither language-model prompt includes a target build or repair grade. The blind prompt omits the pair and the entire table.

## Make two edits on a CPU

Install nanoLLM, NumPy, SciPy and the other base dependencies with `uv sync --frozen` or a wheel. Use a C11 compiler. The [repair command](../src/nanollm/rival/command.py) builds two kernels in a temporary directory. It works from outside the checkout and needs no model, network connection or prior datasets.

```sh
nanollm repair runs/opening
cat runs/opening/prompt.txt
nanollm repair runs/move1 --resume runs/opening/session.json --edits 005000059005007000
nanollm repair runs/move2 --resume runs/move1/session.json --edits 000000059003003000 --refine
```

To check an edit with a motor that can slow down, use [nanollm steady](motor-league.md#test-a-repair-with-a-constant-motor). Both commands accept the same physical request. The constant motor also measures the minimum clearance and identifies the two limiting atoms.

The [example request](../examples/briefs/repair.json) calls for 925 pN nm at 42 ps per tooth. The shafts are 0.07 Å closer and the follower is 0.28 Å farther along its axis than intended. Start at tooth 3 and multiply the contact diameters by 1.003. Each candidate faces forward and reverse turns at speed, then both from rest. A failure earns zero. The score averages the mean and minimum credited work fractions.

| Hand edit | Span and axial setting in Å | Passes | Score |
| --- | --- | ---: | ---: |
| Original teeth | 82.35 and 0.00 | 0/4 | 0.00% |
| Diagnose clearance, change the H16 cut to 059 and shift the shafts | 81.85 and −3.00 | 4/4 | 58.42% |
| Diagnose a pass and refine both settings | 81.60 and −3.75 | 4/4 | 59.25% |
| Same second edit at 5 fs | 81.60 and −3.75 | 4/4 | 59.21% |

These [recorded measurements](../reports/repair-example.json) are from the macOS arm64 wheel. This illustration uses manual commands. Use the separate [language model comparison](repair-training.md) to evaluate learning. Small numerical differences can cause [large changes in a trajectory](fast-turns.md#how-often-does-the-verdict-change).

[Compare the repairs with a fixed cut under load](../examples/assembly/repairs.html). Open the downloaded file in a browser, choose **Opening** and select **Show peak** for the forward launch at speed. At 325.52 ps the support takes 21.40 nN, more than twice its limit. The second edit peaks at 5.54 nN and the finer check at 5.55 nN. Compare the first repair too. It has more room between teeth on this launch, although the second earns the better score across all four starts.

Compare the [live GPT-OSS edits](../examples/assembly/live-gear.html) on this same request. The adapter [predicted the failure](repair-training.md#what-did-the-released-adapter-do-on-a-fresh-request) and kept the original geometry on both attempts.

To replay your own session, run this at the root of the same checkout on the machine that made the measurements.

```sh
python scripts/workshop/replay.py runs/move2 --out runs/repair.html --one-cut
```

The optional `--one-cut` runs the [simple control](repair-training.md#was-it-better-to-install-the-cut-every-time) at both steps. It always uses cuts 000/059 with the **opening** span, axial setting and register. It cannot change the selected design. On this example the control passed all starts and scored 58.87% at 20 fs and 59.05% at 5 fs, close to the result of two hand edits. Even at 5 fs the worst support force across the four starts reached 7.04 nN, below the 8 nN limit.

For this request the same trial can be run independently using the correct first diagnosis and zero mounting increments. This command compares the proposal against the opening and refines only the winner.

```sh
nanollm repair runs/one-cut --edits 005000059000000000 --refine
```

The [replay script](../scripts/workshop/replay.py) integrates each seated launch again and checks the measurements before exporting. For an unseated launch it checks why no starting position was available. For a live GPT-OSS run supply `--model-sha256` with the adapter manifest digest as well. The display stores a subset of real poses and keeps each time bin’s force peak, closest approach and largest phase deviation. Local atom positions have 0.01 Å resolution. Use the full session records for precise scores.

To try a new machine, edit the request and pass `--request file.json`. The [allowed ranges](rivals.md#one-round-in-the-workshop) include 650–1,200 pN nm and 32–52 ps per tooth. Alternatively pass both codes at once after `--edits`. Each attempt uses the previous proposal even when its score fell. A hold spends an attempt. The retained design is the highest scoring candidate so far, ties to earliest. The optional 5 fs check runs only on the selected design and cannot replace it.

| Output | Use |
| --- | --- |
| `session.json` | Review every measured proposal or supply it to `--resume` |
| `prompt.txt` | Read the most recent installation and four measurements before each remaining edit |
| `result.json` | Read the selected build, its scores, pose checksums and optional smaller-step check |
| `forward/pose.xyz`, `reverse/pose.xyz`, `cold_forward/pose.xyz`, `cold_reverse/pose.xyz` | Inspect the selected machine at the beginning of each seated launch. Driver atoms come first |
| `pose.npz` in each start folder | Load `atomic_numbers`, `positions_angstrom`, zero-based `bonds` and `driver_count` with `numpy.load(path, allow_pickle=False)` |

Unseated launches have no initial pose. If all four fail to seat, the two separate parts are still available as `driver.npz` and `follower.npz`. The [CAD notice](../third_party/Diamond_Machine_Parts.LICENSE) travels with the output. Verify a session's provenance before reusing its measurements. Resume checks the geometry, scores, sequence and trial settings. It does not independently integrate earlier motions.

**Moving a saved session between Python versions.** The [public reader](../src/nanollm/rival/portable.py) checks two exact ways to sum the four credits and four utilities. One adds in order and one compensates for rounding. A single rule must reproduce the entire session and any refinement supplied with it. This handles a difference of 1.11 × 10⁻¹⁶ in the displayed average on a [recorded repair](rivals.md#what-happened-at-925-pn-nm) between the Python 3.11 and 3.12 hosts. The choice rule, physical checks and stored measurements are unchanged. Generating a motion replay still requires the simulation to reproduce each trajectory.

## Try a different mounting on a repeat

[See the second edit change the outcome](../examples/assembly/retry.html). The 120B model [held the opening twice](repair-training.md#what-did-the-released-adapter-do-on-a-fresh-request). Replay those two numbers and supply a target design. This example uses the [mounting selected from self-play](permanent.md#which-machine-won-validation).

```sh
TARGET=examples/assembly/trained.json
nanollm repair runs/target --edits 005000000000000000 005000000000000000 \
    --on-repeat "$TARGET" --refine
python scripts/workshop/replay.py runs/target --out runs/target.html --one-cut
```

The second proposal would rebuild a machine already tested. The [optional rule](repair-training.md#can-a-second-attempt-use-the-mounting-learned-in-self-play) changes the second command to `005000059007009005` and retains the diagnosis. The closest allowed move sets the span to 81.35 Å, the offset to −6 Å and the register to 5. The [new machine](../reports/target-example/result.json) passed all four 5 fs launches with a score of **0.66730**. Keeping the original mounting and changing just the follower passed four too, scoring 0.59048. The unchanged pair failed all four.

Use any valid request as a target, including one produced by `nanollm repair`. Only its machine matters. The original load, speed, starting tooth and installation errors stay in force. The simulator leaves an already distinct second build alone. If the nearest permitted step also repeats an earlier machine, keep the proposed command. As usual, only measured improvements can replace the opening.

For a direct run or a resumed session that reaches the second attempt, compare `model.on_repeat.proposed` with `model.on_repeat.used` in `result.json`. With a [live model](repair-training.md#export-and-load-the-adapter), pass `--on-repeat "$TARGET"` to `scripts/workshop/design.py` or supply `on_repeat=target_path` to the [Transformers client's](repair-training.md#use-an-existing-transformers-model) `design` method. Those runs keep the unmodified model probabilities and both codes in `model.predictions[1]`. The replay checks the proposed and executed commands separately.

The same option works with a downloaded repair example. This replays two saved commands from a **different installation**. On a clean CPU install the final check improved from one pass to four and the score went from 0.07758 to 0.71954. The original second diagnosis still called a pass on a support failure. The two examples demonstrate the intervention on these requests only.

```sh
nanollm repair runs/retry-example --example artifacts/experiments/repair/example.json \
    --policy league --on-repeat examples/assembly/trained.json --refine
```

## Train another policy

Install the `rl` extra. [RepairEnv](../src/nanollm/rival/env.py) is a Gymnasium environment. Its six integer indices select a diagnosis, two cuts, two increments and a register change. Use `encode` and `decode` to translate between array indices and the code string. The diagnosis has an accuracy flag and no reward. The reward is the increase in the best measured score so far. The episode ends after two proposals.

```python
from nanollm.rival.env import RepairEnv

with RepairEnv(workers=2) as env:
    state, info = env.reset(seed=257)
    for attempt in range(2):
        print(info["prompt"])
        state, reward, done, truncated, info = env.step(env.action_space.sample())
        print(info["code"], reward)
    print(info["session"]["choice"])
```

The observation has 42 design features, four rows of 22 [motion and installation features](../src/nanollm/rival/features.py), the attempts used and the best score. The default reset samples an opening and fresh installation. To use specific physical units pass `options={"request": request}` on reset, where `request` is the parsed JSON object.

[RepairDuel](../src/nanollm/rival/duel.py) is the turn-based PettingZoo version. The tester first sees the 42 design features and 32 offers with seven features each. It picks one installation. The designer sees a flattened observation and makes two edits with feedback. The final reward is the best score for the designer and its negative for the tester. This two-attempt variant shares the direct solver with the [four-sibling learning experiment](rivals.md). The players have different observation sizes and action types.

```python
from nanollm.rival.duel import RepairDuel

arena = RepairDuel(workers=2)
try:
    arena.reset(seed=422)
    for name in arena.agent_iter():
        observation, reward, done, truncated, info = arena.last()
        action = None if done or truncated else arena.action_space(name).sample()
        print(name, reward)
        arena.step(action)
finally:
    arena.close()
```

A single episode can take seconds to minutes on CPU. Each environment keeps its private simulator until closed. Use [saved matches](../examples/drive/README.md) for fast experiments on previously measured machines.

Use the [trained testers at fixed duty](rivals.md#stress-a-transmission-at-a-fixed-duty) to make a challenging reset and a matched random control. Both JSON files feed directly into `RepairEnv`. Each fresh episode starts on the specified installation.

```python
import json
from pathlib import Path
from nanollm.rival.env import RepairEnv

with RepairEnv(workers=2) as env:
    for name in ("selected", "uniform"):
        request = json.loads(Path(f"runs/menu/{name}.json").read_bytes())
        state, info = env.reset(options={"request": request})
        print(name, info["machine"], info["summary"])
```

## Decisions made before testing

The [plan](../configs/repairs.json) assigns **192 independent sessions**, 32 to each starting design in [Rivals](rivals.md). Each session has its own duty and installation. Each of five strategies gets two successive edits, no continuous mutation noise and no feedback on any other strategy. The second attempt starts from the first proposal even if it failed.

| Strategy | What determines the edit |
| --- | --- |
| `readings` | Six conditional next-token draws given geometry, duty and simulator measurements |
| `blind` | Six draws with the same field seeds given geometry and duty |
| `supervised` | Most likely value on each axis from the geometry network trained on 2,400 prior examples |
| `local` | The [local mutation probabilities](../src/nanollm/rival/policy.py) |
| `rule` | Take the nearest available increments toward mounting 5 from the six openings, using driver 000 and follower 059 |

Each proposal gets a complete turn in each direction at speed and from rest. The unchanged starting pair is always eligible. At 20 fs steps select the highest score from the three builds, preferring the earliest in a tie. The score is one half the mean and one half the minimum credited delivery over the four launches. Failed launches earn zero. Retain duplicate proposals as attempts and reuse the previous measurements when the geometry is unchanged.

Lock all five choices per session before evaluation. Test the chosen machines and the original at **5 fs**, first on the original installation and then at the same load and speed with fresh spacing, axial, contact diameter and starting tooth draws. The primary difference is `readings` minus `blind` on the latter panel. Resample complete sessions within each original geometry 8,192 times. Report the 5th and 95th percentiles. Track passes and work transfer where both pass, as well as changes from the original and the simple controls.

The two prompts differ in length and content. Any measured effect applies to the combination of contact data and simulator readings. Test results concern one family of rigid hydrocarbon gears. They do not measure experimental performance, wear, manufacturing feasibility or accuracy on new gear families.

## What was selected

The [locked choices](../reports/repairs-selection.json) cover 192 sessions and 960 selections. Before testing at 5 fs, the 95B model with readings retained a change from the original 16 times. Without readings it retained 11. The supervised geometry policy retained 79 changes, random local moves 57 and the fixed rule 111. Each change had to improve the original at 20 fs, with ties going to the original. These counts describe what survived the search. They cannot tell us which method works best under new mounting errors.

The SHA-256 of this file is `eb9b700832f3136ca84000c5cad213abc3d40fad773fe47ee5f097a68a0bd326`. Reusing identical machines within a session leaves 465 distinct session and design pairs. Measuring them on two installations with four starts each requires 3,720 launches.

## Did the readings help on a new installation?

**The 95B model showed little evidence of using the measurements to make a better repair.** Its mean score with readings rose by 0.00267 relative to the same model without them. The paired 90% bootstrap interval was [−0.00700, +0.01337]. It won 11 comparisons, tied 169 and lost 12. This interval includes small losses and small gains. [Inspect the measurements and paired comparisons](../reports/repairs.json).

Each score below averages 192 sessions. Pass counts are out of 768 launches per panel. The last column counts transfer sessions in which all four starts passed.

| Policy | Score on same installation | Passes | Transfer score | Transfer passes | All four |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 0.3333 | 448 | 0.3128 | 429 | 74 |
| 95B with readings | 0.3451 | 466 | 0.3159 | 432 | 75 |
| 95B without readings | 0.3398 | 459 | 0.3132 | 435 | 73 |
| Supervised geometry policy | 0.4777 | 643 | 0.4222 | 585 | 106 |
| Local changes | 0.3721 | 484 | 0.2964 | 414 | 66 |
| Fixed mounting rule | 0.5316 | 682 | 0.4329 | 600 | 104 |

The measured 95B strategy improved the original by 0.01183 [0.00487, 0.02052] on the same installation. That difference shrank to 0.00314 [−0.00345, 0.01151] on transfer. On 416 transfer launches where both 95B strategies passed, mean credited delivery differed by +0.00052. There were 16 passes unique to the strategy with readings and 19 unique to the one without them. The slight advantage in the combined score includes the worst of the four trials. A higher mean score can therefore coexist with fewer passes.

The fixed rule gained 168 passes over the model with readings. On the 412 launches both passed, the model delivered a mean **0.00691 more** credited work fraction. Which launches qualify changes when a design changes, so the common passes cannot be used to predict unconditional delivery. The rule covers many more starts and also scores higher overall. Its advantage of 0.11696 on transfer had a paired 90% interval of [0.09432, 0.13993].

### What happened before the controller chose?

The first attempt gives a direct diagnosis comparison on identical machines. With readings the model named the observed fault correctly in 51 of 192 cases. Without them it did so in 34. The second attempts can see different machines. Across both attempts with readings, the model declared all four launches successful 211 times. Only 84 of the 384 observations actually had four passes.

At 20 fs, taking the proposals as submitted would give a mean score of only 0.0417 on the first attempt and 0.0283 on the second, versus 0.3284 for the starting machines. The controller retained the original in 176 sessions. Its ability to reject a poor proposal accounts for most of the final score. The search used 6,792 launches, and the two subsequent measurement panels used 3,720 more. This experiment describes one model with fixed weights and a constrained output language. The [trained 120B comparison](repair-training.md#compare-successive-edits) uses only the first half of the sessions and recomputes its controls on that subset.

## Local inference and replay

On a separate training example, unconstrained chat at both 1,024 and 4,096 generated tokens reached its limit without an answer. A constrained completion obtained six legal fields in 2.33 s on that example. We fixed **causal completion** for the study. Each request for one token specifies the legal IDs for that field. The next request receives the previous token as part of the prefix. The code checks both the output token and its decoded text and retokenizes the full result. This gives format validity by construction. Useful diagnosis and effective repairs still require measurement.

Use a checkout with the [contact kernels and training extra](../AGENTS.md#checks). The inference stage checks an already running local vLLM endpoint on loopback port 8000. It sends only a generated gear problem to the expected model, one request at a time when the engine reports no waiting or running requests. Check your model files against the revision in the plan. The server reports the model name and the operator supplies the revision. The program does not start or stop a server.

```sh
export PYTHONPATH="$PWD/src" CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python scripts/rival/repair.py fit --revision 9cd610c3f4de49ebdaed5ca745acee74757713d6 --workers 1
python scripts/rival/repair.py fit --verify
python scripts/rival/repair.py select
```

The fit stage records simulator trajectories, validated action codes, token counts and request hashes under `runs/repairs`. No free text is retained. Replay checks the prompts, actions and measurements without querying the model. Verify the printed SHA-256 of `reports/repairs-selection.json`, then use it as `SEAL`. To split testing, assign disjoint session ranges with `--offset` and `--stop`, using an exclusive upper bound.

```sh
python scripts/rival/repair.py test --sha256 "$SEAL" --workers 4
python scripts/rival/repair.py test --sha256 "$SEAL" --verify
python scripts/rival/repair.py measure --sha256 "$SEAL"
python scripts/rival/repair.py measure --sha256 "$SEAL" --verify
```

The [analysis](../src/nanollm/rival/repair_results.py) checks the commitments and reads the saved turns. Fresh sampling on a different serving stack can change the token draws, even with the same seeds.
