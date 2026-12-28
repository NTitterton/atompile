# Design the gears with a steady motor

Five settings specify a machine in this experiment. Two choose which surface atoms to remove from the S8 and H16 gears, two set the distance and offset of their axes, and one sets the initial tooth register. Both rotors are rigid. Each cut includes the hydrogens needed to cap the exposed carbon sites.

The [winner under a speed controller](permanent.md#which-machine-worked-on-new-installations) passed all four starts on 149 of 192 installations. With a [constant input torque](fixed-torque.md) the same mounting managed 10, compared with 13 for the original. That result prompted a new trial. What if the designer gets to observe both shafts speeding up and slowing down while it learns?

## Three searches and a reference

The [plan](../configs/motor-league.json) commits to the earlier [training budget](repair-training.md), training seed, mounting tolerances and 12 starting machines. We start two copies of each opening. Each round the tester chooses one installation per machine from 32 possibilities. They vary in starting tooth, shaft alignment, target speed, load and contact diameter. The designer sees the current machine and four measured launches. It makes four proposals. For each parent and its children we keep the same installation and run both directions from rest and from motion. The best of five survives. The opponent learns to push down the mean reward of the proposals.

| Search | Designer | Motor during search |
| --- | --- | --- |
| Motor | GPT-OSS-120B, starting at the supervised repair checkpoint and updating after every round | Steady torque |
| Frozen | The same GPT-OSS-120B, keeping its supervised weights throughout | Steady torque |
| Known | Local mounting changes with a known good pair of cuts, 000 and 059 | Steady torque |
| Speed | The [completed language model league](../reports/repair-league.json) | Prescribed input speed |

The four searches each have 24 rounds, 288 decisions and 5,760 launches. The three new ones need 17,040 launches between them. The first round of Motor and Frozen is shared since their checkpoints, offers and draws still coincide. We do not start Motor from the result of Speed.

## How to score a design

Use the [Fixed Torque acceptance checks](fixed-torque.md#hold-the-torque-and-let-the-shafts-move) with a nominal 16 pitches at a maximum timestep of 20 fs during training. In particular, stalling cannot earn credit even if the brake heats up. For a pass, divide the work that reaches the brake by the work it would absorb at full target speed. Cap that ratio at one. Give failures zero. Average the four credits and take the midpoint between their average and their minimum. This is the score used for selection and the final comparison.

During training alone, add a bonus of up to 0.05 to distinguish close calls. A completed, energy-balanced launch gets a value of one if all checks pass. Reduce it by a factor of $e^{-d}$ for each violation of size $d$ in the [listed units](../configs/motor-league.json). For example, a closest distance of 0.65 in contact diameters misses the limit of 0.68 by 0.03. With a unit of 0.06 its factor is $e^{-0.5}$. Missing speed, failed work accounting and early terminations get zero. Multiply the mean of these values by 0.05.

The six fields in an answer carry a diagnosis, both cut IDs and three mounting changes. The first field now groups ratio and speed problems together. The prompt reports both overall and late speed. The diagnosis term is supervised even in the league. The physical result depends only on the other five fields.

## Two ways to test what changed

**Take one machine to a new installation.** Select among each search's 12 final designs at 10 fs on the same 24 new installations with steady torque. Include the strongest of the six openings by the same test and carry all three machines from Fixed Torque without adjustment. Publish the choices before running the fine simulations. Changing the selection test alone could identify a better Speed design.

The primary result is the **Motor winner's mean score minus the Speed winner's** on 192 further installations at 5 fs. Comparing Motor with Frozen asks how much weight updates helped. Known tests a simple competitor that already has a promising pair of cuts. Count successes, failures, shaft travel and work on shared passes. Repeat the first 24 at 2.5 fs and the first 32 over 48 nominal pitches. Keep each installation together in 8,192 paired bootstrap draws, reporting the middle 90%.

**Ask for a single repair.** The last adapter can behave differently from the machine that survived a search. On another 96 installations ask the supervised, last Speed and last Motor adapters for one greedy edit each. All three get the same measured 20 fs motor prompt. Each starting machine appears 16 times. Commit all answers before measuring at 5 fs. Score every resulting design and every opening including failures, without a retry. Report Motor minus supervised as a separate diagnostic with the same interval, resampling within opening.

These comparisons cover the sampled installations at fixed checkpoints. One seed does not tell us how stable a learning algorithm is across retraining. Giving the designer another motor changes its inputs, rewards and eventually the installations chosen by its opponent. The search test covers that whole intervention. No result establishes long-term stability, manufacturability or efficiency under material losses.

## Reproduce the steady motor search

Use the [repair training environment](repair-training.md), [compiled kernels](../AGENTS.md#which-native-code-do-i-need) and pinned tokenizer. Start from the original supervised and self-play training directories. The [three search arms](../scripts/workshop/motor_play.py) have independent locks. The Frozen replay reads the first Motor round, so finish Motor first. Known can run on a CPU in parallel. It uses the tokenizer to record comparable prompt lengths.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python scripts/workshop/motor_play.py known --workers 4
python scripts/workshop/motor_play.py motor --workers 4
python scripts/workshop/motor_play.py frozen --workers 4
for arm in known motor frozen
do
    python scripts/workshop/motor_play.py "$arm" --verify --contacts --tokens
done
```

Use `--rounds 1` to check the first round. Repeating the original command checks all committed rounds and proceeds with the next. On a shared Spark, add `--guard-service` to both language model runs to yield to pending inference requests on the local vLLM metrics endpoint. The streamed 120B runner caps the Torch allocator at 3.75 GiB and checks a 6 GB host memory reserve. `--reserve-gb` separately protects disk space.

Each message gives the exact cut names and site counts, inertia, alignment and probe readings including an atom pair near contact. Readings at the threshold retain extra digits to avoid rounding onto a passing value. The designer sees the four launches of its parent. It has no access to results of its proposed changes before committing all four.

The [trainer](../src/nanollm/workshop/motor_play.py) saves conditional probabilities, actions and hashes of the activations. For each update it runs the optimizer twice from the same prior weights, moments and behavior states. It requires exact agreement on all adapter and optimizer tensors before committing. It then releases the temporary hidden states. To repeat the gradient calculation later requires a model run. The CPU check recovers the choices, tester updates and resulting machines from the recorded data. Add `--portable` to `--verify` to do those checks without private weight or optimizer files.

## Compare the selected machines

The [panel runner](../scripts/workshop/motor_panels.py) integrates identical builds once per installation, even when multiple searches produce the same result. It preserves the multiplicity of lanes when computing the validation averages.

```sh
python scripts/workshop/motor_panels.py validation --workers 4
python scripts/workshop/motor_panels.py select
python scripts/workshop/motor_panels.py select --verify
```

Publish `reports/motor-selection.json` before testing. Set `CHOICES` to its printed SHA-256 digest. The runner reconstructs the selection from the full validation measurements before accepting that file.

```sh
for panel in test refine endurance
do
    python scripts/workshop/motor_panels.py "$panel" --workers 4 --sha256 "$CHOICES"
    python scripts/workshop/motor_panels.py "$panel" --verify --contacts --sha256 "$CHOICES"
done
python scripts/workshop/motor_panels.py measure --sha256 "$CHOICES"
```

## Compare the editors

[The editor test](../scripts/workshop/motor_live.py) measures each opening under steady torque. Only `predict` requires the 120B model. Use the same inference guard as above when sharing a GPU. The verification path checks all 1,728 greedy fields against the stored distributions and retokenizes the questions with `--tokens`.

```sh
python scripts/workshop/motor_live.py readings --workers 4
python scripts/workshop/motor_live.py readings --verify --contacts
python scripts/workshop/motor_live.py predict
python scripts/workshop/motor_live.py predict --verify --tokens
python scripts/workshop/motor_live.py commit
```

Publish `reports/motor-edits.json` and use its digest as `EDITS`. An unchanged design counts as a response. All policies that propose the same machine on the same request get the same measurement.

```sh
python scripts/workshop/motor_live.py test --workers 4 --sha256 "$EDITS"
python scripts/workshop/motor_live.py test --verify --contacts --sha256 "$EDITS"
python scripts/workshop/motor_live.py measure --sha256 "$EDITS"
```

## Ask for a repair under steady torque

You can pose the question, try a change yourself or ask the 120B model. Use the [source checkout](../AGENTS.md#checks) with the training dependencies. The CPU path uses the same physics and code grammar with no GPU, checkpoint or remote API. Edit a copy of [the example brief](../examples/briefs/repair.json) to change gear cuts, alignment errors, tooth indexing, pitch time, brake load or contact diameter.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python scripts/workshop/motor_editor.py --observe --request examples/briefs/repair.json
python scripts/workshop/motor_editor.py --edit 006000059005007000 --output runs/manual-motor.json
python scripts/workshop/motor_editor.py --replay runs/manual-motor.json
```

The **manual** answer splits into `006 000 059 005 007 000`. It diagnoses a support overload, keeps the driver intact, cuts the follower, reduces the axis spacing by 0.5 Å, shifts the follower by −3 Å and keeps the register. For this example the four fine launches went from zero passes to four, raising the score from 0 to 0.89863. The example is outside the held-out study. Changing only the diagnosis has no effect on the motion. The editor reads four 20 fs trials and tests both the proposed and original mountings at 5 fs. It saves the actual failures, including several simultaneous failures in one start. A replay checks the original observations, applies the edit again and recomputes the scores and contacts from the saved samples.

For the language model path, use the [pinned base checkpoint](comparison.md) and the standalone Motor Repair adapter. Set `MODEL` to the SHA-256 of the adapter's `manifest.json`. A new answer requires a CUDA machine with the model files and streaming environment. To reproduce a recorded answer on CPU, use the last command alone with the downloaded `example.json` in place of `runs/my-motor.json`.

```sh
python scripts/workshop/motor_editor.py --request examples/briefs/repair.json \
    --model-sha256 "$MODEL" --output runs/my-motor.json
python scripts/workshop/motor_editor.py --replay runs/my-motor.json
```

If the complete base model and its tokenizer are already loaded into Transformers, [MotorPolicy](../src/nanollm/workshop/motor_editor.py) attaches the PEFT weights and constrains each next token. Use a fresh base with no other adapters. In the example below, `model`, `tokenizer` and `manifest_sha256` are supplied by the caller.

```python
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from nanollm.rival import bench, command
from nanollm.workshop.motor_editor import MotorPolicy

folder = Path("artifacts/experiments/motor-repair")
agent = MotorPolicy(model, tokenizer, folder, sha256=manifest_sha256)
build, stress = bench.request(command.read(Path("examples/briefs/repair.json")))
with ThreadPoolExecutor(2) as pool:
    trace, results = agent.repair(pool, build, stress)
print(trace["prediction"]["code"], results)
```

The [export check](../scripts/workshop/export_motor.py) tests the five PEFT projections against the compact adapter. Its Transformers probe loads the actual module layout without full base weights. Quantization and arithmetic can change the greedy choice. The held-out experiment uses the streamed native checkpoint throughout.
