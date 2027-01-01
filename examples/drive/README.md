# Play a drive match

The first two commands in the [project overview](../../README.md#run-a-match-in-under-a-minute) need Python 3.11 or later and the files in this checkout. The requests describe hydrocarbon gears designed from [Tom Moore's parts](https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3). The upstream [MIT notice](../../third_party/Diamond_Machine_Parts.LICENSE) is included inside the compressed data.

## Try it in the browser

Open [Gear placement lab](lab.html) directly from disk. Choose **Try five moves yourself**. Select a cell for spacing and axial offset, pick the tooth offset and test the mount. Switch between **Face** and **Edge** to inspect the starting positions of the carbon atoms. Check the pass marks for all 36 stress tests and the details of the worst case. Switch back to a recorded policy to see which design it returned and what happened on the same request.

The first screen shows request 25, the first H16–S16 installation. Only this pair has any completely successful mounts in the 72 requests. On the other pairs, compare worst-case failures and scores even if no move passes every condition. The lab uses measured tables and runs entirely offline. Rebuild with `python scripts/drive_view.py` after reproducing the preview and its recorded policies and restoring the matching motion tables.

## Try your own tooth cuts

Use `nanollm demo` from the project or an [installed wheel](../../docs/data.md#install-just-the-reader). It requires a C11 compiler such as Clang or GCC. Set `CC` to the path of the executable if it isn't available as `cc`. The command compiles two small kernels into a temporary directory and leaves your installed packages and simulator builds untouched.

```sh
nanollm demo first
nanollm demo contest --program 001 102 204 303 404 --challenge --workers 4
```

Open `comparison.html` in each output directory. The first run uses the [stock brief](../briefs/assembly.json) and [saved prediction](../recordings/assembly.json). It reconstructs the two-pitch observation, checks the model prompt and converts the recorded probabilities to two programs. **Original ranking** selects intact rotors. **Adjusted ranking** accounts for [how frequently the teacher showed each edit](../../docs/synthesis.md#does-the-teacher-overrepresent-intact-gears). Neither uses a model server. The command rebuilds each pair with fresh coordinates, bonds and motion.

The second run also tries a custom program. Its [five codes](../../docs/synthesis.md#what-can-change) choose a driver cut, a follower cut, center spacing, relative height and tooth register. For example, `053 159 200 306 400` reproduces the adjusted assembly. The legal tokens are stored in `prediction.json` under `observations.fields[].codes`. Each refers to the same 900 pN nm load and 50 ps per tooth. Use `nanollm synthesize` in the [full workspace](../../README.md#try-a-gear-edit) for a new operating point.

Read `summary.json` for the comparison. A failed support test can still have high work delivery. Check `admissible` alongside that number. The optional `--challenge` flag repeats the integration across 15 operating conditions and one half-step sensitivity check. Use the files under each design’s `panel/` to inspect individual failures. Open `pair.xyz` or `pair.mol` for a particular structure.

The two compressed files `S8.mmp.gz` and `S16.mmp.gz` here contain the original `Diamondback Blocks/8T_gear.mmp` and `Diamondback Blocks/16T_gear.mmp` from [Tom Moore’s archive](https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3). The [reader](../../src/nanollm/demo.py) checks both source hashes before parsing them. Retain the [MIT notice](../../third_party/Diamond_Machine_Parts.LICENSE) included in the example outputs.

## Pick a policy

Use `--budget` from 1 to 5 and give each side one of these names.

| Policy | How it chooses | Available on |
| --- | --- | --- |
| `sweep` | Start in the center and vary the spacing | All splits |
| `random` | Sample unused moves uniformly, seeded by `--seed` | All splits |
| `pretrained` | Original GPT-OSS-120B scores | Preview test |
| `supervised` | Selected placement adapter before the league | Preview test |
| `self_play` | Selected placement adapter after the league | Preview test |
| `editor` | Small sequential policy trained on measured feedback | Preview test |
| `self_play_revised` | First proposal from the league model, then four calls to the small editor | Preview test |

The last five policies replay [archived decisions](policies.json) from one prospective placement experiment. Each policy must follow its own original trajectory. The two 120B fine-tunes rank the codes once. The editor receives measurements between choices. The [separate feedback experiment](../../docs/revision.md) asks whether another 120B adapter can learn to revise the opening itself.

Use `--split train` or `--split play` while developing your own policy. Choose between approaches on `validation` and reserve `test` for the final comparison.

## Try your own model

Run from the repository root. Add the package directory with `PYTHONPATH=src` if you have not installed the project.

```python
from random import Random
from nanollm.drive_game import DriveDuel, compare, load, recorded

data = load()
game = DriveDuel(budget=5)
rng = Random(7)
left, right = game.reset(data["play"][0])
print(left.prompt)
while not left.done:
    (left, right), rewards, done = game.step(left.sample(rng), right.sample(rng))
    print(left.history[-1].code, left.history[-1].passed, left.best.robust)
print(rewards)
```

Replace each sample call with a policy operating on one immutable observation. The prompt, ordered list of legal moves, current player's earlier attempts and remaining budget are public to that player. The underlying record includes **untried outcomes**. Keep it private to the environment. It is suitable for local research and cannot enforce secrecy against code that deliberately reads it.

```python
def policy(obs):
    if not obs.history:
        return "220"
    current = obs.best
    x, y, z = map(int, current.code)
    direction = 1 if current.spacing > 0 else -1
    candidate = f"{x + direction}{y}{z}"
    return candidate if candidate in obs.legal else obs.sample(rng)

matches = compare(data["validation"], policy, lambda obs: obs.sample(rng))
print(sum(m["left"].passed == 36 for m in matches), "of", len(matches))
```

Once a policy is frozen, supply `recorded("self_play")` as the rival on the preview's test set. To test a policy starting at a particular measured installation, use `game.reset(request, share_opening="220")`. The shared opening counts against both budgets. Recorded policies require their original openings.

## Gymnasium and PettingZoo

Install the optional environments once with `uv sync --frozen --inexact --extra rl` and activate the project environment. For a lightweight installation, put `src` on `PYTHONPATH` with NumPy, Gymnasium 1.4 and PettingZoo 1.28. Only the assembly game also needs PyArrow. Neither game loads model weights.

The [wheel](../../docs/data.md#install-just-the-reader) also includes the 168 placement requests and recorded policies. From the checkout, install it into a fresh environment. You can then use the examples below in any working directory.

```sh
uv build --wheel
uv venv artifacts/play
uv pip install --python artifacts/play/bin/python 'dist/nanollm-1.0.0-py3-none-any.whl[rl]'
. artifacts/play/bin/activate
python -c 'from nanollm.rl import Duel; print(Duel.drive().size)'
```

`Duel.drive()` verifies the bundled archive against its receipt. It ignores similarly named files in the current directory. For the standard-library functions outside a checkout, use `from atompile.resources import DRIVE_PREVIEW`, then pass `load(DRIVE_PREVIEW)` and `recorded("self_play", DRIVE_PREVIEW.with_name("policies.json"))`.

### Two simultaneous policies

The [PettingZoo parallel interface](https://pettingzoo.farama.org/api/parallel/) accepts both actions at once. Replace the samples with independent model calls. To train against historical versions, retain the opponent's policy for the entire match. Give each agent its own observation. The complete game object holds untried outcomes and must stay with the simulator.

```python
from nanollm.rl import Duel, codes, text

game = Duel.drive(split="play", budget=5)
observations, info = game.reset(seed=42)
for i, player in enumerate(game.agents):
    game.action_space(player).seed(100 + i)
print(text(observations["left"]))
while game.agents:
    actions = {}
    for player in game.agents:
        view = observations[player]
        move = game.action_space(player).sample(mask=view["action_mask"])
        actions[player] = move
        print(player, codes(view, move))
    observations, rewards, ended, truncated, info = game.step(actions)
print(rewards, info["left"]["utility"])
game.close()
```

The rules and rewards are the same as in `DriveDuel`. Each player receives zero until both use their budgets. The last step compares their best measured utilities, terminates both agents and clears both masks. A tie pays zero to both. Repeated or invalid moves raise before either history changes. The sampler respects used actions by default. An external network must apply the mask itself.

### One learner against an opponent

`Against` exposes the left player through [Gymnasium](https://gymnasium.farama.org/api/env/). The default rival samples its own unused moves uniformly. A custom rival gets two arguments, its observation and a separate NumPy random generator. It returns one integer action index. Only actions already played by that rival appear in its prompt.

```python
from nanollm.rl import Against, Duel

env = Against(Duel.drive(split="play"))
obs, info = env.reset(seed=7, options={"index": 0})
env.action_space.seed(9)
while True:
    action = env.action_space.sample(mask=obs["action_mask"])
    obs, reward, finished, truncated, info = env.step(action)
    if finished or truncated:
        break
print(info["best"], info["passed"], reward)
env.close()
```

`reset(seed=...)` seeds request selection and the default opponent. Seed each action space separately if you sample the learner’s actions. Omit `index` to sample requests with replacement or pass every integer from zero through `game.size - 1` for evaluation. In a vector environment, use the mask in each row. `Against.action_masks()` also returns the current boolean mask for a single learner.

| Observation field | Meaning |
| --- | --- |
| `observation` | UTF-8 prompt padded with zeros to 4,096 bytes. `text(view)` decodes it. The reader rejects overflow. |
| `codes` | One row per action. `codes(view, i)` restores leading zeros and returns a tuple of one placement code or five assembly codes. |
| `action_mask` | An `int8` array with one at every legal action index. |
| `remaining` | Number of proposals still available to this player. |

The default game uses 40 play requests from the preview. Pass a full `drive.json.gz` file or a local AtomPile directory to `Duel.drive` to run on all the requests of a split. The optional `sha256` argument pins the file or the directory’s manifest. For vector rollouts load the game data once with `rows = load(path)["play"]`, then construct each independent contest with `Duel(rows)`.

Use `Duel.library("artifacts/snapshots/v1/atompile", split="play")` for the [whole-program game](../../docs/library.md). Each game presents 16 complete assemblies and ends after one simultaneous choice. The proposal index is specific to the request. Feed the menu to the policy along with the prompt. The returned utility describes that player's selected assembly.

To change the motor while keeping all 16 options, use `Duel.library("artifacts/snapshots/v1/atompile", split="play", powered=True)`. Both shafts now accelerate under a steady torque, and the output shaft can move on a spring. The two simulators share observations and actions. Their measured rewards and training labels can differ.

The [4:1 benchmark](../../docs/four-to-one.md#test-a-new-policy) has only a held-out split. Once a policy is frozen, run it with `Duel(benchmark("artifacts/snapshots/v1/atompile"))` using `from atompile.reducer import benchmark`. Here the 16 actions edit the teeth at a fixed mount. The last command below checks all 256 ordered matchups per request. It rebuilds the value of each move from the measured load work in the four primary trials. [All 16,384 ordered matches](../../reports/rl-reducer.json) tied at zero because no design passed. Inspect [output travel](../../examples/large/reducer.html) for a physical comparison.

[Protocol tests](../../tests/test_rl.py) run the [parallel API and seed checks](https://pettingzoo.farama.org/content/environment_tests/), the [Gymnasium checker](https://gymnasium.farama.org/api/utils/) and three concurrent vector environments. The [full audit](../../scripts/check_rl.py) compares every action for both players against the original game, including feedback and final rewards.

```sh
pytest -q tests/test_rl.py
python scripts/check_rl.py drive examples/drive/preview.json.gz
python scripts/check_rl.py drive artifacts/snapshots/v1/atompile
python scripts/check_rl.py library artifacts/snapshots/v1/atompile
python scripts/check_rl.py powered artifacts/snapshots/v1/atompile
python scripts/check_rl.py reducer artifacts/snapshots/v1/atompile
```

The v1 interface checks covered [164,160 placement matches](../../reports/rl-drive.json), [126,080 fixed-speed matches](../../reports/rl-library.json), [126,080 motor matches](../../reports/rl-powered.json) and [16,384 reduction matches](../../reports/rl-reducer.json). These replays verify the environment against the archived utilities. They are separate from the games that trained the seven adapters.

## Pick from five proposals over a full cycle

[**Play one practice request**](practice.html) in a browser without installing the package. Choose one of five mountings on the S8–S8 drive. Compare its short and full-cycle performance and open any of the 20 trials to see which limits applied. The raw work fraction can be high even for a failure. The points in this game come from load work on admissible trials only.

Reproduce the example from the saved measurements with `python scripts/cycle_view.py examples/drive/practice.html --verify` at the repository root.

Try a measured game with the `rl` extra. The small [example](cycle-play.json) contains one training prompt and all 20 motion summaries. It is the only five-proposal list covered in full by the earlier teacher study. Read actions by **zero-based rank** within this request. The model's output codes are strings.

```python
from nanollm.cycle_duel import CycleDuel
from nanollm.gears.cycle_exam import example
from nanollm.gears.cycle_game import Competition
from nanollm.rl import Against, codes, text

sample = example()
duel = CycleDuel(Competition([sample["episode"]]))
players, _ = duel.reset(seed=617)
print(text(players["left"]))
print(codes(players["left"], 0), codes(players["right"], 1))
_, reward, done, _, result = duel.step({"left": 0, "right": 1})
print(reward, done, result)

gym = Against(duel)
view, _ = gym.reset(seed=617)
print(view["short"].shape)
gym.step(0)
gym.close()
```

The first two proposals, `121` and `111`, each passed 28 of 36 short checks. The first passed three full cycles and the second passed two. Their four-condition mean credited deliveries were 0.6721 and 0.4540. None of the five placements stayed within the 6 nN support limit in the closer-spacing overload case. The resulting [duel reward](../../docs/robust.md#models-and-controls) is about +0.08180 for the left player.

The two players see the same proposal list, conditional log probabilities and 50 short measurements per proposal. Each receives a separate copy. Long-run results stay inside the referee. To check the saved grades against all the motion summaries, run `python scripts/check_league.py` from the checkout. The [Cycle Play card](../../cards/cycle-play.md) describes the complete data format.

## Pick one of five on 96 unseen requests

[**Play all 96 requests offline**](cycles.html). Start with the S8–S8 practice run or choose a numbered request. Select a mounting before seeing the full cycles. Check the joint model’s choice and select any trial to inspect the clearance, work and support readings. The page includes all the answers for inspection. Use a separate export for a blind evaluation.

Rebuild and compare the file with `python scripts/cycle_view.py examples/drive/cycles.html --test --verify`.

The [questions](cycle-questions.jsonl.gz) are a compact export of the [Cycle Inputs](../../docs/data.md#start-from-the-prompt-states) test split. The program reads only the public test inputs. The five proposals for each prompt include conditional log probabilities, 50 short-test measurements and a rank starting at one. They omit GPT-OSS states, other available moves, long-run outcomes and grades. Use the core installation in a fresh directory.

```sh
nanollm cycles export questions.jsonl
nanollm cycles choose first.json --policy first
nanollm cycles choose delivered.json --policy delivered
nanollm cycles choose league.json --policy league
nanollm cycles choose linear.json --policy linear
```

The first rule takes the first v1 proposal. The second maximizes mean delivery over all short checks, counting failures as zero. The third maximizes the original short-test league reward. The fourth applies a [linear predictor](../../weights/cycle-linear.json) trained to relate these same short measurements to complete cycles. It serves as the reference in the five-way self-play comparison. For your own policy, emit one JSON object mapping each question ID to its chosen code. Keep leading zeros. A valid answer uses one code for all four long-run conditions. For example, this rule maximizes the fraction of short checks that passed.

```python
import json
from pathlib import Path

answers = {}
with Path("questions.jsonl").open(encoding="utf-8") as f:
    for line in f:
        question = json.loads(line)
        best = max(question["proposals"], key=lambda p: p["short"]["all_passed"])
        answers[question["id"]] = best["code"]
with Path("answers.json").open("x", encoding="utf-8") as f:
    json.dump(answers, f, indent=2)
```

### Score an entry

Compare the two frozen three-seed policies to the linear control. The `joint` selector uses the five short summaries and a [separate file of GPT-OSS prompt states](cycle-states.parquet). The `screen` selector sees only the short summaries. Neither opens the full-cycle results when choosing.

```sh
nanollm cycles choose joint.json --policy joint
nanollm cycles choose screen.json --policy screen
nanollm cycles score joint.json --against linear.json
nanollm cycles score screen.json --against linear.json --json
nanollm cycles score answers.json
```

With no opponent file, you play the first proposal. In the [published comparison](../../docs/robust.md#did-complete-cycle-self-play-help), `joint` passed 105 of 384 trials and `linear` passed 103. Mean delivery increased by 0.54 percentage point. The 90% interval was +0.14 to +0.94. The [grader](../../src/nanollm/gears/cycle_report.py) checks each entry before loading the measurements. It scores all failures at zero and resamples paired requests within each combination of mesh, load and pitch. Use `--json` to see the results by gear, condition and failure reason.

All 96 requests belong to the [same comparison](../../docs/robust.md#prospective-comparison) used to test the full-turn league. Each of three test meshes occurs 32 times. Four requests share each signed load and speed on each mesh. To develop a rule, use the five other meshes in [Cycle Play](../../cards/cycle-play.md) instead of repeatedly fitting to this benchmark.

To reproduce the questions from the two frozen inputs in the checkout, run `python scripts/cycle_questions.py --verify`. The decompressed SHA-256 is `eeb2b2c406566522c964044768b7ef806d04990024152a1f5226a597d65cd5ab`.

## Estimate which placement to test

The [fast estimator](../../docs/fast-turns.md#try-an-estimate) ranks 75 placements from a precomputed approximation. It uses the original stationary scan as a surface for a free follower to move over. It runs offline with the core package and accepts the same placement brief as the direct simulation below.

```sh
nanollm turns estimate --request examples/briefs/cycle-placement.json
nanollm turns estimate --request examples/briefs/cycle-placement.json --code 212 --json
```

Use `--left interpolated` in a match to test the winner directly. The estimated peak forces can be too high, especially on eight-tooth gears. [Counting the misses](../../docs/fast-turns.md#why-were-the-estimates-too-pessimistic) shows why it is risky to reject a design from this estimate alone.

## Test a new mounting under load

Run a fresh match with unedited gears. The package includes six original [CAD parts](../../third_party/Diamond_Machine_Parts.LICENSE), the operating conditions, small trained policies and a grid of static contacts. A C11 compiler builds the simulator in a temporary directory. No GPU, model server, data download or existing native build is needed. With the core package installed, use new output directories.

```sh
nanollm turns simulate runs/cold-start --request examples/briefs/cycle-placement.json \
  --left short-league --right 121 --refine
python scripts/check_live_turns.py runs/cold-start
nanollm turns simulate runs/five --request examples/briefs/cycle-placement.json \
  --left short-league+mean --right short-league+league
nanollm turns simulate runs/hard --refine
```

Try [the contact policy](../../docs/contact-fields.md#use-a-trained-contact-policy-on-cpu) with `--left short-contact-league`. It examines unloaded forces and torques for each position before choosing. The geometry-only players use the printed brief. All players see the same initial trial at the center of the grid.

To use the new [screen-only policy](../../docs/robust.md#did-complete-cycle-self-play-help) on **fresh** observations, append `+screen`. It accepts five placements from any of the trained geometry policies. The joint version requires a prompt state from the base model and is available for the 96-question comparison above.

```sh
nanollm turns simulate runs/compare --left short-league+screen --right short-league+league
```

With the default S8–S16 request the players chose `241` and `242`. They shared 181 short checks, including the center reading, then ran all eight full cycles. Both scored zero. Look in `runs/compare/result.json` for the individual reasons.

Both players see the same real two-pitch simulation of the center position, `220`. Supply any legal three-character code or [trained placement policy](../../docs/full-turns.md#ask-a-trained-policy-for-a-physical-placement) for either side. By default each commits immediately. Add `+mean` or `+league` to a policy name to test its first five proposals in 36 short conditions each. The former chooses the highest mean credited delivery. The latter weighs the nominal score by 25%, the mean by 25% and the minimum by 50%. Both break ties in proposal order. The two players can independently ask for the same test and the physical result is reused. For an unavailable center reading the geometry policies use the same zero-valued features as a collision. The report retains the actual status and marks this fallback.

After both commitments the solver runs [four complete cycles](../../docs/full-turns.md#what-is-fixed) per distinct choice. In each one the input speed is prescribed and the output responds to the contact forces and viscous load. A reverse launch starts from rest. Add `--refine` to repeat the suite at half the time step. The reward is zero sum. Its continuous half compares 75% mean and 25% worst delivery, including zeros for failed cases. Its other half uses the same weights to count which player led by more than one percentage point.

### Read the result

Open `result.json` for both players’ moves, the optional probes, each complete motion’s measurements, failures and the reward. The `short_trials` total counts the center once plus 36 per distinct probe. Each seated nominal installation also produces a directory named for its code. `pose.xyz` contains its initial coordinates in Å. `pose.npz` includes atomic numbers, coordinates, a driver atom count, zero-based intrarotor bonds and the two starting angles in radians followed by spacing and axial offset in Å. Retain the supplied notice if you share a design. Loaded coordinates can be available even for a failed run.

```python
import numpy as np

with np.load("runs/cold-start/121/pose.npz", allow_pickle=False) as graph:
    n = int(graph["driver_count"])
    driver = graph["positions_angstrom"][:n]
    follower = graph["positions_angstrom"][n:]
    print(len(driver), len(follower), graph["bonds"].shape)
```

On the [9,036-atom training example](../briefs/cycle-placement.json), the recorded GPT-OSS first choice `121` passed three of four. It delivered 67.21% on average. The geometry policy proposed `101` and passed three at 66.54%. Both exceeded the support limit on the closer installation. Both counts survived the finer step. The first check above independently rebuilds the atom graph and compares all four cases of `121` with the [bundled training measurements](cycle-play.json).

When the geometry policy tested five proposals, both short selectors chose `111`. That choice passed **28 of 36** short tests compared with **26** for `101`. But it overloaded the support in reverse as well as at closer spacing. Delivered work over the four longer runs fell to **45.40%**. With the Full Turns cache, `python scripts/check_live_turns.py runs/five --short runs/full-inputs` checks the 180 short trials and five scores against the original play table. The [default 15,824-atom example](../briefs/placement.json) is harder. Its center passed the nominal two-pitch test. Both the center and policy move `242` scored zero on all four long tests at both time steps. These [examples](../../reports/turn-lab.json) illustrate the mechanics. Use an independent test panel to compare policies.

### Write another brief

Change one of the example JSON files and pass the copy with `--request`. Use integers for physical quantities and grid indices. Set `--workers` from 1 to 4 to limit simultaneous integrations. A simulation can take several minutes.

| Field | Values |
| --- | --- |
| `mesh` | P6-P6, B8-B8, S8-S8, S8-S16, S16-S16, B8-S16, B8-S8, S8-H16, H16-S16 or S16-S32 |
| `load` | ±360 or ±810 pN nm |
| `pitch` | 18 or 54 ps per tooth pitch |
| `support` | Upper limit in nN, 1 to 499. Training used 4, 6, 8, 10, 12, 16, 20 and 24 |
| `goal` | delivery, tracking or reaction |
| `start` and `stride` | First spacing index and spacing step in the [mesh grid](../../src/nanollm/gears/surface.py). Choose a stride of 2, 3 or 4. Keep `start` at least 1 and `start + 4 × stride` at most 23 |
| `axial_start` and `axial_stride` | Start index and step in the −6 through +6 Å grid. Use step 1 or 2, first index at least 1 and last index at most 11 |

The printed brief gives the resulting physical conversion for that request. The controller can choose only among those 75 positions. It assumes ideal parallel shafts and rigid molecules. A simulated pass does not establish chemical stability or tell us how to fabricate the machine.

## Simulate your own assemblies during play

Use [LiveDuel](../../src/nanollm/live.py) when a controller should invent a new combination of cuts and mounting settings. The [measured games](#gymnasium-and-pettingzoo) above are much faster for replay. Here each proposal builds two atomic surfaces, caps affected bonds with hydrogen and runs both rotors. Each player makes five discrete choices. With a 16-tooth follower the legal menus give 44 × 44 × 9 × 7 × 16 = **1,951,488** programs.

Install the wheel with the `rl` extra as shown above. You'll also need a C11 compiler. The first reset builds a private CPU simulator from the bundled source and two rotor files. Reuse the context for more requests without rebuilding the catalog. It works offline with no Torch, model or dataset download.

### Compare two proposals

This example replays [two designs from the motor adapter](../../docs/library.md#watch-both-motors-on-the-same-clock) through the PettingZoo interface. Supply your own codes, use `game.action_space(side).sample()` or send five indices from a policy. The indices are positions in each menu. Edit IDs have gaps. `action_for` and `program` translate in both directions.

```python
from nanollm.live import LiveDuel, action_for, program
from nanollm.rl import text

with LiveDuel(powered=True, full_cycle=True) as game:
    obs, _ = game.reset(seed=1900)
    print(text(obs["left"]))
    moves = {
        "left": action_for(obs["left"], "057 124 206 300 412".split()),
        "right": action_for(obs["right"], "060 159 200 303 400".split()),
    }
    print(program(obs["left"], moves["left"]))
    obs, rewards, done, truncated, info = game.step(moves)
    for side in rewards:
        print(side, rewards[side], info[side]["passed"])
    game.export("left", "my-rotors")
```

Open `my-rotors/pair.xyz` or `pair.mol` in a molecular viewer. `match.json` preserves the rounds, hidden disturbances and both competitors' results. The export also performs a separate nominal full cycle. The coordinates and nominal results belong to the submitted program, even if it failed. Use a fresh directory and specify `round_index=0` for the first round instead of the last. Only a completed game exposes `audit()` or `export()`.

| Program on this seed | Conditions passed | Payoff | Nominal target work after checks |
| --- | ---: | ---: | ---: |
| First proposal, right | 0 / 4 | −0.974 | 0.00% |
| Best of four, left | 3 / 4 | +0.974 | 91.07% |

The left program failed the cold reverse start. The right program missed the second-half speed limit in every condition. This is one illustrative match with rigid rotors. The [Mac wheel](../../reports/rl-live.json) and [Linux build](../../reports/rl-live-linux.json) agreed on all eight verdicts and produced identical XYZ and MOL files for 15,344 atoms and 22,888 bonds. On each machine the single-learner and simultaneous game records matched exactly. To recheck, run `python scripts/check_live.py` from the repository with the `rl` dependencies.

### Train one side or play both

Supply one [brief](../briefs/assembly.json) or a list as the first argument. Use `reset(options={"index": i})` to select a request. A seed controls the request and the sequence of hidden perturbations. Override the second with `options={"disturbance_seed": 1900}`. Keep evaluation requests out of the learner’s list.

```python
from nanollm.live import LiveDuel

with LiveDuel(rounds=3, powered=True) as game:
    env = game.against()
    env.action_space.seed(7)
    obs, _ = env.reset(seed=31)
    while True:
        move = env.action_space.sample(mask=obs["action_mask"])
        obs, reward, done, cut, info = env.step(move)
        print(reward, info["codes"], info["passed"])
        if done or cut:
            break
```

The Gymnasium opponent samples uniformly by default. Provide `game.against(opponent)` with a function taking the rival's observation and a NumPy generator. It must return five indices. For self-play, sample a current or earlier policy when starting each game. Keep it fixed during the match. For simultaneous learning, supply a move for each side as in the first example. Each receives its own results plus the zero-sum reward after **every** round. Score ties earn zero. A design can win even if it misses mechanical limits.

The default uses two nominal pitch periods at prescribed speed. Each round includes nominal operation, misalignment and an overload. With `powered=True` both angular speeds respond to the applied torques and the follower axis can slide. Use four nominal pitch periods and add a cold reverse start. `full_cycle=True` changes either drive to one nominal common cycle and halves the maximum integration step from 20 to 10 fs. Both modes keep the same uncut, two-pitch reference observation in the prompt. The two players get identical disturbances in a round. Resubmitting a program in the next round tests it under fresh errors.

| Observation | Contents |
| --- | --- |
| `observation`, `brief` | Padded prompt and ten numbers giving both tooth counts, spacing, axial position, signed load, pitch time, support limit and one-hot delivery, tracking or reaction goal. |
| `codes`, `action_mask` | Five rows of valid codes padded with −1, and a concatenated binary mask for the five index distributions. Use it for fleets mixing 8- and 16-tooth followers. It is empty of legal actions at termination. |
| `programs`, `scores` | Own actions as numeric three-digit codes and the four `SCORES` per round, in order of reward, robust utility, nominal utility and minimum utility. Unused programs contain −1. |
| `tests` | One row per round and condition. Read the `STATUS` index, pass bit, delivered fraction and peak reaction in nN. State zero denotes unused space. A missing physical measurement uses −1. |
| `remaining` | Rounds this player can still play. |

## What the environment measures

Each action is a three-digit string. The first two digits choose spacing and axial offset on the request's 5 × 5 grid in Å. The last selects one of three follower tooth offsets. One call reveals measurements at the chosen installation under all 36 combinations of spacing error, axial error, overload and pitch time. The data come from [coupled rigid-body trajectories](../../docs/motion.md#work-and-admissibility) with atomistic contacts. These short trajectories do not include flexible bonds or an entire machine lifetime.

The score combines 25% nominal, 25% mean and 50% worst-case utility. Each side returns its highest-scoring trial. An exact tie within a history goes to the earlier proposal. The terminal payoff for the left player is 0.5 sign(Δ) + 0.5 tanh(3Δ), where Δ is the difference of the two best scores. The right player receives its negative. Both receive zero before the last step. A move that already appears in either player's own history is illegal for that player. Both may choose the same code in the same round.

The portable file stores one aggregate per action. `spacing` and `axial` are the differences in mean utility at the positive and negative stress offsets. `failure` records the worst case's termination state. A completed simulation can still violate a physical limit. `passed` is the number of admissible cases. The prompts use the same chronological summaries as the language-model revision study. For time series and per-condition measurements use AtomPile.

## Reproduce

[The preview](preview.json.gz) has 168 requests and 12,600 action measurements. Each training mesh contributes one request per duty to each of `train` and `play`. The two validation meshes contribute 16 requests. The 72 test requests are the preselected [complete-cycle panel](../../docs/motion.md#complete-cycles-on-held-out-meshes). The simulator here scores their short screens only. Sampling uses the request identifiers, independent of utility. The [receipt](preview.json.gz.receipt.json) binds each split to its original questions and code.

With the original moving tables and placement runs available, the following two commands rebuild the portable data. The full export uses all 10,944 original moving requests. It does not require the model checkpoints.

```sh
python scripts/drive_export.py artifacts/preview.json.gz --opponents artifacts/policies.json
python scripts/drive_export.py artifacts/atompile/league/drive.json.gz --full
python3 src/nanollm/drive_game.py artifacts/atompile/league/drive.json.gz --split validation
```

The builder rechecks the frozen source files, all 75 scores per request and two five-call histories per request against the original prompt generator. The test suite also runs the preview with third-party Python imports disabled.

## Try a different game

In [Two Cuts](../benchmark/README.md#play-two-cuts-in-pettingzoo), one player fills two missing teeth and the other picks a starting angle. Use a training file from this checkout to play either role in PettingZoo. An inspector earns more for showing where changing the answer could help.
