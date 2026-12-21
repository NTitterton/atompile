
# Can a second player learn where a gear pair will fail?

The earlier [placement league](full-turns.md) pits two designers against each other. Short training improved mean delivery for the GPT-OSS output adapter but left just one validation choice that passed all 36 conditions. This experiment gives the second player a different job. **See the proposed mount and choose a physical test that might break it.** A designer facing this player might learn to avoid fragile proposals. The same mechanism might also spend most of its time on unavoidable failures.

## How the two players learn

1. Restore one supervised [coordinate policy](full-turns.md#what-if-each-code-is-converted-to-a-physical-position). It assigns a probability to each of 75 legal mounts. The spatial policy reads the last GPT-OSS state and geometry. The geometry control sees the same printed information without that state.
2. Sample a mount and two conditions for that mount. One condition is always drawn uniformly. The tester chooses the other. During short training there are 36 combinations of spacing, axial offset, load and speed. During full-turn training it chooses nominal, near, far or reverse.
3. Score a successful run by the fraction of supplied work delivered to the load. Give failures zero. The designer receives the average of its two readings. The tester receives the uniform reading minus the reading it chose. The uniform reading is independent of its choice, so it serves as a baseline.
4. Use 16 independent proposals per request. Update each player from the same batch. Neither sees the other's gradient. The supervised policy anchors the designer. Both learned testers are penalized for departing from a uniform distribution. At deployment remove the tester entirely.

The [registered comparison](../configs/stress-play.json) uses four testers, the same 4,800 self-play requests and the same proposal budget in each arm.

| Tester | Information at decision time | What the comparison tests |
| --- | --- | --- |
| Uniform | Number of conditions | What two ordinary samples teach |
| Global | One learned distribution shared across every request and placement | Whether some conditions are harder throughout |
| Conditional | Request features and the sampled mount's physical coordinates | Whether a different test is useful for different mounts |
| Oracle | All recorded conditions of this move in training | What a perfect worst-case test would teach |

The oracle uses privileged measurements. Its designer optimizes the average of mean and minimum credit in expectation. This need not maximize delivery or the chance of a complete pass on an unseen mesh. The two sampled outcomes can also agree. A failed stress proposal and a failed reference carry no advantage for the tester.

## What would count as improvement?

Freeze all first choices after eight epochs for each of three seeds and for their ensemble. No selection by validation results. The primary comparison is the spatial designer trained on **full turns**, conditional versus uniform. On the [336 reserved requests](full-turns.md#what-remains-reserved), count successes on all four conditions and compare average delivery with zeros for failure. Require a positive lower endpoint on both paired 90% intervals to describe a joint gain. Also compare delivered work on common passes. A change in success rate alone can change the average credit.

Report the reference controls, per-seed variation, an equal-cell sensitivity check and the larger 960-request panel separately. New mounting requests can share trajectories with earlier ones. The study measures how well the policies select placements on this grid. The simulator uses rigid rotors at a prescribed drive rate. The tests do not establish a fabrication tolerance.

## Did the tester find the weak conditions?

**Yes, on the short validation panel.** For a fixed comparison, give every tester the supervised designer's placement. Among the spatial designer's 384 proposals, 362 passed some of the 36 conditions and failed others. For geometry the corresponding number was 352. The first two columns below measure the probability of selecting a failing test on these mixed cases. We averaged the exact probabilities, so there is no noise from drawing a test at evaluation. The final two columns include every request.

| Tester | Find a spatial failure | Find a geometry failure | Spatial credit under that test | Geometry credit under that test |
| --- | ---: | ---: | ---: | ---: |
| Uniform | 54.9% | 50.9% | 33.26% | 38.42% |
| Global | 55.5% | 51.5% | 31.40% | 36.19% |
| Conditional | **76.1%** | **68.0%** | 12.55% | 19.44% |
| Oracle | 100% | 100% | 1.04% | 3.58% |

The global tester put more weight on tests that often cause failures. Giving the tester the proposed mount and brief helped it find failures that the same distribution across all mounts rarely exposed. This check measures the ability to **find failures in a fixed policy**.

## Did the designers learn to avoid them?

The designers learned from the sampled challenges above. At validation, take away the tester, choose one placement from the ensemble, then grade that placement on **all 36 conditions**. Compare the 384 results with [the supervised baselines](full-turns.md#did-physical-coordinates-help-on-the-short-validation-panel).

| Training opponent | Spatial delivery | Pass all | Geometry delivery | Pass all |
| --- | ---: | ---: | ---: | ---: |
| Supervision only | 33.26% | 8 | 38.42% | 26 |
| Uniform | 33.96% | 4 | 37.51% | 21 |
| Global | 33.67% | 4 | 36.86% | 18 |
| Conditional | 34.03% | 7 | 38.60% | 27 |
| Oracle | 33.95% | 9 | 38.46% | 22 |

On these short tests the spatial designer trained against the conditional tester beat uniform training by three complete passes, but still trailed its supervised starting point by one. The geometry control led on both measures with a conditional opponent. Its advantage over supervision alone was one complete pass and 0.19 percentage point of delivery. These are secondary results. The registered primary comparison needs the longer integrations.

[Training records](../reports/stress-short-fits.json) · [Validation diagnostics](../reports/stress-short.json) · [Frozen choices](../reports/stress-short-choices.csv.gz)

The Mac trained the 24 continuations from the Spark's supervised weights. The two hosts independently recovered the same 43,008 choices. For a fresh run with the [coordinate training files](full-turns.md#use-the-coordinate-policies-without-torch) available, use the following. The last command checks the decisions before reading any test grade.

```sh
python scripts/stress_fit.py short
python scripts/stress_choices.py short
python scripts/stress_results.py --check-only short
```

## Did the learned tester improve the final design?

The [preselected comparison](../reports/stress-evaluation.json) missed both thresholds for a joint gain on 336 reserved requests. With GPT-OSS and physical positions, the conditional tester led uniform training by **0.15 percentage points** of mean delivery, with a 90% interval of −0.21 to +0.50. Coverage rose from 45 to 46 requests, a change of +0.30 points with an interval of −0.60 to +1.49. Three requests gained coverage and two lost it.

| Training opponent | Positions and GPT-OSS | All four | Positions alone | All four |
| --- | ---: | ---: | ---: | ---: |
| Uniform | 13.63% | 45 | 18.79% | 66 |
| Global | 13.33% | 45 | 18.76% | 67 |
| Conditional | 13.78% | 46 | 18.74% | 66 |
| Worst available | 13.64% | 43 | 18.66% | 65 |

The conditional player gained 12 individual passes over uniform and lost eight. On the 274 that both passed, delivery fell from 65.06% to 64.97%. Weighting the 24 operating cells equally gave a smaller overall gain of 0.04 points. On all 960 requests the conditional player scored 13.24% and passed all four on 121, versus 13.28% and 118 for uniform.

In seed order the conditional player reached 14.44%, 14.06% and 13.56% versus 15.15%, 13.87% and 13.54% with uniform training. The direction varied with initialization. With short feedback the two ensembles reached 14.05% and 13.95%. A tester finding harder cases during play gave little evidence of a better first proposal within this menu.

## Play the training game from Machines v1

Use this environment to train either side with your own algorithm. One episode is a design followed by one test. All outcomes come from recorded, prescribed-speed simulations. Both the learner and the opponent receive observations before seeing any results. The player choosing a test sees the proposed position. It cannot see which comparison test the environment will sample.

```sh
uv sync --frozen --extra hub --extra rl
. .venv/bin/activate
python scripts/download_v1.py machines
```

The public [Machines archive](../RELEASE.md#recover-the-exact-v1-files) contains the 36 short conditions. The reader reconstructs 12,960,000 grades from the play prompts and 15 training motion shards, then checks the complete arrays of delivery and pass flags. It does not read validation or test outcomes. No model weights, CAD checkout or native build are needed to start. The seven geometry players included with the package are suitable for practice.

### Train the tester against a frozen designer

Use [Gymnasium](https://gymnasium.farama.org/) to control one role. An opponent accepts a fresh view and a NumPy random generator and returns a legal index. The learner gets exactly one move per episode. Here it selects the overloaded condition with nominal mounting and pitch time.

```python
from nanollm import stress_env
from nanollm.gears import turn_models
from nanollm.rl import text

game = stress_env.StressTest.from_machines("artifacts/snapshots/v1/machines")
model = turn_models.load("short-conditional")
env = stress_env.Against(game, role="tester", opponent=lambda view, rng: model.act(view))
view, ids = env.reset(seed=42, options={"index": 9})
print(text(view))
print(stress_env.condition(game.size, 18))
end, reward, done, truncated, info = env.step(18)
print(info["code"], info["delivery"], info["passed"], reward)
env.close()
```

The order is `(reference, chosen test)`. The reward for the tester is the first delivery minus the second. Use `stress_env.Against(game)` to play the designer against uniform tests. The designer receives the mean of both readings. Zero credit can mean a failure. Read `passed` to tell.

### Train both players

Use the same game with the [PettingZoo sequential API](https://pettingzoo.farama.org/api/aec/). This example chooses the first legal index at each turn. Replace that line with your own policies.

```python
from nanollm.stress_env import StressTest

game = StressTest.from_machines("artifacts/snapshots/v1/machines")
game.reset(seed=42)
for agent in game.agent_iter():
    view, reward, done, truncated, info = game.last()
    if done or truncated:
        print(agent, reward, info)
        game.step(None)
    else:
        action = int(view["action_mask"].argmax())
        game.step(action)
game.close()
```

- The designer receives `request`, all 75 rows of `moves` and the printed prompt. The [features](../src/nanollm/gears/coordinate_inputs.py) are the same as in training. An optional `hidden` state from Full Turns goes to the designer alone.
- The tester receives the same `request` and the selected eight-component `proposal`. Call `condition(36, i)` to read an action. Indices are `12X + 4Y + 2L + T`. X and Y each select −1, 0 or +1 steps on the spacing and axial axes. L applies the overload and T exchanges 18 and 54 ps per tooth. Index 16 is nominal. The reference is independent and may coincide with the tester's choice.
- After the test each agent takes a final `None` step to read its own reward. These rewards need not add to zero. Use the [simultaneous duel](full-turns.md#play-all-75-moves) for a zero-sum competition between two designers. `TurnDuel.from_machines(folder)` uses the same short trials.
- For longer trials, `StressTest.open(folder, sha256=pin)` expects a [Full Turns](full-turns.md#build-or-check-a-local-snapshot) snapshot. In that game the tester chooses one of four conditions in the order nominal, near, far, reverse. Choose `role="train"` for the supervision prompts in either game. `role="play"` is the default. Do not evaluate generalization on these two training splits.

### Play against the trained opponent

The reader bundles [four short-test policies](../reports/testers-short.json) and [four full-turn policies](../reports/testers-full.json). Replace `short-` with `full-` to choose among the four full-turn conditions. The two kinds of games have different action counts. Each name identifies the horizon, the kind of designer it faced during training and the information it uses to challenge a mount. For instance `short-spatial-conditional` learned against a designer with access to GPT-OSS states. The tester itself needs only physical features. `short-geometry-global` learned one common distribution against the geometry player. All eight average the probabilities of three runs. None reads a result before choosing.

```python
from nanollm.gears import turn_models
from nanollm.stress_env import Against, StressTest

game = StressTest.from_machines("artifacts/snapshots/v1/machines")
rival = turn_models.tester("short-geometry-conditional")
env = Against(game, opponent=rival.act)
view, _ = env.reset(seed=42)
action = turn_models.load("short-sft").act(view)
_, reward, _, _, info = env.step(action)
print(info["code"], info["condition"], reward)
env.close()
```

Use `rival.predict(prompts, codes)` for the full distributions on new briefs in the same language. Give one three-character code per prompt. The probabilities describe which tests the policy would choose. They do not measure the chance that the gear will fail.

## Fit both players

The [standalone trainer](../scripts/fit_stress.py) uses only data from a public archive and the registered settings. Run this on a CPU with the training and Hub extras installed. Use fresh output folders. The first run includes supervision. The second begins from exactly the same supervised players as the recorded experiment.

```sh
python scripts/download_v1.py machines
python scripts/fit_stress.py runs/my-stress
python scripts/fit_stress.py runs/my-stress-replay --use-supervisor
```

- Each command plays **1,843,200** proposals on 4,800 requests. The conditional pair makes 1,200 updates per side across the three seeds. Use `--opponent global` for a tester that ignores the brief. The `uniform` and `oracle` controls update only the designer.
- Load the `designer.safetensors` weights with `CoordinatePicker.open`. Load a learned `tester.safetensors` with `StressPolicy.open`. The `training.json` record has the file digests, inputs, epoch results and counts. `validation.json` and `test.json` map question IDs to the designer's selected codes. Predictions use no held-out scoring information.
- To train from a different horizon or with GPT-OSS states, supply the [Full Turns](full-turns.md#build-or-check-a-local-snapshot) directory as `--dataset` and its trusted manifest digest as `--sha256`. Use `--feedback full` for four complete-cycle challenges. Use `--variant spatial` to include the model state and train the supervisor from scratch.

On the Mac, `--use-supervisor` reproduced every epoch of conditional play, both final weight files and all 1,344 choices byte for byte. Repeating supervision too changed 22 validation choices and 47 test choices. The original supervisor was trained on the Spark. These differences measure training sensitivity. Reading the saved tester weights on both processors recovered all 14,515,200 challenge probabilities to within 0.00002 of Torch across the four policy types.
