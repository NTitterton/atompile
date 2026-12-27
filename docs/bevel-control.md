# Can the same machine start and run with a smaller motor?

[Build 1858](bevel.md#which-installation-goes-forward) worked well under prescribed motion. Holding that motion can take over twenty times the nominal load. Its controller now has to do four jobs with a hard **2× torque cap**. Start from rest in both directions and continue from nominal speed in both directions. Two competing designers can change the mounting and the feedback law. Each submits one fixed machine for every installation.

The [protocol](../configs/bevel-control.json) uses the completed prescribed-speed game and the [nominal examples](bevel-motor.md#what-happened-at-the-pilot-mounting). We registered it before the randomized motor trials. The earlier impulse peaks motivated the test. The pass conditions and energy accounting stay fixed.

## What can the designer change?

Take a nine-point grid around the chosen mounting. At each point try nine controllers. This gives 81 programs, numbered from zero with gain changing fastest. Retain the drive tube rotation of 1/16 turn, original output tube angle and zero lateral offset.

| Parameter | Choices | Baseline |
| --- | --- | ---: |
| Input shift in Å | 1.500, 1.625, 1.750 | 1.625 |
| Output shift in Å | 1.000, 1.125, 1.250 | 1.125 |
| Torque bias in multiples of the load | 1, 1.25, 1.5 | 1.25 |
| Gain on fractional speed error | 2.5, 5, 10 | 5 |

Both gears respond to the [finite motor](bevel-motor.md). Use the measured input speed every 0.5 ps and add no inertia. The command is `signed_load × clip(bias + gain × fractional_speed_error, 0, 2)`. A cold start ramps the target during the first tooth period. Allow an extra half period for the same requested travel. Score every launch by the fraction of charged input reaching the load, set to zero for any failure. For one installation, give 75% of the weight to the worst of four launches and 25% to their mean. Count a complete success only if **all four** pass.

## How do the two designers learn?

1. Run all 81 programs on the same 16 installations at 10 fs. Keep all 5,184 launch summaries, including interruptions. The two designers receive identical observations of the full table.
2. Run 8,192 rounds of simultaneous exponential weights. A tester spreads a quarter of its mass evenly over all 16 installations and the rest evenly across two it chooses. The designer can randomize over the 81 programs, and the tester over 120 pairs. Keep the four programs with highest average probability. The comparison designer keeps the four with the highest arithmetic mean on the same 16 installations.
3. Qualify each list on 16 new installations at 5 fs. Maximize half the mean plus half the average of the worst four installations. Both lists get four candidates and the same selection rule. If the designers choose the same program, the measured difference between them is exactly zero. Freeze both choices before making any test measurements.

The training loop uses full information from a small physical grid. No transformer inference or gradients enter this comparison. The output at deployment is a fixed program. Its feedback law can respond to speed error but does not observe the installation errors.

## What would count as an improvement?

Use 64 further installations at 5 fs. The primary quantity is the **change in mean four-launch utility** from the untuned baseline, program 40, to the game choice. This measures joint tuning. The comparison with the mean designer tests the contribution of playing against a tester. Report differences alongside paired 90% intervals from 8,192 resamples of installations, preserving all directions, starts and competing choices. The installation sets are distinct from those of both earlier bevel studies.

Freeze the motor at its baseline setting while retaining the chosen geometry, then do the converse. Also check build 1858 with the original controller and a cap of three times the load, program 81. Measure each distinct program only once per condition. Compare work on common successes separately from credit, saturation and speed. The comparison concerns delivered mechanical work in a rigid simulation with ideal guides and a viscous load. Electrical losses and the cost of feedback are outside the model.

For the first eight test installations repeat all programs at 2.5 fs. Compare three uninterrupted turns at 5 fs for the game choice and baseline, matching the complete one-turn trajectory hash including the cold ramp. This comparison can include early stops.

## Which designs qualified?

The [training table](../reports/bevel-control-train.json.gz) contains 3,369 passes in 5,184 launches. Of 1,296 program and installation combinations, 783 passed all four starts. The [game and arithmetic mean](../reports/bevel-control-train.json) agreed on their first three programs and differed on the fourth. All five finalists used the same feedback law, with bias 1.25 and gain 10, and passed all 64 training launches. The baseline passed 63.

| Program | Qualifies by | Input and output shifts in Å | Game probability | Mean score | Worst allowed test distribution |
| ---: | --- | --- | ---: | ---: | ---: |
| 50 | Both | 1.625, 1.250 | 21.74% | 98.47% | 98.21% |
| 23 | Both | 1.500, 1.250 | 16.24% | 98.42% | 98.12% |
| 14 | Both | 1.500, 1.125 | 11.74% | 98.38% | 98.10% |
| 59 | Game | 1.750, 1.000 | 8.14% | 98.36% | 97.91% |
| 41 | Mean | 1.625, 1.125 | 7.47% | 98.37% | 97.77% |
| 40 | Baseline only | 1.625, 1.125 | 0.05% | 92.70% | 66.67% |

The last column evaluates a **fixed** program against the tester that gives it the lowest expected score. After 8,192 rounds the average strategies bound the value of the training game between 97.79% and 98.40%. These are training scores under the stated tester constraints. The five programs advance to the separate validation installations at twice the temporal resolution.

## Which programs go to the test?

All five finalists passed all four starts on all 16 [validation installations](../reports/bevel-control-validation.json.gz). The common qualification rule splits the weight equally between the mean and the average score on the four hardest installations for that candidate.

| Program | Mean | Lowest four | Qualification score |
| ---: | ---: | ---: | ---: |
| 59 | 98.5010% | 98.2056% | **98.3533%** |
| 14 | 98.4882% | 98.2075% | **98.3478%** |
| 41 | 98.5177% | 98.1635% | 98.3406% |
| 23 | 98.5055% | 98.0924% | 98.2990% |
| 50 | 98.5052% | 97.9803% | 98.2427% |

The [frozen choices](../reports/bevel-control-validation.json) differ. The game advanced **59**, the last member of its shortlist. The mean designer advanced **14**. Both use bias 1.25 and gain 10. Their scores differed by just 0.0055 percentage points, too little to infer a benefit from the game on these data.

Test program 59 with input and output shifts of 1.750 and 1.000 Å. Compare it with program 14 at 1.500 and 1.125 Å. The mounting-only control is 58 and the controller-only control is 41. Include the baseline 40 and higher cap 81. This gives six distinct programs and 1,536 launches on 64 new installations, plus 192 finer and 64 longer trials.

## What did the smaller motor deliver?

**Increasing the feedback gain was enough to recover every start on these 64 installations.** The designer's program 59 and the simpler mean selection 14 each passed 256 of 256 launches. Using their gain with the original mounting (41) also passed all 256. Changing the mounting alone (58) recovered two of the four installations missed by the baseline.

| Program | Starts at speed | Starts from rest | All four starts | Mean utility |
| --- | ---: | ---: | ---: | ---: |
| 40 · Baseline | 128 | 124 | 60/64 | 92.7015% |
| 58 · Mount only | 128 | 126 | 62/64 | 95.1309% |
| 41 · Controller only | 128 | 128 | 64/64 | 98.2038% |
| 59 · Game | 128 | 128 | 64/64 | 98.3264% |
| 14 · Mean | 128 | 128 | 64/64 | 98.3257% |
| 81 · Baseline with a 3× cap | 128 | 115 | 51/64 | 81.3592% |

The [paired gain](../reports/bevel-control.json) from the baseline to program 59 was **5.625 percentage points** (90% interval +1.898 to +9.398). On the 252 individual launches that both passed, the difference in mean credited delivery was just +0.123 points. Reliability accounted for most of the gain. Relative to changing the controller alone, adjusting the mounting added 0.123 points of utility (+0.042 to +0.213).

The difference between self-play and mean selection was **+0.00066 percentage points** (−0.060 to +0.062). This comparison gives no evidence that the adversarial shortlist was useful here. These work fractions describe [mechanical energy accounting](bevel-motor.md) in the idealized model. The electrical cost of the motor and controller is unknown.

### Where did the failures occur?

Every failure in the [test table](../reports/bevel-control.csv) came from a forward start at rest that went too far. The allowed travel ends at 105% of the request. The four baseline misses reached 105.064% to 105.237%. Program 81 allowed more torque and overshot on 13 installations. The outcome depends on the tolerance.

At 2.5 fs all 192 repeated launches kept the same grades. The eight installations selected for repeats did not include the overshoots. The uninterrupted three-turn check also used those eight. Programs 59 and 40 each passed all 32 extended launches, with 98.86% and 99.01% utility respectively. All 64 openings reproduced the original one-turn traces.

The [flexible launch study](bevel-launch.md) asks a different question. It measures whether the speed at a motor end can represent the speed of an elastic gear rim.

## Play a training round

Use the RL extra and a pinned Bevel Control snapshot. The [reader](../src/nanollm/bevel/control_data.py) requests the `train` splits of `programs`, `installations` and `launches`. Those three tables and the manifest suffice. It verifies the action grid, assigned errors, signed requests and grade rules before opening the game.

```python
import json
from nanollm.bevel.control_data import MotorGame
from nanollm.bevel.duel import ControlDuel

pin = json.load(open("reports/bevel-control-dataset.json"))["sha256"]
game = MotorGame.open("artifacts/experiments/bevel-control", sha256=pin)
env = ControlDuel(game)
obs, _ = env.reset(seed=417)
choice = {"designer": 40, "tester": 2}
_, rewards, _, _, info = env.step(choice)
print(obs["designer"]["menu"][40], info["designer"], rewards)
print(game.program(40, case=info["designer"]["case"]))
```

The `menu` for each player gives either the 81 programs in the parameter order above or the 120 pairs of installation indices. The `cases` array gives the three displacement errors, phase error and starting position in teeth, time per tooth and unsigned load. Neither observation includes grades. After one move each, read the four credits in the order warm forward, warm reverse, cold forward, cold reverse. The tester receives the negative of the designer's reward. To average the draw under a tester action, use `ControlDuel(game, expected=True)`.

To reproduce the full-information learner, call `designer, tester = game.self_play()` and inspect `game.bounds(designer, tester)`. The [checker](../scripts/check_bevel_control.py) compares the resulting strategies with the registered solver. These average strategies have probabilities over many programs. The qualification step commits to one for deployment.

## Reproduce the schedule

Run from the repository in the project environment with a C compiler. A stage without options prints the plan without starting any simulation. The next stage reads the preceding choice. Validation and test use that choice verbatim.

```sh
python scripts/bevel_control.py train
for stage in train validation test repeat duration
do
    python scripts/bevel_control.py "$stage" --workers 4
    python scripts/bevel_control.py "$stage" --verify
    python scripts/bevel_control.py "$stage" --read
done
```

Use a new working directory for a fresh campaign, keeping the configuration files and the reports from the earlier bearing study. Each archive binds the simulator sources, schedule, choice, compiler settings and ordered measurements. With the archives in hand, use `--read` alone to recover the grades and selections on another CPU.

After all five stages, run `python scripts/bevel_control_results.py` and then repeat with `--verify`. The output CSV has a row per measured launch on the three test panels. A space-separated list records every role played by that program. The four rows at one installation share one utility and one complete-success flag. Keep them together when estimating uncertainty.

## Rebuild the five panels

The [package](../scripts/bevel_control_package.py) stores the action menu and assigned errors separately from realized installation positions. It includes the original site coordinates, bonds and both bearing scans. To recover the atom positions for any launch record, pass it to `Drawing.launch` as in the [bearing reader](bevel.md#read-the-bearing-game-as-data). Program indices in this dataset refer to the 81 training options and one high-torque comparison. They have a different meaning from bearing indices in the earlier game.

```sh
python scripts/bevel_control_package.py
CONTROL_DIR=artifacts/experiments/bevel-control
CONTROL_SHA=$(python -c 'import json; print(json.load(open("reports/bevel-control-dataset.json"))["sha256"])')
python scripts/check_bevel_control.py "$CONTROL_DIR" --sha256 "$CONTROL_SHA" --out reports/bevel-control-audit.json
```

The check reads the exported tables, restores the exact integer and float representations in each request and verifies every scheduled job. It replays the game, selects both entrants, checks the full one-turn endpoint of the longer runs and rebuilds the comparisons, including the CSV byte hash.
