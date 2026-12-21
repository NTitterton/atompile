# Can a designer learn which experiment to run next?

A designer can afford five short simulations before committing to one mounting position. Where should the shafts go on the first attempt? If the teeth lose contact or the mount overloads, where should the next attempt go? The best choice after five attempts depends on **both the positions tested and the decision to keep one**.

The [v1 reviser](revision.md) learned from fixed histories, using the change in short-test utility after a single proposal. A [full-cycle selector](robust.md#can-gpt-oss-learn-from-the-consequences-of-full-turns) chooses among five positions already proposed. Here the policy experiences all five of its own choices, then recommends one of them. Train the whole sequence on the outcome of that final choice over four complete rotations. The [protocol](../configs/five-probes.json) uses the existing [Full Turns schedule](full-turns.md#what-is-fixed), with decisions to be fixed before evaluating the remaining 336 requests.

## The experiment

Give each player the same printed request and all 75 legal coordinates. Each chooses five **different** positions in sequence. On each call the simulator reveals the 36 pass flags, 36 credited deliveries, the two means and the [original league score](comparison.md) for the selected position only. These are the short, two-pitch runs. Each player sees only its own experiments. On the sixth decision, choose one of the five positions for the whole mission. Only then score the two players on the four long trajectories. Both get the same commands and disturbances. Count a failed trial as zero.

The **joint** model uses frozen GPT-OSS-120B prompt states and the printed [mechanical features](full-turns.md#what-if-each-code-is-converted-to-a-physical-position). Feed the 2,880-dimensional state through a trainable projection once per request. The **geometry** control sees the mechanical features alone. Both are shared neural policies over physical positions. This experiment adds a policy to the language representation. Its weights are separate from the v1 attention adapters.

1. Encode each candidate with the same projection of the request and its own eight coordinate features. The joint policy adds a projection of the centered, normalized language state.
2. For each earlier test, take the signed and absolute differences between the candidate's coordinates and the measured coordinates. Combine a projection of these differences with a projection of that test's observations. Apply SiLU and average over earlier tests. At the opening use zero for this term. Add the result to the candidate encoding and score the remaining actions. This gives a common rule for a first experiment and for changing course.
3. A second score selects among the five measured positions using each one's encoding and its own short measurements. It does not use the order of the tests except to break ties. Both scores use 32 hidden units and SiLU.

## Training and controls

- **Supervision.** Use the 4,800 training requests. On each of the first five calls draw a move from the current policy mixed with 25% uniform exploration among untried actions. For each of those decisions, match a soft target over the remaining actions. For the final decision, match the corresponding target over the five observed positions. Targets are proportional to the exponential of long-run utility divided by 0.08. The utility is 75% of mean credited delivery plus 25% of the minimum across the four cases.
- **Self-play.** On the separate 4,800 play requests, sample four complete searches per request. Draw an independent opponent for each search using the current or a uniformly chosen earlier policy, with equal probability of the two sources. Choose the source and version once per batch. Neither side sees the opponent's hidden choices. Split the terminal reward equally between the utility difference and a vote comparing the outcomes with margin 0.01, using the same mean and minimum weights. Apply this reward to **all six actions**. Use the other three rewards for the same brief as a baseline.
- **Direct reward.** Initialize from the same supervised checkpoint and repeat the sampled updates using only the final design's utility. Both policy gradients use a KL penalty toward the supervised policy at each history and an entropy bonus. Retain the same number of searches by the updated player.
- **Fixed ranking.** At evaluation, take the five leading moves of the league player's opening distribution. Give this list to the very same final selection rule. This control has the same opening, simulator budget and final decision rule. It measures the additional benefit of using observations when proposing moves.

Use eight epochs for each stage, three seeds and both input types. Keep the last checkpoint. Average action probabilities across the three players at the **same** history before each decision. Round to eight decimal places before resolving ties by menu order for proposals and by attempt order for selection. Save each seed's own sequence separately. Both fixed and adaptive policies see 180 short trials per request, plus the center reading already in the brief. Full-turn grades never enter these observations. The training and play requests can share physical trajectories.

## What would count as improvement?

The primary comparison is **adaptive minus fixed ranking for the joint league player** in mean credited delivery on the [reserved 336 requests](full-turns.md#what-remains-reserved). Compare the two players on the same requests. Report all four cases and the 5th and 95th percentiles from 8,192 paired resamples within gear pair, load and pitch period. Count perfect four-case requests and examine the contribution of shared passes, gains and losses. Compare against supervision, direct reward, the geometry league, taking the opening position and selecting by short mean or short league score. Also report the best score available within each proposed list in hindsight. Repeat on all 960 requests as a secondary analysis. These are the same three test meshes as the other Full Turns studies.

## Did adapting the experiments improve the result?

For the [joint league player](../reports/probe-results.json) the estimated effect was **−0.15 percentage points** of delivery on the 336 reserved requests. The 90% interval of **−0.91 to +0.55** includes zero. Adapting the proposals gained three requests passing all four and lost three. The sign changed to +1.48 points when the 24 operating cells received equal weight. The smallest cells contain just one request.

| Training | Fixed delivery | Adaptive delivery | Fixed all four | Adaptive all four |
| --- | ---: | ---: | ---: | ---: |
| Joint supervision | 14.02% | 13.80% | 44 | 44 |
| Joint direct reward | 14.74% | 13.77% | 46 | 44 |
| Joint league | 15.24% | 15.08% | 46 | 46 |
| Geometry supervision | 18.65% | 19.35% | 67 | 68 |
| Geometry direct reward | 18.62% | 19.49% | 68 | 70 |
| Geometry league | 18.81% | 19.47% | 68 | 67 |

**Choosing what to keep was a bottleneck.** The joint league opened at 13.80% delivery. Choosing from the adaptive list with hindsight could have yielded 14.72%, 15.86%, 16.83% and 17.88% after two through five attempts. It had an all-pass position available on 63 requests after the fifth test. The fixed list had one on 66. Choosing by short mean on the adaptive list scored 15.18% and by short league score 14.15%. Both rules use the same 180 short observations as the learned selector.

Across the two joint league players there were 297 common individual passes, 19 gains and 21 losses for the adaptive player. On common passes, delivery rose from 64.40% to 64.55%. The three adaptive runs scored 14.98%, 14.84% and 15.08% individually. On all 960 requests, the adaptive ensemble scored 14.76% and passed 130 requests, compared to 14.79% and 133 for the fixed list.

The geometry league gained 0.66 points of mean delivery from adapting, with an interval of +0.38 to +0.95. Its strict pass count fell by one. On all 960 requests the same comparison gave 18.88% versus 18.57%. This is a secondary result. The joint player was the primary test.

## Play both roles

The [PettingZoo environment](../src/nanollm/probe_env.py) can read either fitting split of a Full Turns snapshot. Install the `rl` extra. Use a snapshot containing prompts, short readings and full-cycle labels for the role. A language-aware player also needs that split's `states` table.

```python
from pathlib import Path
import json
from nanollm.probe_env import ProbeDuel

root = Path("artifacts/experiments/full-turns")
pin = json.loads(Path("reports/full-turns.json").read_text())["sha256"]
env = ProbeDuel.open(root, sha256=pin, role="play", states=False)
views, info = env.reset(seed=617)
for k in range(6):
    actions = {p: env.action_space(p).sample(mask=v["action_mask"]) for p, v in views.items()}
    views, rewards, done, cut, info = env.step(actions)
    print(k + 1, info["left"]["code"], rewards["left"])
print(info["left"]["probes"], info["left"]["delivery"])
env.close()
```

For each player, `remaining` counts probes only. An unused row of `attempts` is −1. Row `i` of `readings` belongs to attempt `i`. Its 75 values are the 36 pass flags, the 36 credited deliveries in the same order, the short league score, the pass fraction and the mean credited delivery. Untried actions are legal until the fifth result arrives. Then the mask flips to allow only those five tested actions. Both rewards are zero until the commitment. Use `nanollm.rl.Against(env)` with Gymnasium to train one player against a uniform opponent.

## Reproduce a search

With the Full Turns snapshot in `artifacts/experiments/full-turns` and the `train` extra installed, run the following from the repository root.

```sh
python scripts/probe_inputs.py --out runs/my-search/inputs.json
python scripts/fit_probes.py runs/my-search
python scripts/fit_probes.py runs/my-search --verify
python scripts/probe_choices.py --base runs/my-search --out runs/my-search/reports
```

The simulation workspace can substitute for a snapshot with `--cache runs/full-inputs`. Both paths check the pinned observations. The trainer fits six supervised policies and makes two independent copies of each to optimize direct reward or league play. A completed fit is reused only if its inputs, software, parent checkpoint and file hashes match. The verifier checks all 18 histories and reconstructs the six bundles from individual fits. Keep each run in a separate directory. Floating point differences across hosts can change the samples during training.

The last command needs NumPy, SciPy and safetensors for inference. It stores the five adaptive and five fixed attempts for each player, plus the chosen position and two short-score controls for each list. The raw CSV digest supports comparison across computers with different compression libraries. The `trials` count in this file is a budget of lookup calls, including repeated lookups of the same trajectory by different policies. It is separate from the number of unique simulator runs.

When every search has finished, score all decisions with `python scripts/probe_results.py --choices runs/my-search/reports --dest runs/my-search/results.json`. The evaluator checks every question, the two openings, the attempts, which positions are eligible and how both short controls would have chosen. It then opens the long trajectories. In the resulting report, `players.joint.league.adaptive_minus_fixed` gives the primary comparison within the reserved panel. An increasing `best_curve` tracks the best long-run mean available as each attempt is added. This is a hindsight bound. The difference between the final bound and the chosen mean measures how much the designer left on the table when committing.

## Try a new mounting

Build a fresh [placement request](../examples/drive/README.md#test-a-new-mounting-under-load) and run the released geometry league policy against the direct policy that sees [interpolated motion estimates](fast-turns.md). Both sides receive the same nominal two-pitch reading. Only the left player gets to ask five more questions. This comparison demonstrates the mechanics of the two methods. Their information budgets differ.

```sh
nanollm turns simulate runs/try-search --request examples/briefs/cycle-placement.json \
    --left probe-league --right full-fast-direct --workers 2
```

Check `left.order` in `result.json` for the five distinct moves in order, `left.probes` for the 36 short measurements on each, and `left.code` for the submitted move. The final trajectory records give the four longer disturbances. Compare `probe-league` to `probe-league-fixed` to give the two players equal budgets. Both can choose among their five tests. The fixed player has to name all five up front. If both policies ask for the same observation the simulator reuses it. The `short_trials` count includes the shared center and counts each group of 36 once per distinct tested move.

Also try `probe-supervised` or `probe-direct` with the same optional `-fixed` suffix. The interpolation players are `full-fast-sft`, `full-fast-direct` and `full-fast-league`. These commands use CPU inference. The six [search bundles](../reports/probe-fits.json) each contain three seeds. The joint variants additionally require the matching GPT-OSS prompt states. The [search records](../reports/probe-choices.json) give the digest of the uncompressed decision file so independent readers can check its contents.
