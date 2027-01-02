# Rim Replays

[Eight Moves](eight-moves.md) asks a trained policy to design a 16-tooth carbon wheel by filling two covered sites at a time. The wheel’s mass stays fixed. What changes when the designer can see its own earlier decisions? This AtomPile edition lets you play the 120 schedules, reconstruct the paths of eight players and inspect the evidence behind the scores.

[Download Rim Replays](https://huggingface.co/datasets/nicktitterton/atompile/tree/rim-replays) to play all 120 starting wheels and audit the comparison. The verified archive manifest SHA-256 is [`65c82e1ba9fe01c68d4fbb270994ba2808cb99f00410d79a8a9bcd4994a3d0f8`](https://huggingface.co/datasets/nicktitterton/atompile/blob/da5a5f30f3b5a7a3a73fca39f0614e9ab087b7a3/manifest.json).

## Replay a wheel

For a blind attempt, download just the starting schedules. The small table has no action, simulation or outcome columns. An independent player sees the same schedule as everyone else and always gets the starting wheel with two sites covered.

```sh
python scripts/download_tables.py rim-replays --table problems blind --limit-mb 5
```

```python
from atompile import rim_replays as rr

db = rr.evidence()
case = next(rr.problems(db))
print(rr.query(case))                                  # X11031320102002Y
print(rr.query(case, ["00"]))                          # 0X103132010200Y0
print(rr.query(case, ["00"], independent=True))        # 3X103132010200Y0
```

Use a string for each answer. `"03"` installs cut 0 on X and cut 3 on Y. After eight moves the designer has chosen all teeth. [Play from the command line](../examples/benchmark/README.md#eight-moves) for a single wheel or a batch in a checkout.

The full archive contains answers. Keep those separate from any attempt to reproduce the blind experiment.

```sh
python scripts/download_experiments.py rim-replays
```

```python
from atompile import rim_replays as rr

db = rr.evidence()
case = next(rr.problems(db))
for player in ("league", "simultaneous"):
    choices = []
    for turn in rr.path(db, player, case["index"]):
        seen = rr.query(case, choices, independent=player == "simultaneous")
        assert seen == turn["visible"]
        choices.append(turn["answer"])
        print(player, turn["step"], seen, turn["answer"], turn["after"])
    wheel = rr.geometry(db).follower(turn["after"])
    print(len(wheel.numbers), wheel.signature())
print(rr.replay(db)["self_play_minus_local"])
```

## Join a move to its measurements

Use the starting wheel index and the player to identify an episode. Step numbers run from 1 to 8. All other indices start at zero. The repeated sites and equal-mass edits mean the same exact rim can occur in different episodes. A rotation changes the initial opening and can change its score.

| Question | Tables | How to join |
| --- | --- | --- |
| What was visible? | `problems/blind` and `turns/paths` | Match `index`. Look at `visible`. The `before` and `after` wheels both include the earlier edits, even for the independent player. |
| What did GPT-OSS receive? | `prompts/model` | Match `model_group` and `index`. The first turn shares one group across the five neural players. Rule-based players have no group. |
| What scores did the models produce? | `logits/model` | For the same group and index, read all ten networks. Each row contains 32 binary32 logits in marker order, two per candidate. Use the [decision procedure](../src/atompile/eight_choices.py) for base subtraction, ensembling and rounding. |
| How did an edit score? | `fields/coarse` | Join `after` to `drawing`. Divide `coarse_credit` or its signed `change` by 128,000,000. All feedback remained hidden during play. |
| How did the complete gear score? | `scores/terminal` and `fields/fine` | Match player and index first. Then retrieve both finer grids by drawing. A start must pass five loads on each grid. Divide joint credit by 256,000,000. `initial` supplies the starting wheels for comparison. |
| What does a start mean? | `starts/settings` | The least significant bit of each mask corresponds to start 0. The five pass masks follow 650, 787.5, 925, 1,062.5 and 1,200 pN nm in order. |
| How do I build the atoms? | `rotors/geometry` and `cuts/geometry` | Read the fixed driver and intact follower, then apply the cut recipe using `geometry(db).follower(word)`. All 16 sites have four possible cuts. |
| Which finalists got a direct test? | `launches/final` and `launches/reference` | Join on the 16-digit drawing, start, brake and step size. The 1,280 Uniform launches in `reference` are reused. If the two players nominate the same rim, test it once per traversal. |
| Which protocol, seeds and versions? | `plans/settings` | The original plans and receipts include outcomes, aggregate statistics and the digests of the raw files. |

## Score one field observation

Each screen saves all five pass masks and the three energy sums in microelectronvolts for starts passing every brake at that step size. The `starts` list gives the order of the sums. A wheel rejected for imbalance gets zero credit and has no motion record. A balanced wheel can also earn zero. The reader raises `KeyError` if there is no measurement of that drawing on the requested grid.

```python
from atompile import rim_replays as rr

db = rr.evidence()
turn = next(t for t in rr.path(db, "constant", 0) if t["step"] == 8)
values = rr.readings(db, turn["after"])["20fs"]
assert int(values.rewards().sum()) == turn["coarse_credit"]
print(rr.quality(db, turn["after"]))
print(rr.quality(db, turn["after"], "fine"))
```

`replay` reconstructs all 7,680 actions from 1,382,400 stored logits and the practice coefficients. It rechecks the masks, work scores, resampling, nominations and direct launch results. It requires the full tables and CPU time. No model weights or motion kernel are needed. To ask a new question of the model or score an unseen drawing, use the original model or simulator. The archive contains observations of the visited paths.

These short rigid-body tests establish no fabrication, wear or device-lifetime claim. For data splits, keep each wheel with its rotations, repeated visits and finer trials. The `historical` flag marks a match up to rotation in the study’s earlier inventory. The 120 starting neighborhoods are disjoint by construction. Subsequent decisions may revisit an older design.
