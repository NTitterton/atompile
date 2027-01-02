# Do the same choices hold up at shorter steps?

In a [one-tooth experiment](shared-gains.md#count-all-1536-opportunities), only four of 33 apparent improvements recovered the same launch and kept the previous successes across all three field settings. A designer can appear to win because it happens to find the errors in a quick simulation.

The [Two Cuts players](brake-players.md) make a decision before any tests on 480 random drawings. We will score their exact decisions a second way. No one gets to change an answer.

## Which wheels get another run?

Use all four test drawings for every pair of missing tooth sites. For each drawing take the answers from four methods.

| Player | How it chooses |
| --- | --- |
| Supervised | Six passes learning from the 1,920 training drawings |
| Fixed opponent | Same start, then four more passes against the supervised opponent |
| Self-play | Same start and training budget as fixed opponent, with changing rivals |
| Local rule | Fit a value to each ordered triple of adjacent cuts on the training set |

The learned teams average their three policies before deciding. Use the [published prediction procedure](brake-players.md). If two or more methods choose the same cut pair, simulate that wheel once per traversal and credit the same observations to every method that chose it.

We fixed the [comparison](../configs/fine-cuts.json) before training those players and before evaluating the held-out designs. The full 20 fs screen remains the main test. This follow-up changes only how we judge the designers’ choices on the random panel. The [repeating rim](five-brake-design.md#what-would-count-as-a-better-machine) has separate design and contact tests.

## What counts as a success?

For every wheel keep the 16 openings, eight starts at each opening, five brake settings and 81.5 Å shaft spacing. Restore the full field resolution. Repeat at 5 and 1.25 fs. Check against the known repeating wheel and redo the entire measurement in reverse order, including the brakes and launches.

A start earns credit only if **all ten trials** pass. For that start take the average of the two integer [work scores](five-brake-design.md#count-starts-and-useful-work-together). A lost start contributes zero to both. Average over the same 128 starts. Separately report the score at each time step and the starts gained and lost compared with the original screen.

First compare the mean self-play score with the supervised mean on exactly these 480 questions. Count how often the winner changes within a drawing. Distinguish ties from copying the same action. Repeat the 20,000 paired resamples within tooth positions and report the range of the change in the gap as well as the gap itself. These ranges describe sensitivity to which drawings are included.

The two finer settings differ in time step. Compared with the original screen, the spacing of the field samples changes too. These are rigid-gear estimates using interpolated interactions. They can disagree with [direct atomic contacts](cut-loads.md).

## Repeat the comparison

The [selection step](../src/atompile/fine_cuts.py) verifies the frozen GPT-OSS votes before listing the wheels. The [runner](../src/nanollm/workshop/fine_cuts.py) computes both time steps, compares measurements with the reverse traversal and then joins the original 20 fs observations by the complete wheel. You can interrupt either traversal and repeat that command using the same directory.

Use the [CPU environment](../AGENTS.md#checks) with the Five Brake and Brake Players files, including the training archive. To rerun the motion tests also provide the [indexed fields](indexed-motion.md) at `runs/indexed-motion`. Begin with a working copy without the three new `reports/fine-cuts*` files.

```sh
export PYTHONPATH=src
tool=scripts/workshop/fine_cuts.py
hash_file() { shasum -a 256 "$1" | cut -d ' ' -f 1; }
tasks=$(hash_file reports/brake-tasks.json)
votes=$(hash_file reports/brake-players.json)
for stage in select confirm
do
    python "$tool" "$stage" --tasks "$tasks" --votes "$votes" || exit 1
done
choices=$(hash_file reports/fine-cuts-choices.json)
for stage in measure repeat
do
    python "$tool" "$stage" --choices "$choices" --workers 7 || exit 1
done
test_hash=$(hash_file reports/brake-test.json)
for stage in record verify
do
    python "$tool" "$stage" --choices "$choices" --test "$test_hash" || exit 1
done
```

With the published files already in place, supply the three digests for `reports/fine-cuts-choices.json`, `reports/brake-test.json` and `reports/fine-cuts.json` to check the scores without starting new simulations.

```sh
PYTHONPATH=src python scripts/workshop/fine_cuts.py check --choices "$CHOICES" --test "$TEST_HASH" --sha256 "$RESULT"
```

The paired difference is an exact integer numerator over 128,000,000 per drawing at a single step. The joint comparison uses 256,000,000 because both scores contribute. In each transition table the rows are the results for self-play at 20 fs and the columns are the results at the indicated resolution. Use the order loss, tie, win on both axes. The diagonal includes cases where both teams submitted exactly the same wheel.

## Which submissions overlap?

The four methods submitted 1,920 answers. The [locked list](../reports/fine-cuts-choices.json) has **1,092 distinct submitted wheels** and the separate Uniform control. All four designers chose the same answer on 52 drawings. On 257 drawings they chose two different answers between them. They chose three on 158 drawings and four on 13. Each gear is measured once per traversal at each step. This gives 1,399,040 launches per traversal including the control.

The decisions come from the [public vote file](../reports/brake-players.json). We reconstructed every completed drawing and checked the order before starting either the main test or this finer comparison.

## Does the advantage survive?

**The lead over supervision fell from 103 successful starts to nine.** In the [joint evaluation](../reports/fine-cuts.json) self-play kept 32,668 of 61,440 starts working and supervision kept 32,659. The gap in work credit was +0.000255. The paired 95% interval crossed zero. These tests leave open which policy will do better on another draw of wheels.

| Test | Self-play | Supervised | Fixed | Local | Self-play minus supervised | Paired 95% range |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original 20 fs | 0.339223 | 0.337561 | 0.339211 | 0.341050 | +0.001662 | +0.000360 to +0.002995 |
| 5 fs | 0.338181 | 0.337543 | 0.338234 | 0.339732 | +0.000638 | −0.000661 to +0.001944 |
| 1.25 fs | 0.338712 | 0.338117 | 0.339439 | 0.339181 | +0.000595 | −0.000762 to +0.001955 |
| Pass at both fine steps | 0.306770 | 0.306515 | 0.307227 | 0.307045 | +0.000255 | −0.000686 to +0.001179 |

Each cell averages all 128 starts on each of 480 drawings. The last row is stricter than either of the two rows above it. For self-play, 2,103 starts passed only at 5 fs and 2,139 passed only at 1.25 fs. All 4,242 earn zero in the joint score. The estimated change in the gap from the original to the joint evaluation was −0.001407, with a paired range from −0.002900 to +0.000067.

### What changed on individual drawings?

Self-play and supervision submitted identical cuts on 246 drawings. Of the other 234, **107 switched winners** when we moved from the screen to both fine steps. Of the original 130 wins for self-play, 71 held and 59 became losses. Of its 104 losses, 48 became wins and 56 stayed losses. This left 119 wins and 115 losses. In both tests the only ties came from identical choices.

| Player | Successful starts at both steps | Retained from screen | Newly passed | Lost from screen |
| --- | ---: | ---: | ---: | ---: |
| Self-play | 32,668 | 31,307 | 1,361 | 3,530 |
| Supervised | 32,659 | 31,277 | 1,382 | 3,457 |
| Fixed | 32,697 | 31,313 | 1,384 | 3,522 |
| Local | 32,690 | 31,342 | 1,348 | 3,622 |

On the same drawings the two learned methods shared 31,818 successful starts. Self-play passed an additional 850 while supervision passed a different 841. Holding the choices fixed exposes how sensitive a small advantage is to the dynamics used to judge it.

Each of the two traversals ran 1,399,040 launches including the control. A separate implementation recovered all scores, start transitions and 20,000 paired draws from the [two sets of masks and work records](../reports/fine-cuts.json.gz). All four methods saw the same starting conditions. The intervals describe variation with the sampled drawings under this simulation protocol. They do not estimate the uncertainty of a physical experiment.

[Compare the two motors and all eight starting conditions](drive-modes.md#which-drive-accounted-for-the-change). On the torque motor the two designers traded 1,638 passing starts at the finer settings and finished two apart.

### Inspect the 107 reversals

Open [Which cuts hold up?](../site/cut-results.html) from a checkout or a gallery built with the [finer results](../reports/gallery-fine-cuts.json). Expand the finer steps comparison and choose **See switches**. [Try drawing 4](../site/README.md#why-did-the-winner-change) to trace the shift from the score to one of its affected starting conditions. Select speed or torque to inspect the [motor breakdown](drive-modes.md). The score on each tile still describes the original 20 fs trial. The table below it compares only the two teams’ actual submissions.

## Compare an individual start

[Fine Brakes on Hugging Face](https://huggingface.co/datasets/nicktitterton/atompile/tree/fine-brakes) contains the selected wheels, three field settings, all shortlist rankings and the direct launch records for five designs. Its manifest SHA-256 is [`0e1c2f1e0ee31fd567998dd35b57711a1c1a1d1adf727c58621c08c31e5c9704`](https://huggingface.co/datasets/nicktitterton/atompile/blob/17406888ff1077fbdc24eca8bb548fd684630551/manifest.json).

From a checkout with the [data tools](data.md) installed, run `python scripts/download_experiments.py fine-brakes`. The first exercise selects the same physical start on one wheel under all three field settings.

```python
from atompile import fine_brakes as f

db = f.evidence()
gear = next(f.pairs(db))
assert gear.drawing == "0000021121210123"
launch = gear.start(0)
print(launch["fields"]["5fs"])
print(launch["numerator"] / launch["divisor"])  # 0.5573555
print(gear.joint["robust"])  # 69 out of 128
```

The motor runs forward from a moving start at opening zero. Its 5 fs credit is 557,304 millionths. At 1.25 fs it earns 557,407. Both runs pass all five brakes, so the joint score keeps half of the odd numerator 1,114,711. Try other starts between 0 and 127. A single miss in either fine setting makes the joint numerator zero. The five load flags are always present. Only starts with five passes have an energy triple, in microelectronvolts.

The 1,092 test wheels appear in drawing order. The `moves/test` table links all 1,920 player decisions on 480 questions to these wheels. Many decisions share one measurement. An unchosen wheel can have a 20 fs score in [Five Brakes](five-brake-design.md#try-a-two-cut-game) without a matching fine test here. Treat that result as missing.

The second exercise [replays the repeating panel](rim-survey.md#what-did-the-shortlist-miss). Use a small download of just `ranking/repeat` for `shortlist`, or the full archive for all checks.

```python
for budget in (1, 24, 215, 395, 1080):
    r = f.shortlist(db, budget)
    print(r["drawing"], r["coarse_rank"], r["passes"][-1])

for role, row in f.transfer(db).items():
    print(role, row["field"], row["direct"], row["shared"])
    print("Gained", row["gained"], "Lost", row["lost"])
report = f.replay(db)
```

The 1,129 repeating wheels are oriented variations of one gear, including 48 single changes and the control. The shortlist only ranks the 1,080 double changes. `transfer` compares the joint field passes with the joint direct passes on the four nominated gears and the unchanged one. For the learned choice both counts are 73, but only 69 are the same starts. Four gains offset four losses. Gear selection preceded direct testing.

The [reader](../src/atompile/fine_brakes.py) uses the packaged tables. The [replay](../src/atompile/fine_brake_replay.py) recovers the random-panel scores, 20,000 paired draws, [motor splits](drive-modes.md), the [rankings](rim-survey.md), and both rounds of direct comparisons from the raw start records. It needs no model or simulator. To repeat the calculations with forces, use the separate simulation protocols. These tests cover rigid wheels with fixed mounting and one model of the contact forces.
