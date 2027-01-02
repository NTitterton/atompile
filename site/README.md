# nanoLLM offline gallery

[**Download the 41-page gallery**](https://github.com/NTitterton/atompile/releases/download/gallery-designs-20270102/gallery.zip) (53.33 MB). Extract the folder and open `index.html`. Inspect a complete simulation, watch a whole wheel evolve over eight moves or follow the load tests on 13 lighter designs. [Verify the download](https://github.com/NTitterton/atompile/releases/download/gallery-designs-20270102/SHA256SUMS).

Build the same ZIP from [this source revision](https://github.com/NTitterton/atompile/tree/2d508c2d7cda89c176cd0cd3a31a313a23c1b2ef). The [January 1 preview](https://github.com/NTitterton/atompile/releases/download/gallery-machines-20270101/gallery.zip) and [1.0.0 archive](https://github.com/NTitterton/atompile/releases/download/v1.0.0/gallery.zip) preserve earlier versions.

Open [index.html](index.html) in a browser **from a local copy**. GitHub’s code viewer displays HTML source. Use the latest preview above or build the portable site below. It runs without an account, model download or local server.

- Choose **Inspect the gears**. Drag the assembly or focus it and use the arrow keys. Use + and − for zoom, then Home to reset.
- Switch among Pair, Face, Slice and Teeth. A slice shows atom centers within 3.5 Å of the follower’s midplane. By element uses charcoal for carbon and white for hydrogen. The shaded spheres are drawing symbols. The scale bar measures distances in the plane of the screen.
- Select **Get coordinates** for the complete pair, even from a close-up. The ZIP contains the atoms in XYZ format, a tab-separated bond list, settings and measurements in JSON, and credits. The export always uses the reference pose.
- Change the load to see the eight twist and recovery tests. **Lightest pass of the original ten** compares only the original ten candidates with tooth profile 963. It excludes the two calibration controls and later designs. The comparison can be empty.
- In **Equal mass**, compare three trades on Cut 34. The red ring marks the removed chain. The blue disk marks the restored chain. The two enlarged views show individual atoms and their bonds. Expand **Which carbon sites?** to see their original indices.
- Continue to **AtomBench** for offline practice, **AtomPile** for the table browser and **Model** to compare saved performance on different kinds of requests. The placement adapter, questions and AtomPile links open the pinned 1.0.0 editions. External study and download links need a connection.

## Try an AtomBench exercise

Open the **AtomBench** section in the checkout or in a [fresh build](#build-a-portable-copy). Start with 384 practice questions or try one of the exercises below. Measured editions include the answers. The spring estimates and recorded force tests can give different results.

| Try | What to look for |
| --- | --- |
| [Compare models](../examples/benchmark/models.html) | Explore [nine additional tasks](../docs/direct-events.md). Compare GPT-OSS before and after training, or select Inkling. Inspect the same draft across players. |
| [Find the first miss](../examples/benchmark/first-miss.html) | Order the eight tests on a wheel. Take the next disagreement to gear 51, then use [the measured version](../examples/benchmark/first-miss-measured.html) to compare how soon you stop. |
| [Replay Cut Walk](../examples/benchmark/cut-walk-measured.html) | Start at 02, 05, 10, 19 and substitute 11 for 05. The estimate suggests four passes. The [recorded tests](../docs/cut-walk.md#replay-the-same-route-with-measured-tests) give six. |
| [Play Cut Walk](../examples/benchmark/cut-walk.html) | Keep the pair at 121,998.151 Da. Try to reach [six estimates in range](../docs/cut-walk.md#play-on-one-wheel) in three swaps. The drawing changes with each preview. Only a committed move spends a turn. |
| [Guess the torque](../examples/benchmark/guess-torque.html) | Move the slider to the first hint of a change. Make your prediction, then compare the same initial motion under both signs of torque and [no load](../docs/torque-reading.md). |
| [Compare six orders](../examples/benchmark/six-orders.html) | Pick a player and follow one option across all six letters. Open the prompt, [download every score](../docs/six-orders.md#test-a-model-with-all-six-orders) or compare the pooled choice with the answer key. |

The exercises include the data needed for local scoring. Use the [question files](../docs/atombench-data.md) to evaluate a new player without revealing the answers.

## One more start

Open [one-sweep.html](one-sweep.html) from a checkout or a newly built gallery. Can you fix one failed launch without losing any of the 112 that worked? The original wheel is free to inspect. Each test of a change costs one call. You have 128.

1. Start with **Replay**, draft 421, Self-play. Click **Start** and move the slider to call 14. The first edit loses start 116. Advance once. The next edit loses start 21.
2. Go to call 47. The third edit has recovered start 125. It still owes proof of the other working starts. The last one, start 64, passes on call 128.
3. Choose **Your turn**, tooth 10, new cut **1 → 0**. Select the square in column 15 on the negative torque row marked Moving. It should read **Start 125**. Use **Test start**, then **Check working starts**. With the benefit of the replay you can finish in 113 calls.

Choose **Tip** to inspect the green carbon pair. Switch between **Original** and **Edited** without moving the camera. **Image** saves the current view. **Atom positions** saves all 13,880 atoms in Å at the nominal opening, before seating. The JSON **Play log** contains the original outcomes and only the calls spent so far. Switching back to Replay preserves a manual attempt while you stay on that draft.

[Repair Budget](../docs/repair-budget.md) compares eleven teams on 2,048 drafts. The [offline file](../reports/gallery-sweep.json) includes the full screen of 12,845,056 launches and the 2,734,624 calls made by these teams. Use this for practice. All answers are available to anyone who opens the data. Each call reads a saved 20 fs contact-field result. Drafts 0–31 also show the 5 fs and 1.25 fs checks after a successful repair. Try draft 1, tooth 12, edit 36 and start 93. A coarse success need not survive those checks.

To reproduce the saved calls and browser tests, run these commands in the project environment with Chromium available to Playwright.

```sh
export PYTHONPATH=src
python scripts/workshop/gallery_sweep.py --verify
python -m scripts.check_gallery_sweep
```

Use the [Python judge](../examples/benchmark/README.md#one-more-start) to verify a downloaded game or let a model play. For example, run `python examples/benchmark/one_sweep.py check repair-421-league-128.json` with your saved file.

## Under load

Open [cold-loads.html](cold-loads.html) from a local checkout or a fresh build. Which wheel would you install if you could set the brake yourself? What if the load changes while you are away?

1. Start with **Cold** and **Previous** at opening 7. Select **925**. Cold launches in reverse from rest with torque control. Previous misses the clearance limit. Change to **650**. Cold now passes on only one time step, so the start earns no credit.
2. Click a green digit to see the changed carbon pair. Switch wheels to compare the two tips at the same angle. **Image** saves the current view. **XYZ** and **Bonds** give the full pair in its initial pose, before settling.
3. Choose **All 128**. Compare Cold with **Uniform** and alternate between **925** and **All five brakes**. Cold leads 120 to 111 at one setting. Uniform leads 81 to 78 when the same start has to pass all ten tests. Select any square to inspect the two step sizes.

The [experiment](../docs/cold-loads.md) counts each combination of opening, direction, motor and initial speed separately. A half mark means one of the two step sizes failed. The [data file](../reports/gallery-cold-loads.json) covers all four wheels. Export **All 5,120 readings** to count the passes yourself. These are rigid contact simulations at five discrete settings.

To check the stored page against the source measurements and exercise the controls in an offline browser, run these from the repository root.

```sh
python scripts/workshop/gallery_cold_loads.py --source 27bc2871c81803af0228690db42b66cfee1cdef728b65aa63d735a60494b3286 --verify
python scripts/check_gallery_cold_loads.py
```

## Two cuts, five brakes

Choose **Play Two Cuts** in the AtomBench section of the gallery or open [two-cuts.html](two-cuts.html) in a local checkout. Both players see the same 16-tooth pattern with two blanks. Try the first random drawing, `331122120X103Y13`.

1. As the **Designer**, choose **Tip X**. Alternate between 0 and 3. The two carbon atoms at the lower right disappear and a pair appears at the upper left. Drag to see how far the pair extends. **Reset camera** restores the end view.
2. Keep 3 at X. Choose 2 at Y. **Wheel** locates both sites, **Pair** adds the small driver and **Mesh** shows the gap between them. The completed drawing is `3311221203103213`. Use **Record 32** to keep this choice.
3. Move the opening from 0 to 8. The small gear completes a full turn. The larger gear has turned only halfway. The **Image** download preserves your view. **XYZ** exports both parts at the nominal opening before any settling under load. **JSON** preserves the local coordinates, bonds and rotation for each part.
4. Switch to **Inspector**. The designer’s choices stay on a separate sheet. Each opening has eight starts. Choose the opening where switching to better tips would most improve their average score. Both blanks show all four possible pairs. The schematic has no coordinate export.

**Answer a panel.** Use **Next blank** to move between unanswered questions. Keep the two panels separate. Random has 480 questions, Repeating has 120. Each has a designer sheet and an inspector sheet. **Save draft** before leaving the page. **Open draft** merges that file with the same sheet in another session. If an answer conflicts, the existing sheet stays untouched.

**Try a constant rule.** Record a few proposals, then use **Use one answer for the remaining blanks**. This copies your current preview into empty rows. **Undo fill** preserves later hand edits. The **Save JSONL** button becomes available when the sheet is complete. Use the [Two Cuts validator](../examples/benchmark/README.md#two-cuts) in a project checkout to check the file.

The [offline data](../reports/gallery-two-cuts.json) contains the original pair, carbon selections, hydrogen cap coordinates, nominal poses and questions. It contains no predictions or grades. Each designer can make 16 proposals per question. Repeated answers on the transfer panel reduce 9,600 possible choices to 8,809 distinct wheels. The [geometry check](../reports/gallery-two-cuts-check.json) covers every one. The viewer makes no claim about motion or how to fabricate a gear.

To repeat the checks, use the project environment, [original carbon structures](../docs/data.md) and Playwright with Chromium.

```sh
export PYTHONPATH=src
python scripts/workshop/gallery_two_cuts.py --verify
python scripts/check_two_cuts_geometry.py --verify
python scripts/check_gallery_two_cuts.py
```

## Which cut wins?

[Inspect a complete run](brake-example.html). The two missing tips are at sites 0 and 3. GPT-OSS gave pair 11 about 36% of its probability and selected opening 11 for inspection. The first 11 is a pair of cuts, one per tooth. The second is a starting position out of 16. The two players see the same unfinished drawing and answer separately.

- Switch between **20 fs** and **5 + 1.25 fs**. The selected pair rises from tenth to third, even as it passes two fewer starts. Try **Best 00** at either setting. The table can also show the model probabilities, the numbers of successful starts and work credit at one opening.
- At **opening 11** under the finer settings, try **20**. It does better at that opening but worse on average. Return to **GPT-OSS 11** and choose the largest opportunity at **9**. Compare any of the eight starts with the other settings. A cross identifies the failing brake.
- Save the nominal geometry with **XYZ** or **JSON**. Use **Run · JSON** for all the measurements. **All starts · CSV** exports the selected grading rule for all 16 alternatives. Each row is a single start at one step size. Under the two-step rule both rows for a start carry the same combined numerator and denominator. Keep one of them when summing across starts. Blank energy fields mark launches that failed at least one brake.
- Use **Open run** for [your own simulation](../docs/brake-players.md#try-your-own-two-missing-teeth). It stays in the browser. The viewer recalculates the scores, checks them against the report and leaves your previous valid file open if the comparison fails. It cannot authenticate the source. Only the built-in example has model probabilities.

To verify the included data and test the browser from a checkout, run the following with `PYTHONPATH=src`, NumPy, Playwright and Chromium.

```sh
python scripts/workshop/gallery_brake_example.py --verify
python -m scripts.check_gallery_brake_example
```

## Compare your cuts

After saving your JSONL, open [Which cuts hold up?](cut-results.html) in a checkout or new gallery build. **This reveals the scores.** Pick the same panel and choose **My cuts** or **My openings**. Files stay in the tab. The results page has no server, and the [blind editor](two-cuts.html) has no access to the scores.

- **Which designer tends to win?** Set A and B to two players. Try self-play against supervised GPT-OSS, or the position rule against the fitted local rule. Each team averages three policies before deciding. The other menu entries let you try a single seed. The short bar counts wins, ties and losses by drawing. Choose **Panel CSV** to save both players' decisions. The file always covers the entire selected panel.
- **Where do they disagree?** Choose **Different cuts** or sort by the biggest gain on either side. On the random panel, **Same blanks** opens the other three drawings with that pair of tooth positions. Pick any of the 16 tiles to see the atoms, the rank and the successful starts. Exploring a tile leaves the two players’ recorded choices alone.
- **What went wrong?** Each column in the second grid is one opening. The dot marks the inspector’s choice. Select any column and then one of the eight starts. A cross means the gear missed at least one motion or energy requirement for that brake. The surviving five-load runs have three energy sums. Compare the best cut at this opening with the highest-scoring cut overall.
- **Recompute a score.** In **128 starts CSV**, sum `credit` and divide by 128,000,000. Each start earns zero or a fraction scaled by one million. In **Panel CSV**, divide each total by `score_divisor`. The opening credit and both losses use `opening_divisor`. The individual load flags come from the [20 fs field estimates](../docs/five-brake-design.md). They do not imply a successful direct contact trial.

The [scored file](../reports/gallery-two-cuts-scores.json) preserves all five pass masks for 8,809 distinct wheels and the three rounded sums for every start passing all five brakes. Repeated drawings reuse the corresponding measurements. The [browser check](../scripts/check_gallery_two_cuts_scores.py) compares all 1,127,552 starts to the raw archives and all 432 player matchups to the public Python scorer.

```sh
export PYTHONPATH=src
python -m scripts.workshop.gallery_two_cuts_scores --verify
python -m pytest -q tests/test_gallery_two_cuts_scores.py
python -m scripts.check_gallery_two_cuts_scores
```

### Why did the winner change?

In [Which cuts hold up?](cut-results.html) open **Do the winners change at finer steps?** on the random panel. Choose two of Self-play, Supervised, Fixed opponent and Local rule. **See switches** keeps only drawings where the lead in score reversed. The selector lets you isolate speed and torque. The grid of all 16 completions always uses the original screen.

Try Self-play against Supervised with both motors. On **drawing 4**, cuts 01 win by about 0.00708 in the screen. Cuts 00 lead by about 0.01451 with both fine tests. The table below the grid shows the two entries regardless of the tile you inspect. Choose 00 and start 85, the reverse rolling torque start at opening 10. The lowest brake setting changes from pass to fail at both finer steps. **Next changed start** cycles through every start that gained or lost a pass on the selected gear.

The [measurements](../reports/gallery-fine-cuts.json) cover only the 1,092 wheels the four teams submitted. No finer score appears for an unmeasured drawing. **480 drawings CSV** exports all submitted pairs for the chosen motor setting, including ties and the unfiltered drawings. Read wheel codes as text to preserve leading zeros. For each score divide the integer credit by the divisor in the next column. Two million units per start preserve half-millionths when taking the mean of two successful runs. The [browser checks](../scripts/check_gallery_fine_cuts.py) compare every measured pass and credit to the raw physics archive.

```sh
export PYTHONPATH=src
python -m scripts.workshop.gallery_fine_cuts --verify
python -m pytest -q tests/test_gallery_fine_cuts.py
python -m scripts.check_gallery_fine_cuts
```

### How far down the shortlist?

The [repeat panel](cut-results.html#rim-395) starts with 16 identical teeth. Each drawing leaves two blank. Across the 120 possible pairs there are 1,080 ways to change both teeth, 48 ways to change just one, and Uniform itself. These include rotations. They show what happens at these starting angles on one gear.

Try **24** above the plot. The diamond marks the best gear among the first 24 in the coarse ranking. Select **Inspect #18**, then **View gear and starts**. Now try **All**. The winner moves from 82 passes to 85. The winner of the full survey started in 395th place. A start must pass all five brakes at both 5 and 1.25 fs. The [survey](../docs/rim-survey.md#what-did-the-shortlist-miss) describes why the gear with the most passes and the one meeting the matched work criteria differ.

- The slider changes the search budget. Pick a dot or enter a rank from 1 to 1,080 and press Enter to inspect a particular wheel. The ring marks that selection. It can sit outside the shortlist. A link ending in `#rim-18` opens the 18th coarse choice. The edit grid stays at 20 fs. Pick any tile below the plot to update the comparison. For a single edit, the ranks are among the 48 single edits.
- **1,129 wheels CSV** exports every unique orientation. Strip the `w` prefix to recover the 16-digit drawing. The prefix protects leading zeros in spreadsheets. Divide `credit_20fs` by 128,000,000 and `credit_joint_twice` by 256,000,000 for mean scores. The final eight columns give microelectronvolt sums on starts shared with Uniform. At each fine step, divide uniform work by charged input for each design. Compare the two fractions on that row. A different candidate can have a different set of shared starts.
- The table uses precomputed fields at all three steps. Direct contact runs have their own [protocol](../docs/five-brake-design.md#test-motion-directly). This page includes no direct contact scores.

```sh
export PYTHONPATH=src
python -m scripts.workshop.gallery_rim_order --verify
python -m pytest -q tests/test_gallery_rim_order.py
python -m scripts.check_gallery_rim_order
```

## Replay eight moves

Open [Eight Moves](eight-moves.html) in a checkout or a recent gallery build. Start on wheel 000. **Self-play** and **Independent moves** use the very same trained designers. The first pair of cuts should match. Then follow what changes when you let the model see its own edits.

1. Use **A** and **B** to select those two players. Step through the eight pairs. The independent player always sees the initial shape with the current pair of teeth covered. Both players install their choices on the evolving gear. Neither gets to see a simulator score between turns.
2. Select a move to see the two cuts, the visible drawing and the gear at that step. Switch among A, B and Start. **Tip X** and **Tip Y** zoom in on the current teeth. The line chart shows a quick 20 fs estimate at each stage. A step can be unchanged if the player keeps the original pair.
3. Check the finish on two finer time grids. Each of 128 starting states must pass five brakes on both grids to earn any credit. Select a column to inspect an opening. The 3D gear and XYZ file show the nominal geometry at that opening before seating. Each colored tile reports the outcome of ten simulations.
4. Select a player in the table to compare it against B. The map shows all 120 paired differences. Each row starts on a different pair in each column’s schedule. A single drawing can be a win even when the average is lower.
5. **Wheel CSV** gives all nine frames for eight designers. Divide `coarse_credit` by `coarse_divisor`. The finer score is saved only for the initial and final frames. **All scores** gives 1,080 rows with the original and eight final outcomes for every starting rim. Divide `joint_credit` by `divisor`. The `mask-` prefix preserves leading zeros. The least significant bit represents start 0. A rejected wheel has `balanced=0` and zero credit.

The [export receipt](../reports/gallery-eight-moves.json) links each score to the [study](../docs/eight-moves.md). The [offline check](../scripts/check_gallery_eight_moves.py) reconstructs the questions from [the standard Python example](../examples/benchmark/eight_moves.py) and checks every frame in two renderers. In a source checkout with browser tests installed, run

```sh
export PYTHONPATH=src
python -m scripts.workshop.gallery_eight_moves --verify --result 1bab70de98041ee2fab99215cc6cc8f27f03acf5edb77424a4ac3bf3b9e51689
python -m pytest -q tests/test_gallery_eight_moves.py
python -m scripts.check_gallery_eight_moves
```

## Choose original files

From **AtomPile** open [Choose original files](../examples/data/inputs.html) in the checkout. Set free space to 2000 GB. All of v1's original files would exceed that budget, even though the 42.85 GB main edition fits easily. Choose **Small sample** to keep the four inputs of the [first local build](../docs/data.md#build-and-verify). Open any source to see individual files and its citation. Save the selection for the command line or download the credits and hashes separately. The guide works offline. [Fetching the originals](../docs/data.md#choose-original-files-by-size) needs access to the relevant upstream hosts.

## Read a launch

Choose **Ring 94** with uniform teeth and select **In motion**. Press **Play** or move the time slider. Focus the slider and press End for the final state at 672 ps. The large gear turns, but its mean speed over the second half misses the allowed range. Expand **This start fails** to compare the two integration steps. Switch to **From rest** to see what changes with the same motor and brake.

There are two [forward launches](../docs/gallery-motion.md) on each of 25 measured pairs. The slider visits stored samples of the finer run. Playback can skip frames on a slow device. Select **Reference pose** to return to the original drawing. The three untested parents have no playback controls.

## Try half a degree

[Download the gallery preview](https://github.com/NTitterton/atompile/releases/download/gallery-20261231/gallery.zip) (17.90 MB) and extract it. Open [alignment.html](alignment.html) or choose **Try half a degree** on the home page. The preview includes the original gallery. The 1.0.0 download predates the alignment study. All 448 new launches come from the [same study](../docs/angle-tolerance.md). The main page loads none of these extra samples.

1. Choose **Cut 34 · Move 42**, **Middle**, **Forward** and position **4**. The exact setting works. Try **−0.5°**. Watch the force peak, then check why the start failed even though the peak was under 8 nN.
2. Keep that error and switch to **Nominal**, **Reverse** and position **6**. The first interval passes. The next interval fails at one integration step. Select the second peak to inspect that part of the run.
3. Choose **Ring 94**, **Nominal**, **Reverse**, **+0.5°** and position **10**. Choose **Go to peak**. The force just crosses the limit.

Every numbered position has a circle for a pass or a diamond for a failure. Select a different condition to see the same instant, to the nearest stored sample. The movie follows the 1.25 fs calculation. **Get this launch** downloads the decoded time, both angles, the magnitude of the support force and the grades at both integration steps. See [how we checked the samples](../docs/gallery-alignment.md).

## Follow a single carbon

[Download the contact gallery](https://github.com/NTitterton/atompile/releases/download/gallery-contact-20261231/gallery.zip) (27.86 MB), extract the whole archive and open [deflection.html](deflection.html). This preview also includes all 448 launches. The starting view picks a force peak from Move 42 and puts Ring 94 on the same shaft. Try **Slice**, then switch between **Isolated** and **Held**. The circle marks the reference position of the follower carbon with the largest displacement. **Move 42** changes the interior and centers the slice on its own most displaced carbon. For a shared view of both gears use **Teeth** or **Pair**.

**Get atom shifts** downloads a CSV for every site in the pair. The two configurations are separate static calculations. Colors show the same displacement in each view. **Replay** opens the rigid launch at the exact pose. [How to read the comparison](../docs/gallery-deflection.md) explains the limits, missing holds, color scale and precision.

## Cut the weight

[Download the cutting gallery](https://github.com/NTitterton/atompile/releases/download/gallery-cuts-20261231/gallery.zip) (27.95 MB), extract the whole folder and open [cuts.html](cuts.html). It starts with four carbon chains removed from Move 42 by the GPT-OSS self-play choice. Try **Restore all**, then select **15** on the wheel. One path removes eight carbons and a net two hydrogens. Use **Show original** and **Rotate in 3D** to see the cuts. Switch back to **Choose cuts** and add **16**.

The [cutting experiment](../docs/gallery-cuts.md) covers 453 combinations. You can export any of the 207 balanced drawings. The December 31 download includes signed load and release measurements for the 11 nominated shapes. In a checkout or a fresh build, **Browse all 207 wheels** to inspect the [complete measurements](../docs/gallery-cuts.md#find-the-wheel-that-passed). Try [chain 2](cuts.html#cuts-2) and compare it to [chains 3, 13 and 15](cuts.html#cuts-3-13-15). **Save all tests** gives 1,656 CSV rows. No new simulations run in the browser.

## Compare four gears on the same shafts

Open [mounts.html](mounts.html) in a local checkout or [build a portable copy](#build-a-portable-copy). Try **Teeth** to zoom in on the gap, **Face** for the orange follower alone and **Pair** for both gears. The atoms show the initial pose at release. Each mark below the shaft controls represents a simulated launch from rest. Both directions share the same pose.

1. Start on **Move 42**, 80.5 Å apart at −5.75 Å. Choose **Forward 0**. All 16 launches pass at these settings. Switch to **Shims**. On the same start the second half reaches only 89.1% of target. The shaft force and clearance also miss their limits. Try **Original setting** to put the shafts 1 Å farther apart.
2. Use 81.5 Å, **0 Å** offset, **Reverse 8**. Move 42 puts 36.912 eV into the brake but exceeds the shaft limit at 10.865 nN. Ring 94 puts 36.679 eV into the brake and passes. Compare brake work with credited work in the readings below the controls.
3. Pick **Intact H16** and use its chosen placement, 78 Å apart at −5.75 Å. **Forward 8** is its only pass anywhere in this search. Try the other three gears without moving the shafts. All three fail there.

**Save XYZ** exports the full pair in ångströms, driver first. It keeps the physical coordinates even if you turned the view or zoomed in. **Save all 2,496 starts** exports the 39 placements, 16 starts and four pairs as CSV. The selected row in the comparison table follows the displayed wheel. The CSV’s `selected` column marks the [placement chosen by the search](../docs/common-drive.md#which-placements-survived-the-short-test) for each pair.

The [page data](../reports/gallery-mounts.json) stores five local shapes and 1,248 release poses. To compare every placed atom against the simulator, follow the [study setup](../docs/common-drive.md#reproduce-the-comparison), build the native kernels and run `python scripts/check_mount_poses.py`. The check also recomputes the initial contact field. The Spark reproduced all 1,248 fields exactly. Across 19,328,712 atom positions the largest difference was below 4 × 10⁻¹⁴ Å.

## Where should the carbon go?

Open [repairs.html](repairs.html) from the project folder or [build the portable site](#build-a-portable-copy). Start with **Pair 01**. Both wheels offer the same four places to restore a path of eight carbon atoms. Blue dots show the proposed repair and white rings show the 32 carbon sites removed in the five cuts. On wheel 2 choose **D**, then switch between **A** and **D**. Turn either wheel to move both views together. **Close up** centers the camera on each repair.

**Score both repairs** records your first choices for the session. Change either selection afterward to see what would have happened. Every check mark identifies a best choice, even if the estimated twist misses the 20–40 millidegree band. Scores use the worst of eight signed loads per wheel. Rounded values can hide small differences.

- Choose a designer in the table to see its choices on this pair. GPT-OSS uses the unmodified checkpoint. Supervised, fixed opponent and self-play average the action probabilities of three independently trained models from the [paired support study](../docs/paired-supports.md). The self-play challenger predicts where each repair is most vulnerable.
- Choose **Weakest** to see each wheel’s limiting diameter, or select one diameter to apply the same test to both. Green marks the loaded rim carbons. The numbers 0 through 7 are 45° sectors of the original H16 in its local frame. Both ends of the chosen diameter carry torque. The + and − labels refer to the two load directions. The twist readouts show magnitudes.
- Save **XYZ** for the S8 driver followed by the selected H16, or **JSON** for the same 14,613 sites, separate zero-based bond lists, source checksums and original edit indices. Once scored, JSON also carries the signed spring estimates, integer margins and loaded H16 sites. Camera changes have no effect on these files.

For a clear example of the difference between two strategies, try **Pair 61**. After scoring it, alternate between **Self-play** and **Ridge**. Wheel 1 keeps the same eight blue carbons while wheel 2 switches supports. We chose this example after scoring because the benefit of selecting two different sites was the largest in the set. Across all 80 pairs the average benefit of using the two best sites instead of the best shared site was much smaller.

[All 640 drawings](../reports/gallery-pairs.json) use the same stock and a shared set of hydrogen caps. The [builder](../scripts/workshop/gallery_pairs.py) checks each reconstructed wheel against fresh geometry and checks that the signed twists reproduce every grade. The [browser test](../scripts/check_repair_pairs.py) replays the controls, checks files on both renderers and hashes all exported geometries. The gallery shows **estimates** for the loaded wheels. Its atom positions show the unloaded reference pose.

Rebuild with the research environment from the project root.

```sh
python scripts/workshop/gallery_pairs.py geometry
python scripts/workshop/gallery_pairs.py verify \
    --picks eacb2974fbcc29f771734aecd6cd7a69e418060f22c4db00b8ade0ea2fd24c29 \
    --result 82b7d17c238722d136f00fac19061462735bfb06c67eee86c567bc287d4e7c99
python scripts/check_repair_pairs.py
```

## Two cuts, one bridge

[Open the split paths](splits.html) to follow a gear from its first pair of cuts. Try [the first split of 032](splits.html#032-0-1) and move the camera between **Cut A**, **Cut B** and **Fill**. One extra carbon bond permits two fewer hydrogens. Other branches remove an additional carbon or two.

- Select a starting wheel and mass change. The **Parent** and **Reference** spring estimates use different calibration measurements for the same drawing. G0 is the first split. Each later dot represents another exchange.
- Select a nomination below the drawing. Its route shows every edit that led to the submitted wheel. The [search record](../reports/gallery-splits.json) covers all 4,760 visits and 3,864 distinct descendants. The twelve searches produced 36 nominations for 17 wheels.
- Compare the two loads on diameter 2–6. Where measured, change the requested torque by five pN nm or inspect the two directions across 16 openings. The [measurement file](../reports/gallery-split-results.json) contains 232 signed loads and 64 paired starts. Untested designs keep their spring estimates.
- Compare opening 1 forward under **Can it turn?** In the third interval the parent fell to 89.919% of target at 1.25 fs. The [split wheel](../examples/assembly/split-e5fe5d9e31f1.png) reached 92.618%. Switch to 5 fs to see why both calculations give the same decision. Select a different opening, direction or step to compare late speeds and brake work on either wheel.
- Save the image, the coordinates in XYZ, or the H16 edits, original site indices, S8 and H16 atoms and bonds, and available measurements in JSON. See the [protocol](../docs/split-paths.md) for the control simulations.

To rebuild the two files from the checkout, use the [research environment](../AGENTS.md#checks).

```sh
python scripts/workshop/gallery_splits.py --verify
python scripts/workshop/gallery_split_results.py --verify \
  --forces d20a90036237cb383aa0559ba47fcca4940a27aba820813ef1e7381053373303 \
  --window 34070afee7d7a3d1b6f9ee9105c0624da11541bcf774dae33cb97d50fe81b1ed \
  --motion 5a768e13af1a00bdf08626dac6db5ca571251a9ebc299b06b4051c265f75f182
python scripts/check_gallery_splits.py
```

## How light can it go?

[Open the second split](second-split.html). Start with the single wheel selected for the motion test. Choose **Self-play** or **Spring** under **Nomination** and compare them at the same pair mass. Use the slider to see how the cuts and fills evolved. Each of the 3,395 points after the starting wheel represents a distinct physical proposal. The starting point uses the measured static angles from the first split.

- Select any score in the table to recover the route. The same drawing can earn credit for several methods.
- Inspect a finalist to see what the four models thought of all eight loads. Even drawings without a force test have forecasts if they reached the shortlist. The table shows percentages rounded for display. The JSON contains all published decimal places.
- **Inspect the motion candidate** opens the one follow-up. Use the first step of its slider to compare the same start on its parent. A passing drive must complete all three intervals from rest at both step sizes.
- Use [the 14-carbon self-play choice](second-split.html#14-league) or [visit one in the 7-carbon group](second-split.html#7-spring-1) as examples. A link ending in `-0` shows the parent on the chosen route.

The [study](../docs/second-split.md) explains where the drawings and measurements come from. Rebuild and test the page from a checkout with the reference parts installed.

```sh
python scripts/workshop/gallery_second_split.py --verify \
    --search df71cd577b0d2472dbcfa4c582c076f7e983d828c53b6a4ac98781329d3619ed \
    --votes 232754698d955ba68325d775363414ed7957c30d06cc85f72698715d26b2138d \
    --forces 0a8fc7a87b74c0c1d29ee1b1a43854056795bb0439a0df4c116973241e49576c \
    --motion 0e9c816d43eaf76d5c798225ec6b2b4852baebd2683599a057f60a49025d1662 \
    --geometry 1314ec8962a5abf6bcb8f54456d26d6ac69ae7544397002e64e2863e6f50e3db
python -m scripts.check_gallery_second_split
```

## A wheel evolves

[Open a lineage](lineages.html). The wheel starts from a Four Cuts design. See where the carbon moved, how the predicted twist changed and whether any of the selected designs passed every force test.

* **Start** gives the four cut numbers. **Search** selects either a local elastic estimate or shuffled proposals. **Follow** selects a visit by generation, position in that generation and spring margin. The star marks the best eligible finalist by margin on that branch. Two visits can have the same geometry.
* The slider traces the actual parents of this visit. It may pass through weaker intermediate wheels. The gray points are other evaluated wheels with a resolved margin. Use the endpoint list for any omitted failures. Click a dot to inspect that visit.
* Choose **Since start** to see all changed sites, **Last move** for the current exchange, or **No marks** to inspect the wheel without the overlay. A ring marks a removed carbon and a blue dot marks a restored one. **Cut** and **Fill** locate the last exchange. Each frame represents a different design at the same pose.
* The seven proposals from a start link to the tickets fixed before the signed simulation. A wheel without a force measurement is labeled as such. Use **Image** for your current camera view, **XYZ** for both parts at the reference pose, or **JSON** for the bonds, source hashes, route, spring record and any signed results.

The [study](../docs/evolving-paths.md) describes the search and grading. The [build record](../reports/gallery-lineages.json) counts 3,072 visits and 2,447 distinct descendants. Use the following commands from the project root to reproduce the gallery and verify every visit’s atom, position and bond digest in an offline browser.

```sh
python scripts/workshop/gallery_lineages.py --result 9169b8f34a7b3244c897b08571503b8e39e6d2318a1b4f49c5f8647b3e92287c --verify
python scripts/check_gallery_lineages.py
```

## Six cuts, two bridges

[Open the nominated drawings](bridges.html) and choose a pair mass. All three options are lighter than the starting pair at 122,294.479 Da. Compare how much of the mass saving survives the signed load tests.

1. Start with self-play at 121,998.151 Da. The two labeled bridge buttons take you to the added carbon chains. Open markers locate removals, including those behind the front surface.
2. Choose a row in **Eight loads**. The highlighted rim atoms carry the load on that diameter. The signs reverse the torque. Compare the full spring estimate with the atomic force test. **Low** or **High** means a twist outside the 20–40 millidegree band. **No return** means release failed. **Unclear** marks an unresolved force test.
3. Choose **Locate this pair**. Of the 28 ways to pair two edits, these two made the largest absolute correction to the sum of their separate effects on this diameter. The full eight-edit spring response can differ again.
4. Compare the ten submissions at this mass. **Best of 8** spends eight whole-wheel spring calculations to choose one drawing. Identical drawing IDs share a force test.
5. **Image** saves your view as PNG. **XYZ** saves the driver first, then the follower, using the original coordinates and angstroms. **JSON** also gives zero-based bond indices within each body, original H16 edit indices, per-load results, and the integer changes in compliance. Divide those terms by `unit_scale` for fractions of the parent twist. Camera controls and overlays do not change the coordinates.

The [protocol](../docs/two-bridges.md) specifies the torque, return checks and primary comparison. The [gallery receipt](../reports/gallery-bridges.json) pins the inputs. To open a particular wheel, add a fragment such as `#b24-1407924` to the local URL. This opens the first matching method in the menu.

```sh
python scripts/workshop/gallery_bridges.py --verify \
    --result 4279db8db97d988b841d11f7635eb017de455f2ad422062225572a3b1c70d36b
python scripts/check_gallery_bridges.py
```

## Follow one tooth after release

Open [returns.html](returns.html) from the checkout or a [new build](#build-a-portable-copy). Choose **Patch** and switch from **Before** to **Loaded** to **Released**. The same 169 atoms stay in view. The colors measure distance from each atom’s own starting point. The viewer draws the displacement at its measured scale.

1. Try **2–6 +** in two steps, then in five steps. In each case 86 atoms remain at least 0.05 Å from their starting positions. Switch to **3–7 +** in two steps to find the same patch.
2. Select **Hydrogen 6046** and expand **Follow the bonds**. Select its only neighbor, **C3465**. Read the distance to **C3463**. That bond grew by 0.03274 Å. Rotate the view to see atoms behind the selected one. Use the **Site** field to find any atom by index.
3. Keep the camera and choose **2–6 −**. After release even the largest shift is below 0.000001 Å. Each path starts with the same wheel. All five tests exceed the twist limit at full load, including the two that return.

**Get positions and forces** downloads the displayed state of the entire follower. The CSV includes local zero-based indices, elements, coordinates, bare AIREBO forces, changes from the starting state, bond neighbors and the source state digest. A control’s starting array is identical to the other starting arrays. The 11 different states are the shared reference, five loaded shapes and five releases. [Read the test and its limits](../docs/load-steps.md#did-three-releases-reach-one-shape) or [decode the arrays in Python](../docs/load-steps.md#read-one-displacement).

## Which drawings are included?

| Study | Pairs | What to compare |
| --- | ---: | --- |
| [Service Loads](../docs/service-loads.md) | 12 | Five mass budgets, regular and free openings, two calibration controls and three torque settings |
| [Crossed Gears](../docs/crossed-gears.md) | 6 | Three bodies with identical or individually varied tooth cuts, at 1,070 pN nm |
| [Trim Service](../docs/trim-service.md) | 3 | Compare Cut 33 to the earlier candidates Mean 30 and Weakest 31. All three are lighter than Free 92. |
| [Exchange Drive](../docs/exchange-drive.md) | 4 | Compare Cut 34 to three exchanges of the same mass, including two that fill exactly the same sites. |
| [Bounded Chains](../docs/bounded-chains.md) | 3 | The first eligible spiral, vault and fork. These are unedited parents for the model’s exchange decisions. No static compliance scores are assigned here. |

**Free 92** names an original budget. The indexed and uniform tooth versions weigh 416.608 Da more than their profile 963 parent. The solid reference also has trimmed teeth. It weighs 136,335.168 Da. The absolute mass includes both rotors and all hydrogens. The push and release tests use the large rotor alone.

The 392 signed tests include the 336 [earlier](../reports/service-loads.json) and [crossed](../reports/crossed-loads.json) results plus 56 from the [trim](../reports/trim-loads.json) and [exchange](../reports/trim-exchange.json) studies. A loaded position by itself is insufficient. The test needs a valid unloaded reference too. There are 30 invalid comparisons, including 23 where the solver resolved the loaded state but lacked a valid reference. These never contribute a passing case. See [the motion protocol](../docs/gallery-motion.md) for how the same drawings are tested in a separate rigid simulation.

## What is in a download?

The viewer stores shared atom coordinates at the original 64-bit precision. Zero-based bond indices address the XYZ rows in order, first the S8 driver and then the H16 follower. Atom types and adjacency come from the measured drawings. They do not specify bond orders. The original driver contains 864 carbon sites with three neighbours and all the other carbons have four. The follower includes hydrogen caps after editing. Each follower carbon has four neighbours.

The common pose uses a driver angle of zero, a follower angle of π + 5.5 × 2π / 16, a shaft separation of 81.5 Å and an axial displacement of −5.75 Å. This makes visual comparisons possible with a shared camera. Use the coordinates as a drawing. They do not include velocities, force labels or relaxation. For analysis, consult the source and conditions in `machine.json`. On the 25 measured designs its `rigid_motion` field includes both sampled launches, even when the viewer shows just one. Angles are signed changes from the XYZ pose.

The three edited versions of Cut 34 have an additional `edit` object. For a restored site, add `driver_atoms` to its `index` to find the zero-based atom row in the downloaded pair. Skip the two header lines of the XYZ file. For a removed site, use the same rule on the unedited Cut 34 file. The `carbon` value instead identifies the site before any interior cuts.

## Build a portable copy

From the project root, use Python 3.11 or later. The builder uses the standard library and will not overwrite a file. Extract the ZIP and open `index.html`. Keep the remaining files beside it.

```sh
python scripts/build_gallery.py gallery.zip
python scripts/build_gallery.py gallery.zip --verify
```

For the cutting gallery, the [published checksum](https://github.com/NTitterton/atompile/releases/download/gallery-cuts-20261231/SHA256SUMS) is `df6ce26ef4667e5155ea1d9411c2d42070a80fcab63fbea0f3c2a9b26f71b440`. Use [this checkout](https://github.com/NTitterton/atompile/tree/69df5c0ca736e17e3ddff3d4fa3f40dcf9c78af4) with `--revision 69df5c0ca736e17e3ddff3d4fa3f40dcf9c78af4` in both commands to reproduce it. The newest download also has both earlier experiments.

For the contact gallery, compare the ZIP to its [published checksum](https://github.com/NTitterton/atompile/releases/download/gallery-contact-20261231/SHA256SUMS). The SHA-256 is `f7258ddcb2f40152ea9d09294ac2a04c5632d9dc6beafaee588df547dec1f4ba`. For a byte comparison use [the release checkout](https://github.com/NTitterton/atompile/tree/8267512c3e28b58549afd160921c0472a5fdaa3e) and pass `--revision 8267512c3e28b58549afd160921c0472a5fdaa3e` to both commands.

To verify the original alignment preview, use the [published checksum](https://github.com/NTitterton/atompile/releases/download/gallery-20261231/SHA256SUMS). To reproduce it from source, use the [exact checkout](https://github.com/NTitterton/atompile/tree/3e62e47c40ef517032b363c55b2df6c59d341eb4) and pass `--revision 3e62e47c40ef517032b363c55b2df6c59d341eb4` to both commands.

The [packager](../scripts/build_gallery.py) includes the main gallery, One more start, Under load, Two Cuts, the alignment, displacement, chain, release, shaft, repair, two-bridge, carbon lineage and split path comparisons, 24 local examples, data, renderer, reader and notices. It rewrites links to research documents to point to GitHub. Set `--revision` to a version tag or a full public commit ID for a fixed release. For local development, install Playwright with Chromium in a separate environment and run `python scripts/check_gallery.py`, `python scripts/check_alignment.py`, `python scripts/check_deflection.py`, `python scripts/check_cut_gallery.py`, `python scripts/check_returns.py` and `python scripts/check_mounts.py`. Run `python scripts/check_repair_pairs.py` to check the eight-carbon menus. For the Two Bridges nominees run `python scripts/check_gallery_bridges.py`. Each check uses an offline browser and a temporary copy of the ZIP. It exercises the 3D view and the canvas fallback and compares downloaded coordinates and edges with the original binary arrays.

## Rebuild the drawings

Use the [reference CAD and build environment](../AGENTS.md#checks), including the measured starting records in this checkout. Rebuilding [the geometry](../scripts/workshop/gallery.py) checks the recorded masses, fixed placements, original rosters, signed tests and candidate inventory. It does not run a new molecular dynamics calculation.

```sh
python scripts/workshop/gallery.py --check
python scripts/workshop/gallery_repairs.py validate
python scripts/gallery_returns.py verify
python scripts/gallery_mounts.py verify
python -m pytest -q tests/test_gallery.py tests/test_build_gallery.py \
    tests/test_gallery_sweep.py tests/test_gallery_two_cuts.py tests/test_gallery_two_cuts_scores.py tests/test_gallery_eight_moves.py tests/test_gallery_motion.py tests/test_gallery_repairs.py tests/test_gallery_alignment.py tests/test_gallery_deflection.py tests/test_gallery_cuts.py \
    tests/test_gallery_returns.py tests/test_gallery_mounts.py tests/test_gallery_pairs.py tests/test_gallery_bridges.py tests/test_gallery_lineages.py tests/test_gallery_splits.py
```

The drawings derive from [Diamond Machine Parts](https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3) by Tom Moore. Retain the [MIT notice](../third_party/Diamond_Machine_Parts.LICENSE). New measurements and annotations © 2026 Nick Titterton, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Code under [MIT](../LICENSE). Keep the [source terms](../NOTICE.md) with any copy.

## Inspect a shaft tolerance

Open [Split Paths](splits.html) at the winning wheel, then find **Which starts survive?** Each numbered cell compares the same start on its parent and on the split wheel across three shaft spacings. Choose the two original steps, the two finer steps, all three, or a single step. Choose a numbered cell to see the late speed, support force, closest contact or brake work in every interval. Full torque is an earlier control at two steps. The CSV contains one row per interval. The start verdict and mean credited work repeat on those rows. Count them once per launch.

## Which teeth matter?

Open [Six Teeth](six-teeth.html) in the checkout. The first wheel is the self-play finalist from [Eight Moves](eight-moves.html). Six of the 16 tip pairs differ from the repeating wheel.

1. Turn off one site. **X** marks the last site you selected. **Y** marks the next site in the list. The camera looks inward at either tip. Switch between your wheel and the finalist without changing the opening. **Uniform** restores all six teeth to cut 0.
2. Check the pattern of wins and losses. Each of the 16 columns is an opening. Read down the column in this order. First use a speed motor, then a torque motor. For each motor try rolling forward, rolling backward, starting forward from rest and starting in reverse from rest. Blue marks a pass by both wheels. Green adds a start, red loses one and gray means both failed.
3. Choose an opening and select **Inspect**. Compare the ten underlying launches. A failed launch at either time step costs all credit for that start.
4. Compare the average value of the edits across all 720 orders. Select a site to see its impact when added first or last. Choose an order and select a row to inspect the wheel at that point.

Try the other three finalists. They have two changes each, so there are only two orders to compare. The four families together use [69 distinct wheels](../docs/restore-symmetry.md). Views and exports show atomic coordinates before seating. The selected opening sets the starting angle. Turning the camera leaves the exports alone.

**All wheels** exports one row for each of the 76 family memberships. **Starts CSV** records the two wheels, both steps and all five pass bits. Blank energies indicate that the five loads did not all pass at that step. **Orders CSV** gives every transition in the selected family. A `rim-` prefix keeps the leading zeros in spreadsheets. Divide summed joint credit by 256,000,000 for the score.

To rebuild, pass the SHA-256 of [the report](../reports/restore-symmetry.json) to `python -m scripts.workshop.gallery_six_teeth --verify --result "$SHA"` with the package installed. Run `python -m scripts.check_gallery_six_teeth` with Playwright and Chromium available to test the gallery archive with both renderers.

## Search the lab

Open **Guide** at the top of the [main gallery](index.html) or open [explore.html](explore.html) directly. In a checkout or a new gallery build, it links to 88 other pages across eight topics. Type a few words or select a topic. On a small screen the list of topics becomes a menu. Enter focuses the first result. Press Enter again to open it. To save a search, bookmark the filtered page. The words and topic stay in its URL fragment.

- Try [bevel gears](explore.html#topic=drives&q=bevel) to see how power turns a corner, including the effect of flexible shafts.
- Try [a bearing](explore.html#q=bearing) or [a reducer](explore.html#q=reducer) to see other machine types.
- Search for [self-play](explore.html#q=self-play) to follow the training games. Or go straight to [Six Teeth](six-teeth.html) and remove a cut from a model’s design.

The three portraits show the carbon atoms and bonds of the Spring ring, Free 92 and Fork followers in their stored reference poses. They use the same coordinates as the gallery. Select a portrait to open the complete machine, including the hydrogen atoms. The links also work without scripts. The filters and interactive machines need JavaScript.

The [build script](../scripts/build_gallery.py) includes all 70 HTML examples from the research checkout. It checks all local dependencies and rewrites paths for the ZIP. The [browser test](../scripts/check_gallery_explore.py) exercises the search, topic changes, saved filters, keyboard access, page history and all three 3D links in an extracted copy.

```sh
python -m scripts.check_gallery_explore
```

Run this check from the root of the research checkout with Playwright and Chromium available.
