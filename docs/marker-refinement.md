# Does the lead survive a smaller step?

[Separate Cuts](separate-cuts.md#does-separating-the-answers-help) measured an advantage of 0.002263 mean work credit over ordinary attention on shuffled options. We noticed the lead on the 20 fs screen. We chose to investigate **these same drawings** because of that result. The original questions were held out of training. Regrading them checks sensitivity to the simulation. A fresh estimate of generalization would require another test set.

## Freeze the physical answers

The [protocol](../configs/marker-refinement.json) keeps every physical answer for all six submissions. The first two define the primary comparison.

| Submission | What the designer saw at test time |
| --- | --- |
| Separate | Shuffled options with independent attention, after self-play |
| Ordinary | The same shuffle with ordinary attention, after the same self-play schedule |
| Fixed | Separate attention, trained against a frozen opponent |
| Supervised | The separate model before playing the game |
| Reversed | The first designer again with each whole option moved to its mirror position |
| Local | The same rule fitted to neighboring tooth triples |

Both neural training groups saw the same shuffled practice drawings. Use all 480 test questions in their original order. Look up duplicates by the full oriented 16-cut drawing. Measure each distinct wheel once in each traversal. Include the repeating wheel as a separate control, never in the score. Prior to the fine runs, recover the inputs and the original 20 fs scores from the registered decisions and launch records.

## Compare work on the same starts

Use the full indexed contact field, 128 starts and five brakes from 650 through 1,200 pN nm. Each start must pass all five brakes at **both 5 and 1.25 fs** to earn any credit. Give a common pass the average of its two work credits. Keep half units until after averaging. Divide by all 128 starts. Repeat in reverse traversal order on the same Spark and require identical physical records.

Subtract Ordinary from Separate for each drawing and average the 480 differences. Use 20,000 paired resamples with NumPy default_rng and seed 270102811. For each draw, take four drawings with replacement within each of the 120 site pairs in order. Keep the scores of all six methods together. Report sorted ranks 500 and 19,501, counting from one. A lead survives if both the mean and the lower endpoint are positive.

Report work on common starts separately from gains and losses of starts. Also check which of the original head-to-head decisions change direction. Keep all secondary contrasts descriptive. Two smaller steps can expose a sensitivity to the integrator. They still use the same rigid contact approximation.
