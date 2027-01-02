# Which wheels did the shortlist miss?

The first [two-cut screen](five-brake-design.md#does-the-leader-stay-ahead) promoted the 24 highest-ranked double changes out of 1,080. The leader at 20 fs dropped from 91 to 74 joint passes under the two finer settings. The 18th drawing became the engineering entry, with 82. Would a wheel outside those 24 have scored higher?

This is a follow-up prompted by the reversal. **The original entries and their scores stay fixed.** The full survey spends more simulations. We already knew the coarse results and 26 fine measurements when we wrote the [plan](../configs/rim-survey.json). The original direct runs were under way. We will use the field data alone to choose any new entries.

## Count all orientations

There are 48 single changes and 1,080 double changes. Add the unchanged Uniform gear for 1,129 wheels. Only 73 distinct patterns remain up to rotation. Keep the orientation because we use a fixed set of starting angles. This is a search near one drawing. For generalization use the [480 random questions](fine-cuts.md).

Reuse the 26 wheels measured in the earlier fine simulation. Repeat Uniform as a check. Measure the remaining 1,103 wheels at both 5 and 1.25 fs on the same fine fields. Run the full calculation twice on the Spark, reversing the order of the wheels, step limits and launches. Each traversal including the control consists of 1,413,120 integrations. Require every pass mask, energy sum and trajectory digest to agree.

For each wheel, count starts that pass all five brakes at both fine settings. Keep all 128 starts in the denominator. Break ties first by the sum of the two [credit totals](five-brake-design.md) restricted to those same starts, then by smaller drawing code. The primary question is whether a double change outside the earlier shortlist can **exceed 82 joint starts**. A new winner on a tie has a separate interpretation.

## Two nominations before direct testing

- **Full search** uses the same order on all 1,080 double changes as the earlier search used on 24. Record what each smaller coarse shortlist would have found. Also report the single changes separately.
- **Matched work** allows either one or two changes. Beat Uniform on both separate counts and on the joint count. For each time step, sum work at uniform speed over the joint starts shared with Uniform and divide by the corresponding sum of charged input. Require at least one shared start and improve that ratio on both grids. Compare the stored integer energy sums by cross multiplication. Among eligible wheels, first minimize the number of Uniform’s joint starts lost. Then follow the joint count and tie rules above. Keep this nomination empty if there is no such wheel.

Freeze these nominations before scoring with direct contact. Reuse original results for any earlier finalist. Each other distinct entry faces all 1,280 [direct launches](five-brake-design.md#test-motion-directly) twice, with the same tests on the unrounded work and the starts shared with the original gear. Report each nomination separately. Even agreement at both settings leaves questions about smaller steps, deformation, temperature and sustained operation.
