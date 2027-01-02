# Is there a working repair outside the shortlist?

One of the [six exchanges we tested](two-atoms.md#did-a-two-carbon-repair-work) missed a 40 millidegree limit by 0.03235 millidegrees. All six failed the positive load on the diameter across contacts 2 and 6. The spring estimates, which helped select them, have errors large enough to change a close decision.

There are **206 other exchanges** we already know how to build and whose spring estimates we know. We can answer a more precise question by checking them all. Did the shortlists leave behind any wheel that bends and recovers as specified on *every* load?

## Freeze the remaining drawings

[The follow-up](../configs/remaining-exchanges.json) keeps the model votes and official scores from Two Atoms. We know the result on all 31 direct restorations and the six earlier exchanges. None can earn credit in the new test. All 212 exchanges use the same starting wheel, fixed exterior and pair mass limit of 121,900 Da. They move a chain inside the gear and restore a longer one somewhere else.

| Net carbons added | Pair mass (Da) | Original trials | New drawings |
| ---: | ---: | ---: | ---: |
| 1 | 121,874.009 | 2 | 39 |
| 2 | 121,886.020 | 2 | 121 |
| 3 | 121,898.031 | 2 | 46 |

Test the same eight signed loads at 1,070 pN nm. Each signed twist must be between 20 and 40 millidegrees, inclusive. Check the return after each load. We will count successes even at the lowest spring rank and failures even if the first load already rules out that wheel. This gives complete labels for later analysis of how to order the tests.

## Two controls and one possible motor run

Also rerun `refill-5a9399720afc`, which passed seven loads, and `refill-f7e359f0eb71`, which failed to return on one. Check every observation against the earlier trials. In all there are 208 drawings with 17 states each. Repeat all 3,536 state visits in the reverse scheduling order and check exact agreement. A second pass on the same Spark checks repeatability.

A new eight-pass wheel earns consideration for one motor trial. Prefer the lightest pair, then the largest minimum twist margin, then the carbon hash. Compare the winner and [the original reference](split-paths.md#the-repaired-start) on the same 32 starts at both 5 and 1.25 fs. No candidate gets a second attempt. If none passes all eight static tests, stop there.

The population consists of the accepted exchanges on one parent. This comparison cannot rule out other ways to move atoms, another interior or a different starting wheel.
