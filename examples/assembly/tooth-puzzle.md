# Which two cuts can work together?

A gear must run at every setting in the table. The sixteen teeth are numbered 0 through 15 around a circle. Each starts with cut 0. You may make one or two changes to cuts 1, 2 or 3. The gear keeps its mass.

For two changes use different teeth at least four steps apart by the shorter route around the rim. Teeth 15 and 0 are one step apart. At this separation no angular contact window contains both edits. Their changes in squared torque error add **within each setting**.

Each column is a setting. The first row gives the margin below the unmodified gear's worst cost. Each other row is a change in cost from a single edit. Subtract each selected row from the margin row. A negative cost change therefore helps.

**Find a drawing with at least 2 units of margin in every column.** Answer with the sixteen cut digits in tooth order and the smallest remaining margin. Use the displayed integers. One unit is one (pN nm)².

```text
Tooth  Cut       A       B       C       D       E
Margin         495     699       0     818    2445
    0    1      56      60      39      34      55
    0    2     368     308     294     474     379
    0    3     264     827    -543   -2957    -241
    1    1      74      85      48      28      45
    1    2     314     288     342     292     261
    1    3     729     802     610      41     574
    2    1      52      61      37      53      31
    2    2     236     223     266     272     207
    2    3     646     498     703     466     275
    3    1      43      48      57      54      26
    3    2     192     167     207     214     204
    3    3     502     480     802     962     388
    4    1      30      31      59      38      12
    4    2     162     130     169     148     165
    4    3     794     761    1359    1172    1713
    5    1      27      28      61      48      18
    5    2     268     199     171     207     291
    5    3     -90     160    1265    1499    -244
    6    1      29      35      44      35      19
    6    2     391     320     183     307     343
    6    3   -1753    -941    2171     -61     400
    7    1       9      20      29      16      17
    7    2     212     268     250     238     241
    7    3    -781    -844     580    1848    -384
    8    1      25      22      23      24      28
    8    2     251     181     309     501     293
    8    3    1417    1273    1056    1335    2121
    9    1      40      40      22      12      25
    9    2     372     272     427     347     364
    9    3    -755     195   -1206    4664   -1878
   10    1      26      35      20      30      15
   10    2     341     312     488     511     377
   10    3    -796    -281    7935    4639    4768
   11    1      12      21      35      32       9
   11    2     238     282     472     485     351
   11    3     584     137   -1721   -2134    2993
   12    1      13      17      30      14       7
   12    2     341     315     333     247     409
   12    3     857     257    -804    -171    4234
   13    1      16      20      31      16      15
   13    2     495     438     208     190     717
   13    3     459    -250     128    -181    1728
   14    1      17      27      24      19      18
   14    2     555     603     162     278     692
   14    3   -2131   -3367    -233    4083    -773
   15    1      13      15      20      21      21
   15    2     265     293     148     385     362
   15    3     -98    -494     391    -363   -1670
```
