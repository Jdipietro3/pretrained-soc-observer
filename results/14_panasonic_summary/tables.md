
### Corrupted inputs, RMSE after 20 minutes, all three starts (%); n_files -1 means no real training files

```
method   abl_gru_encoder  abl_linear  abl_no_encoder  abl_open_loop     cc    ekf  ekf_2rc  ekf_2rc_pool  ekf_pool  ekf_tsched  ekf_tsched_pool  ekf_v2  ekf_v2_pool   fnn  fnn_v2  pretrained  pretrained_bb1  pretrained_bb2  pretrained_c1000  pretrained_c10000  pretrained_c500  pretrained_c5000  pretrained_centered  pretrained_gru_head  pretrained_gru_head_lr1e4  pretrained_head  pretrained_large  pretrained_large_s1  pretrained_large_s2  pretrained_long  pretrained_multichem  pretrained_multichem_no_nca  pretrained_small_tf  pretrained_small_tf_lr1e4  scratch  scratch_gru_head  scratch_long  scratch_small  zero_shot  zero_shot_bb1  zero_shot_bb2  zero_shot_c1000  zero_shot_c10000  zero_shot_c500  zero_shot_c5000  zero_shot_centered  zero_shot_fixed  zero_shot_gru_head  zero_shot_large  zero_shot_large_s1  zero_shot_large_s2  zero_shot_multichem  zero_shot_multichem_no_nca  zero_shot_small_tf
n_files                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 
-1                   NaN         NaN             NaN            NaN  13.71    NaN      NaN          3.01       6.0         NaN              3.7     NaN         5.17   NaN     NaN         NaN             NaN             NaN               NaN                NaN              NaN               NaN                  NaN                  NaN                        NaN              NaN               NaN                  NaN                  NaN              NaN                   NaN                          NaN                  NaN                        NaN      NaN               NaN           NaN            NaN      13.36          10.96          11.75            10.57              9.66            11.2             9.65                8.35            16.18                9.03            11.04               11.18               10.58                 9.79                        12.6               10.35
 1                   NaN         NaN             NaN            NaN    NaN  15.25     6.27           NaN       NaN        8.25              NaN   10.81          NaN  9.31   11.27        9.21            7.36            7.61              6.95               6.88             7.16              7.08                 5.69                 3.68                       3.65             7.61              7.66                 7.27                 6.69              NaN                  6.54                         7.24                 5.09                       4.45    14.30             11.47           NaN          11.74        NaN            NaN            NaN              NaN               NaN             NaN              NaN                 NaN              NaN                 NaN              NaN                 NaN                 NaN                  NaN                         NaN                 NaN
 2                   NaN         NaN             NaN            NaN    NaN   7.17     3.82           NaN       NaN        4.64              NaN    5.85          NaN  8.43    9.05        5.47            4.66            4.20              3.60               3.69             4.21              3.78                 3.40                 3.77                       4.46             4.62              3.86                 3.67                 3.44              NaN                  4.51                         4.70                 4.32                       4.59     8.41              8.37           NaN           7.08        NaN            NaN            NaN              NaN               NaN             NaN              NaN                 NaN              NaN                 NaN              NaN                 NaN                 NaN                  NaN                         NaN                 NaN
 4                   NaN         NaN             NaN            NaN    NaN   6.31     3.10           NaN       NaN        4.76              NaN    4.99          NaN  3.89    4.48        3.78            3.34            3.23              2.74               2.89             3.09              3.01                 2.60                 2.98                       3.39             3.63              2.88                 2.69                 2.58              NaN                  2.83                         2.66                 3.23                       3.68     4.81              3.79           NaN           5.00        NaN            NaN            NaN              NaN               NaN             NaN              NaN                 NaN              NaN                 NaN              NaN                 NaN                 NaN                  NaN                         NaN                 NaN
 8                  2.87        8.66            2.34           2.30    NaN   6.81     3.88           NaN       NaN        4.06              NaN    6.06          NaN  3.86    4.08        2.56            2.45            2.71              2.02               2.10             2.27              2.11                 1.95                 2.98                       3.56             3.22              2.01                 1.92                 1.94              NaN                  2.63                         2.63                 3.09                       3.47     3.40              2.38           NaN           3.38        NaN            NaN            NaN              NaN               NaN             NaN              NaN                 NaN              NaN                 NaN              NaN                 NaN                 NaN                  NaN                         NaN                 NaN
 33                 1.64        7.77            1.90           1.24    NaN    NaN      NaN           NaN       NaN         NaN              NaN     NaN          NaN  2.23    2.24        1.86             NaN             NaN               NaN                NaN              NaN               NaN                  NaN                  NaN                        NaN              NaN               NaN                  NaN                  NaN             1.89                   NaN                          NaN                  NaN                        NaN     1.67               NaN          1.77           2.05        NaN            NaN            NaN              NaN               NaN             NaN              NaN                 NaN              NaN                 NaN              NaN                 NaN                 NaN                  NaN                         NaN                 NaN
```

### Same, temperature-balanced (each test temperature weighted equally)

```
method   abl_gru_encoder  abl_linear  abl_no_encoder  abl_open_loop     cc    ekf  ekf_2rc  ekf_2rc_pool  ekf_pool  ekf_tsched  ekf_tsched_pool  ekf_v2  ekf_v2_pool    fnn  fnn_v2  pretrained  pretrained_bb1  pretrained_bb2  pretrained_c1000  pretrained_c10000  pretrained_c500  pretrained_c5000  pretrained_centered  pretrained_gru_head  pretrained_gru_head_lr1e4  pretrained_head  pretrained_large  pretrained_large_s1  pretrained_large_s2  pretrained_long  pretrained_multichem  pretrained_multichem_no_nca  pretrained_small_tf  pretrained_small_tf_lr1e4  scratch  scratch_gru_head  scratch_long  scratch_small  zero_shot  zero_shot_bb1  zero_shot_bb2  zero_shot_c1000  zero_shot_c10000  zero_shot_c500  zero_shot_c5000  zero_shot_centered  zero_shot_fixed  zero_shot_gru_head  zero_shot_large  zero_shot_large_s1  zero_shot_large_s2  zero_shot_multichem  zero_shot_multichem_no_nca  zero_shot_small_tf
n_files                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  
-1                   NaN         NaN             NaN            NaN  13.65    NaN      NaN          3.45      9.11         NaN             3.97     NaN          6.0    NaN     NaN         NaN             NaN             NaN               NaN                NaN              NaN               NaN                  NaN                  NaN                        NaN              NaN               NaN                  NaN                  NaN              NaN                   NaN                          NaN                  NaN                        NaN      NaN               NaN           NaN            NaN      16.51          13.03          14.77            11.68             10.77           13.36            11.29                7.54            19.02               10.39            13.09                13.5               10.73                10.34                       13.65               11.52
 1                   NaN         NaN             NaN            NaN    NaN  24.60     6.47           NaN       NaN        9.65              NaN   13.23          NaN  11.72   13.61       11.12            8.87            9.35              7.76               7.81             8.30              8.39                 5.50                 4.58                       4.88            10.38              8.94                 8.92                 7.06              NaN                  7.29                         7.85                 5.79                       5.39    16.17             12.50           NaN          13.59        NaN            NaN            NaN              NaN               NaN             NaN              NaN                 NaN              NaN                 NaN              NaN                 NaN                 NaN                  NaN                         NaN                 NaN
 2                   NaN         NaN             NaN            NaN    NaN  11.67     4.37           NaN       NaN        5.50              NaN    6.93          NaN   8.41    9.09        5.67            4.79            5.31              3.49               3.84             4.06              4.05                 2.79                 3.41                       3.97             5.14              4.07                 4.12                 3.63              NaN                  4.67                         4.75                 4.21                       4.50     7.85              7.24           NaN           7.47        NaN            NaN            NaN              NaN               NaN             NaN              NaN                 NaN              NaN                 NaN              NaN                 NaN                 NaN                  NaN                         NaN                 NaN
 4                   NaN         NaN             NaN            NaN    NaN  10.24     3.20           NaN       NaN        5.90              NaN    5.68          NaN   3.24    3.64        4.68            3.85            4.12              2.98               3.18             3.17              3.36                 2.10                 3.14                       3.54             4.61              3.17                 3.00                 2.76              NaN                  3.14                         2.65                 3.92                       4.27     5.04              3.59           NaN           4.80        NaN            NaN            NaN              NaN               NaN             NaN              NaN                 NaN              NaN                 NaN              NaN                 NaN                 NaN                  NaN                         NaN                 NaN
 8                  2.54        8.62            2.03           1.80    NaN  10.83     4.66           NaN       NaN        4.59              NaN    7.23          NaN   3.71    4.03        2.69            2.40            3.15              2.02               2.22             1.97              2.12                 1.49                 2.76                       3.14             3.56              1.85                 1.88                 1.97              NaN                  2.84                         2.75                 3.29                       3.56     2.72              2.35           NaN           3.31        NaN            NaN            NaN              NaN               NaN             NaN              NaN                 NaN              NaN                 NaN              NaN                 NaN                 NaN                  NaN                         NaN                 NaN
 33                 1.56        7.75            2.03           1.15    NaN    NaN      NaN           NaN       NaN         NaN              NaN     NaN          NaN   2.26    2.05        2.02             NaN             NaN               NaN                NaN              NaN               NaN                  NaN                  NaN                        NaN              NaN               NaN                  NaN                  NaN             1.91                   NaN                          NaN                  NaN                        NaN     1.43               NaN          1.61           1.95        NaN            NaN            NaN              NaN               NaN             NaN              NaN                 NaN              NaN                 NaN              NaN                 NaN                 NaN                  NaN                         NaN                 NaN
```

### Same, 95% intervals

```
method  abl_gru_encoder     abl_linear abl_no_encoder abl_open_loop              cc            ekf       ekf_2rc  ekf_2rc_pool      ekf_pool     ekf_tsched ekf_tsched_pool         ekf_v2   ekf_v2_pool            fnn        fnn_v2    pretrained pretrained_bb1 pretrained_bb2 pretrained_c1000 pretrained_c10000 pretrained_c500 pretrained_c5000 pretrained_centered pretrained_gru_head pretrained_gru_head_lr1e4 pretrained_head pretrained_large pretrained_large_s1 pretrained_large_s2 pretrained_long pretrained_multichem pretrained_multichem_no_nca pretrained_small_tf pretrained_small_tf_lr1e4        scratch scratch_gru_head  scratch_long  scratch_small       zero_shot  zero_shot_bb1 zero_shot_bb2 zero_shot_c1000 zero_shot_c10000 zero_shot_c500 zero_shot_c5000 zero_shot_centered zero_shot_fixed zero_shot_gru_head zero_shot_large zero_shot_large_s1 zero_shot_large_s2 zero_shot_multichem zero_shot_multichem_no_nca zero_shot_small_tf
n_files                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                
-1                  NaN            NaN            NaN           NaN  13.58 to 13.85            NaN           NaN  1.84 to 4.38  3.28 to 9.26            NaN    2.62 to 4.92            NaN  3.77 to 6.64            NaN           NaN           NaN            NaN            NaN              NaN               NaN             NaN              NaN                 NaN                 NaN                       NaN             NaN              NaN                 NaN                 NaN             NaN                  NaN                         NaN                 NaN                       NaN            NaN              NaN           NaN            NaN  10.11 to 17.58  8.76 to 14.06  9.0 to 15.76   8.63 to 12.92    7.81 to 11.97  8.94 to 14.03   7.58 to 12.39       7.46 to 9.28  13.44 to 19.62      7.31 to 10.94    8.38 to 14.5      9.07 to 14.04      9.55 to 11.69       8.49 to 11.21             10.84 to 14.62      8.74 to 12.54
 1                  NaN            NaN            NaN           NaN             NaN  6.93 to 27.32  4.14 to 9.12           NaN           NaN  5.34 to 12.12             NaN  5.67 to 17.35           NaN  6.54 to 12.44  8.93 to 13.7  6.4 to 13.35   5.3 to 10.58  5.15 to 11.22     5.13 to 9.68      4.97 to 9.72   5.18 to 10.12    5.03 to 10.16        4.35 to 7.45        2.61 to 4.96              2.54 to 4.94    5.35 to 11.2    5.24 to 10.98       5.07 to 10.74         4.56 to 9.5             NaN         4.45 to 9.27               4.52 to 10.46        3.64 to 7.21              3.16 to 6.06  9.58 to 21.66    8.71 to 15.66           NaN  8.69 to 15.93             NaN            NaN           NaN             NaN              NaN            NaN             NaN                NaN             NaN                NaN             NaN                NaN                NaN                 NaN                        NaN                NaN
 2                  NaN            NaN            NaN           NaN             NaN  3.42 to 13.14  2.65 to 5.18           NaN           NaN   3.49 to 6.26             NaN   3.69 to 8.97           NaN  5.28 to 11.74  5.9 to 12.26  3.59 to 7.54   3.09 to 6.32   2.95 to 6.08     2.58 to 4.56      2.69 to 4.92    2.83 to 5.85     2.75 to 5.08        2.46 to 4.33        2.34 to 5.52              2.84 to 6.72    2.76 to 6.55      2.8 to 5.32        2.47 to 4.93        2.42 to 4.72             NaN         3.26 to 5.74                3.14 to 6.42        3.07 to 5.88              3.46 to 6.01  4.88 to 12.15    4.71 to 12.78           NaN   4.86 to 9.77             NaN            NaN           NaN             NaN              NaN            NaN             NaN                NaN             NaN                NaN             NaN                NaN                NaN                 NaN                        NaN                NaN
 4                  NaN            NaN            NaN           NaN             NaN  3.07 to 11.85  2.08 to 4.43           NaN           NaN   3.39 to 6.71             NaN    3.7 to 6.35           NaN     2.8 to 5.1  3.33 to 5.65  2.43 to 5.87   2.36 to 4.76   2.16 to 4.85      1.87 to 3.9      1.97 to 4.16    2.16 to 4.31     2.07 to 4.34        1.82 to 3.55        2.08 to 3.99               2.4 to 4.51    2.38 to 5.46     1.86 to 4.24          1.7 to 4.1         1.9 to 3.43             NaN         1.98 to 3.91                1.96 to 3.54        2.23 to 4.55              2.68 to 4.98   3.41 to 6.41     2.66 to 5.09           NaN   3.86 to 6.53             NaN            NaN           NaN             NaN              NaN            NaN             NaN                NaN             NaN                NaN             NaN                NaN                NaN                 NaN                        NaN                NaN
 8          1.74 to 4.2  6.71 to 10.41   1.45 to 3.38  1.54 to 3.42             NaN  3.36 to 11.88  2.29 to 6.35           NaN           NaN   2.95 to 5.43             NaN   4.15 to 8.87           NaN   3.04 to 4.87  3.03 to 5.29   1.6 to 3.64   1.66 to 3.33   1.92 to 3.63     1.33 to 2.74       1.41 to 2.9    1.51 to 3.11     1.46 to 2.89         1.22 to 2.8         2.2 to 3.88              2.73 to 4.56    2.33 to 4.21     1.27 to 2.86        1.21 to 2.79        1.33 to 2.65             NaN         1.91 to 3.47                2.03 to 3.32        2.37 to 3.87               2.77 to 4.3   2.48 to 4.53      1.7 to 3.12           NaN   2.34 to 4.75             NaN            NaN           NaN             NaN              NaN            NaN             NaN                NaN             NaN                NaN             NaN                NaN                NaN                 NaN                        NaN                NaN
 33        1.03 to 2.37   6.38 to 9.46   1.41 to 2.45  1.04 to 1.46             NaN            NaN           NaN           NaN           NaN            NaN             NaN            NaN           NaN   1.81 to 2.65  1.79 to 2.75  1.22 to 2.65            NaN            NaN              NaN               NaN             NaN              NaN                 NaN                 NaN                       NaN             NaN              NaN                 NaN                 NaN    1.25 to 2.58                  NaN                         NaN                 NaN                       NaN   1.13 to 2.36              NaN  1.34 to 2.25   1.46 to 2.73             NaN            NaN           NaN             NaN              NaN            NaN             NaN                NaN             NaN                NaN             NaN                NaN                NaN                 NaN                        NaN                NaN
```

### Paired difference, RMSE after 20 minutes, all three starts (points; positive means pretrained is better)

```
    n_files                           vs  other minus pretrained  ci_low  ci_high
0         1                          ekf                    6.03   -1.11    16.69
1         2                          ekf                    1.69   -1.88     6.38
2         4                          ekf                    2.52    0.12     6.74
3         8                          ekf                    4.25    0.94     8.67
4         1                      ekf_2rc                   -2.94   -7.05     0.49
5         2                      ekf_2rc                   -1.66   -3.65     0.05
6         4                      ekf_2rc                   -0.69   -2.21     0.42
7         8                      ekf_2rc                    1.32   -0.15     3.52
8         1                   ekf_tsched                   -0.96   -4.93     2.90
9         2                   ekf_tsched                   -0.84   -2.97     0.96
10        4                   ekf_tsched                    0.98   -0.34     2.28
11        8                   ekf_tsched                    1.50    0.40     2.67
12        1                       ekf_v2                    1.60   -3.57     7.78
13        2                       ekf_v2                    0.38   -2.15     3.53
14        4                       ekf_v2                    1.20   -1.22     3.03
15        8                       ekf_v2                    3.50    1.56     6.11
16        1                          fnn                    0.10   -3.35     3.79
17        2                          fnn                    2.95   -0.43     6.73
18        4                          fnn                    0.11   -1.87     1.81
19        8                          fnn                    1.30    0.13     2.64
20       33                          fnn                    0.36   -0.24     0.93
21        1                       fnn_v2                    2.05   -1.55     5.37
22        2                       fnn_v2                    3.58   -0.27     7.18
23        4                       fnn_v2                    0.70   -1.25     2.40
24        8                       fnn_v2                    1.52    0.09     2.97
25       33                       fnn_v2                    0.37   -0.29     0.97
26        1               pretrained_bb1                   -1.85   -4.97     0.81
27        2               pretrained_bb1                   -0.81   -2.71     1.30
28        4               pretrained_bb1                   -0.45   -1.94     0.73
29        8               pretrained_bb1                   -0.11   -1.06     0.87
30        1               pretrained_bb2                   -1.60   -4.65     1.40
31        2               pretrained_bb2                   -1.27   -3.27     0.30
32        4               pretrained_bb2                   -0.56   -1.98     0.70
33        8               pretrained_bb2                    0.15   -0.76     0.96
34        1              pretrained_head                   -1.61   -4.25     1.16
35        2              pretrained_head                   -0.85   -2.87     1.51
36        4              pretrained_head                   -0.15   -1.34     0.95
37        8              pretrained_head                    0.65   -0.26     1.44
38        1             pretrained_large                   -1.56   -4.77     1.24
39        2             pretrained_large                   -1.61   -3.31    -0.06
40        4             pretrained_large                   -0.90   -2.48     0.16
41        8             pretrained_large                   -0.55   -1.45     0.24
42        1                      scratch                    5.09   -0.26    12.12
43        2                      scratch                    2.93   -0.56     6.76
44        4                      scratch                    1.03   -0.46     2.41
45        8                      scratch                    0.84   -0.26     2.18
46       33                      scratch                   -0.20   -0.71     0.23
47        1                scratch_small                    2.52   -1.15     6.26
48        2                scratch_small                    1.60   -0.93     4.29
49        4                scratch_small                    1.22   -0.31     2.67
50        8                scratch_small                    0.82   -0.43     2.18
51       33                scratch_small                    0.18   -0.23     0.62
52        8              ekf_tsched_pool                    1.14    0.17     2.04
53        8                     ekf_pool                    3.47    0.83     6.48
54        8                  ekf_v2_pool                    2.59    1.16     4.18
55        8                 ekf_2rc_pool                    0.45   -0.53     1.42
56        8                    zero_shot                   10.76    7.65    14.81
57        8            fnn, all 33 files                   -0.31   -1.31     0.56
58        8         fnn_v2, all 33 files                   -0.31   -1.27     0.62
59        8        scratch, all 33 files                   -0.88   -1.83    -0.07
60        8   scratch_long, all 33 files                   -0.80   -1.64    -0.03
61        8  scratch_small, all 33 files                   -0.51   -1.37     0.25
```

### Pre-registered checks (lower bound of other minus pretrained, points)

```
                                                                        check  lower bound  passed
0                                         1. pretrained beats scratch, 1 file        -0.26   False
1                                        1. pretrained beats scratch, 2 files        -0.56   False
2                                            2. pretrained beats FNN, 1 files        -3.35   False
3                                            2. pretrained beats FNN, 2 files        -0.43   False
4                                            2. pretrained beats FNN, 4 files        -1.87   False
5                                            2. pretrained beats FNN, 8 files         0.13    True
6   3. pretrained (8 files) not over 0.5 points worse than scheduled pool EKF         0.17    True
7                         1b. pretrained beats small scratch model, 1 file(s)        -1.15   False
8                         1b. pretrained beats small scratch model, 2 file(s)        -0.93   False
9                                        2b. pretrained beats fnn_v2, 1 files        -1.55   False
10                                       2b. pretrained beats fnn_v2, 2 files        -0.27   False
11                                       2b. pretrained beats fnn_v2, 4 files        -1.25   False
12                                       2b. pretrained beats fnn_v2, 8 files         0.09    True
13        3b. pretrained (8 files) not over 0.5 points worse than ekf_v2_pool         1.16    True
```

### Corrupted inputs, RMSE, true start (%); n_files -1 means no real training files

```
method   abl_gru_encoder  abl_linear  abl_no_encoder  abl_open_loop    cc    ekf  ekf_2rc  ekf_2rc_pool  ekf_pool  ekf_tsched  ekf_tsched_pool  ekf_v2  ekf_v2_pool   fnn  fnn_v2  pretrained  pretrained_bb1  pretrained_bb2  pretrained_c1000  pretrained_c10000  pretrained_c500  pretrained_c5000  pretrained_centered  pretrained_gru_head  pretrained_gru_head_lr1e4  pretrained_head  pretrained_large  pretrained_large_s1  pretrained_large_s2  pretrained_long  pretrained_multichem  pretrained_multichem_no_nca  pretrained_small_tf  pretrained_small_tf_lr1e4  scratch  scratch_gru_head  scratch_long  scratch_small  zero_shot  zero_shot_bb1  zero_shot_bb2  zero_shot_c1000  zero_shot_c10000  zero_shot_c500  zero_shot_c5000  zero_shot_centered  zero_shot_fixed  zero_shot_gru_head  zero_shot_large  zero_shot_large_s1  zero_shot_large_s2  zero_shot_multichem  zero_shot_multichem_no_nca  zero_shot_small_tf
n_files                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                
-1                   NaN         NaN             NaN            NaN  0.96    NaN      NaN          2.43      5.41         NaN             4.17     NaN         5.48   NaN     NaN         NaN             NaN             NaN               NaN                NaN              NaN               NaN                  NaN                  NaN                        NaN              NaN               NaN                  NaN                  NaN              NaN                   NaN                          NaN                  NaN                        NaN      NaN               NaN           NaN            NaN      11.71           9.53           9.88             9.17               8.4            9.87             8.51                7.29            13.92                 8.6             9.57                9.82                9.21                 8.44                       11.14                9.47
 1                   NaN         NaN             NaN            NaN   NaN  13.33     5.72           NaN       NaN        7.68              NaN   10.97          NaN  8.97   11.14        8.20            6.67            6.80              6.28               6.33             6.71              6.49                 5.12                 3.93                       3.81             6.73              6.84                 6.74                 6.19              NaN                  5.83                         6.75                 4.97                       4.17    13.59             11.43           NaN          11.52        NaN            NaN            NaN              NaN               NaN             NaN              NaN                 NaN              NaN                 NaN              NaN                 NaN                 NaN                  NaN                         NaN                 NaN
 2                   NaN         NaN             NaN            NaN   NaN   6.47     3.37           NaN       NaN        4.97              NaN    5.97          NaN  8.70    9.21        4.83            4.15            3.66              3.32               3.37             3.97              3.49                 3.09                 3.83                       4.58             4.11              3.49                 3.31                 3.22              NaN                  4.04                         4.18                 4.28                       4.43     7.86              7.93           NaN           6.66        NaN            NaN            NaN              NaN               NaN             NaN              NaN                 NaN              NaN                 NaN              NaN                 NaN                 NaN                  NaN                         NaN                 NaN
 4                   NaN         NaN             NaN            NaN   NaN   5.85     2.57           NaN       NaN        5.13              NaN    5.17          NaN  3.85    4.42        3.31            2.97            2.77              2.49               2.58             2.87              2.70                 2.42                 2.98                       3.52             3.16              2.55                 2.41                 2.43              NaN                  2.51                         2.42                 3.09                       3.41     4.48              3.59           NaN           4.66        NaN            NaN            NaN              NaN               NaN             NaN              NaN                 NaN              NaN                 NaN              NaN                 NaN                 NaN                  NaN                         NaN                 NaN
 8                  2.63        7.59            2.34           2.21   NaN   6.14     3.34           NaN       NaN        4.48              NaN    6.20          NaN  3.81    4.10        2.28            2.28            2.40              1.84               1.87             2.16              1.92                 1.88                 2.99                       3.72             2.82              1.83                 1.79                 1.96              NaN                  2.32                         2.30                 2.92                       3.31     3.08              2.35           NaN           3.12        NaN            NaN            NaN              NaN               NaN             NaN              NaN                 NaN              NaN                 NaN              NaN                 NaN                 NaN                  NaN                         NaN                 NaN
 33                 1.55        6.77            1.89           1.33   NaN    NaN      NaN           NaN       NaN         NaN              NaN     NaN          NaN  2.23    2.29        1.63             NaN             NaN               NaN                NaN              NaN               NaN                  NaN                  NaN                        NaN              NaN               NaN                  NaN                  NaN             1.64                   NaN                          NaN                  NaN                        NaN     1.56               NaN          1.69           1.94        NaN            NaN            NaN              NaN               NaN             NaN              NaN                 NaN              NaN                 NaN              NaN                 NaN                 NaN                  NaN                         NaN                 NaN
```

### Same, temperature-balanced (each test temperature weighted equally)

```
method   abl_gru_encoder  abl_linear  abl_no_encoder  abl_open_loop    cc    ekf  ekf_2rc  ekf_2rc_pool  ekf_pool  ekf_tsched  ekf_tsched_pool  ekf_v2  ekf_v2_pool    fnn  fnn_v2  pretrained  pretrained_bb1  pretrained_bb2  pretrained_c1000  pretrained_c10000  pretrained_c500  pretrained_c5000  pretrained_centered  pretrained_gru_head  pretrained_gru_head_lr1e4  pretrained_head  pretrained_large  pretrained_large_s1  pretrained_large_s2  pretrained_long  pretrained_multichem  pretrained_multichem_no_nca  pretrained_small_tf  pretrained_small_tf_lr1e4  scratch  scratch_gru_head  scratch_long  scratch_small  zero_shot  zero_shot_bb1  zero_shot_bb2  zero_shot_c1000  zero_shot_c10000  zero_shot_c500  zero_shot_c5000  zero_shot_centered  zero_shot_fixed  zero_shot_gru_head  zero_shot_large  zero_shot_large_s1  zero_shot_large_s2  zero_shot_multichem  zero_shot_multichem_no_nca  zero_shot_small_tf
n_files                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 
-1                   NaN         NaN             NaN            NaN  0.74    NaN      NaN          2.66      7.74         NaN             4.84     NaN         6.54    NaN     NaN         NaN             NaN             NaN               NaN                NaN              NaN               NaN                  NaN                  NaN                        NaN              NaN               NaN                  NaN                  NaN              NaN                   NaN                          NaN                  NaN                        NaN      NaN               NaN           NaN            NaN      13.88          10.46          11.35             9.62               9.0           11.24             9.73                6.13            15.34                9.47            11.02               11.29                8.88                 8.14                       11.38               10.04
 1                   NaN         NaN             NaN            NaN   NaN  20.60     5.83           NaN       NaN        8.72              NaN   13.52          NaN  11.28   13.60        9.49            7.56            7.66              6.78               7.06             7.68              7.53                 4.69                 4.79                       4.93             8.72              7.74                 7.88                 6.33              NaN                  6.03                         7.01                 5.52                       4.93    15.16             12.90           NaN          13.57        NaN            NaN            NaN              NaN               NaN             NaN              NaN                 NaN              NaN                 NaN              NaN                 NaN                 NaN                  NaN                         NaN                 NaN
 2                   NaN         NaN             NaN            NaN   NaN   9.94     3.88           NaN       NaN        5.96              NaN    7.27          NaN   8.95    9.58        4.77            4.10            4.28              3.21               3.36             4.02              3.66                 2.48                 3.69                       4.32             4.34              3.52                 3.51                 3.14              NaN                  4.01                         4.01                 4.11                       4.29     7.21              7.02           NaN           6.98        NaN            NaN            NaN              NaN               NaN             NaN              NaN                 NaN              NaN                 NaN              NaN                 NaN                 NaN                  NaN                         NaN                 NaN
 4                   NaN         NaN             NaN            NaN   NaN   8.89     2.50           NaN       NaN        6.33              NaN    6.07          NaN   3.15    3.63        3.87            3.23            3.25              2.61               2.64             3.01              2.84                 1.98                 3.20                       3.80             3.75              2.63                 2.49                 2.39              NaN                  2.63                         2.28                 3.42                       3.66     4.61              3.58           NaN           4.49        NaN            NaN            NaN              NaN               NaN             NaN              NaN                 NaN              NaN                 NaN              NaN                 NaN                 NaN                  NaN                         NaN                 NaN
 8                  2.34        6.98            2.23           1.69   NaN   9.21     3.90           NaN       NaN        5.08              NaN    7.65          NaN   3.67    4.03        2.24            2.13            2.59              1.76               1.76             1.98              1.78                 1.52                 2.91                       3.62             2.97              1.59                 1.61                 1.89              NaN                  2.32                         2.25                 2.94                       3.24     2.34              2.46           NaN           3.05        NaN            NaN            NaN              NaN               NaN             NaN              NaN                 NaN              NaN                 NaN              NaN                 NaN                 NaN                  NaN                         NaN                 NaN
 33                 1.48        6.15            2.13           1.24   NaN    NaN      NaN           NaN       NaN         NaN              NaN     NaN          NaN   2.13    2.02        1.66             NaN             NaN               NaN                NaN              NaN               NaN                  NaN                  NaN                        NaN              NaN               NaN                  NaN                  NaN             1.47                   NaN                          NaN                  NaN                        NaN     1.37               NaN          1.46           1.95        NaN            NaN            NaN              NaN               NaN             NaN              NaN                 NaN              NaN                 NaN              NaN                 NaN                 NaN                  NaN                         NaN                 NaN
```

### Same, 95% intervals

```
method  abl_gru_encoder    abl_linear abl_no_encoder abl_open_loop            cc            ekf       ekf_2rc  ekf_2rc_pool      ekf_pool     ekf_tsched ekf_tsched_pool         ekf_v2   ekf_v2_pool            fnn         fnn_v2     pretrained pretrained_bb1 pretrained_bb2 pretrained_c1000 pretrained_c10000 pretrained_c500 pretrained_c5000 pretrained_centered pretrained_gru_head pretrained_gru_head_lr1e4 pretrained_head pretrained_large pretrained_large_s1 pretrained_large_s2 pretrained_long pretrained_multichem pretrained_multichem_no_nca pretrained_small_tf pretrained_small_tf_lr1e4        scratch scratch_gru_head scratch_long scratch_small      zero_shot  zero_shot_bb1  zero_shot_bb2 zero_shot_c1000 zero_shot_c10000 zero_shot_c500 zero_shot_c5000 zero_shot_centered zero_shot_fixed zero_shot_gru_head zero_shot_large zero_shot_large_s1 zero_shot_large_s2 zero_shot_multichem zero_shot_multichem_no_nca zero_shot_small_tf
n_files                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             
-1                  NaN           NaN            NaN           NaN  0.62 to 1.31            NaN           NaN  1.33 to 3.68  3.32 to 7.94            NaN    3.15 to 5.38            NaN  4.01 to 7.15            NaN            NaN            NaN            NaN            NaN              NaN               NaN             NaN              NaN                 NaN                 NaN                       NaN             NaN              NaN                 NaN                 NaN             NaN                  NaN                         NaN                 NaN                       NaN            NaN              NaN          NaN           NaN  9.05 to 15.08  7.96 to 11.41  7.93 to 12.43   7.61 to 11.13    6.82 to 10.14  7.96 to 12.36   6.72 to 10.78        6.4 to 8.34  12.06 to 16.28       7.2 to 10.25   7.42 to 12.27      8.13 to 12.18       8.46 to 10.1        7.54 to 9.52              9.75 to 12.56      8.06 to 11.02
 1                  NaN           NaN            NaN           NaN           NaN   6.54 to 24.5   3.75 to 8.5           NaN           NaN  5.17 to 11.14             NaN  5.84 to 17.85           NaN  6.37 to 11.94  8.71 to 13.92  5.94 to 11.37   5.11 to 8.93   4.99 to 9.43      4.8 to 8.42      4.74 to 8.82    4.95 to 9.37     4.77 to 8.87        4.15 to 6.43        2.76 to 5.33              2.78 to 4.96    4.93 to 9.51      4.99 to 9.5        4.86 to 9.62        4.41 to 8.62             NaN          4.16 to 7.9                4.53 to 9.61        3.63 to 6.61              3.01 to 5.62  9.05 to 20.25     8.5 to 15.84          NaN  8.7 to 15.64            NaN            NaN            NaN             NaN              NaN            NaN             NaN                NaN             NaN                NaN             NaN                NaN                NaN                 NaN                        NaN                NaN
 2                  NaN           NaN            NaN           NaN           NaN  3.53 to 11.49  2.16 to 4.67           NaN           NaN   3.83 to 6.59             NaN   3.63 to 8.82           NaN   4.9 to 12.53  5.62 to 12.72   3.22 to 6.55   2.84 to 5.65    2.7 to 4.88     2.38 to 4.29      2.46 to 4.44    2.66 to 5.44      2.57 to 4.6        2.28 to 4.03        2.51 to 5.41              3.09 to 6.53    2.63 to 5.75      2.5 to 4.63        2.22 to 4.38         2.32 to 4.3             NaN         2.89 to 5.33                2.85 to 5.75        2.94 to 5.89              3.23 to 5.88  4.67 to 11.42    4.54 to 11.93          NaN   4.5 to 9.41            NaN            NaN            NaN             NaN              NaN            NaN             NaN                NaN             NaN                NaN             NaN                NaN                NaN                 NaN                        NaN                NaN
 4                  NaN           NaN            NaN           NaN           NaN  3.41 to 10.12  1.65 to 3.73           NaN           NaN   3.77 to 6.97             NaN   3.79 to 6.84           NaN   2.79 to 5.02    3.32 to 5.5   2.17 to 5.05   2.16 to 4.13   1.96 to 3.88     1.71 to 3.49       1.81 to 3.6    2.03 to 4.16     1.93 to 3.76         1.73 to 3.2        2.15 to 3.83              2.63 to 4.48    2.19 to 4.54     1.68 to 3.64        1.66 to 3.37        1.91 to 3.03             NaN         1.83 to 3.38                1.84 to 3.12         2.2 to 4.25              2.48 to 4.59   3.26 to 5.92     2.56 to 4.76          NaN  3.45 to 6.15            NaN            NaN            NaN             NaN              NaN            NaN             NaN                NaN             NaN                NaN             NaN                NaN                NaN                 NaN                        NaN                NaN
 8         1.56 to 3.86  6.06 to 9.16   1.58 to 3.32  1.27 to 3.58           NaN   3.46 to 9.79  1.82 to 5.81           NaN           NaN   3.48 to 5.84             NaN   4.33 to 8.82           NaN   2.96 to 4.83   2.99 to 5.33   1.47 to 3.17    1.66 to 3.1    1.74 to 3.1     1.27 to 2.47      1.27 to 2.55     1.5 to 2.93     1.32 to 2.55        1.25 to 2.65        2.23 to 3.78              2.91 to 4.53     2.1 to 3.62     1.24 to 2.52        1.23 to 2.46        1.47 to 2.52             NaN         1.75 to 3.03                1.79 to 2.87        2.28 to 3.59               2.6 to 4.04   2.24 to 4.09     1.71 to 3.09          NaN   2.13 to 4.3            NaN            NaN            NaN             NaN              NaN            NaN             NaN                NaN             NaN                NaN             NaN                NaN                NaN                 NaN                        NaN                NaN
 33        0.99 to 2.21  5.59 to 7.84   1.34 to 2.47  1.03 to 1.77           NaN            NaN           NaN           NaN           NaN            NaN             NaN            NaN           NaN   1.83 to 2.67   1.85 to 2.78   1.07 to 2.28            NaN            NaN              NaN               NaN             NaN              NaN                 NaN                 NaN                       NaN             NaN              NaN                 NaN                 NaN    1.13 to 2.29                  NaN                         NaN                 NaN                       NaN   1.08 to 2.16              NaN  1.3 to 2.14  1.38 to 2.56            NaN            NaN            NaN             NaN              NaN            NaN             NaN                NaN             NaN                NaN             NaN                NaN                NaN                 NaN                        NaN                NaN
```

### Paired difference, RMSE, true start (points; positive means pretrained is better)

```
    n_files                           vs  other minus pretrained  ci_low  ci_high
0         1                          ekf                    5.13   -0.85    13.43
1         2                          ekf                    1.65   -1.47     5.68
2         4                          ekf                    2.55    0.60     5.63
3         8                          ekf                    3.87    1.27     7.39
4         1                      ekf_2rc                   -2.49   -5.79     0.45
5         2                      ekf_2rc                   -1.45   -3.20    -0.01
6         4                      ekf_2rc                   -0.74   -2.12     0.31
7         8                      ekf_2rc                    1.06   -0.35     2.95
8         1                   ekf_tsched                   -0.53   -3.70     2.73
9         2                   ekf_tsched                    0.14   -1.71     1.76
10        4                   ekf_tsched                    1.82    0.68     3.26
11        8                   ekf_tsched                    2.21    1.11     3.44
12        1                       ekf_v2                    2.76   -2.67     9.28
13        2                       ekf_v2                    1.15   -1.46     4.27
14        4                       ekf_v2                    1.86    0.11     3.60
15        8                       ekf_v2                    3.93    2.04     6.55
16        1                          fnn                    0.77   -2.14     4.13
17        2                          fnn                    3.88    0.07     7.93
18        4                          fnn                    0.54   -1.23     2.10
19        8                          fnn                    1.54    0.43     2.74
20       33                          fnn                    0.60    0.01     1.18
21        1                       fnn_v2                    2.94    0.07     5.95
22        2                       fnn_v2                    4.38    0.46     8.08
23        4                       fnn_v2                    1.12   -0.27     2.57
24        8                       fnn_v2                    1.83    0.50     3.22
25       33                       fnn_v2                    0.66    0.07     1.29
26        1               pretrained_bb1                   -1.53   -4.28     0.51
27        2               pretrained_bb1                   -0.67   -2.49     1.08
28        4               pretrained_bb1                   -0.33   -1.62     0.71
29        8               pretrained_bb1                    0.01   -0.77     0.80
30        1               pretrained_bb2                   -1.40   -4.05     1.12
31        2               pretrained_bb2                   -1.16   -2.83     0.15
32        4               pretrained_bb2                   -0.54   -1.74     0.45
33        8               pretrained_bb2                    0.12   -0.68     0.80
34        1              pretrained_head                   -1.48   -3.69     0.86
35        2              pretrained_head                   -0.72   -2.69     1.33
36        4              pretrained_head                   -0.15   -1.24     0.91
37        8              pretrained_head                    0.55   -0.25     1.20
38        1             pretrained_large                   -1.36   -3.90     1.20
39        2             pretrained_large                   -1.34   -2.91     0.01
40        4             pretrained_large                   -0.75   -2.12     0.23
41        8             pretrained_large                   -0.44   -1.15     0.22
42        1                      scratch                    5.38    0.60    10.97
43        2                      scratch                    3.03   -0.25     6.57
44        4                      scratch                    1.17   -0.03     2.35
45        8                      scratch                    0.81   -0.15     1.97
46       33                      scratch                   -0.07   -0.42     0.26
47        1                scratch_small                    3.32    0.52     6.71
48        2                scratch_small                    1.83   -0.66     4.45
49        4                scratch_small                    1.35    0.13     2.57
50        8                scratch_small                    0.84   -0.19     2.09
51       33                scratch_small                    0.32    0.03     0.67
52        8              ekf_tsched_pool                    1.89    0.85     2.89
53        8                     ekf_pool                    3.15    1.11     5.59
54        8                  ekf_v2_pool                    3.24    1.69     4.86
55        8                 ekf_2rc_pool                    0.17   -0.75     1.07
56        8                    zero_shot                    9.44    6.80    12.78
57        8            fnn, all 33 files                   -0.05   -0.85     0.71
58        8         fnn_v2, all 33 files                    0.02   -0.85     0.82
59        8        scratch, all 33 files                   -0.72   -1.41    -0.12
60        8   scratch_long, all 33 files                   -0.58   -1.35     0.06
61        8  scratch_small, all 33 files                   -0.33   -1.03     0.26
```

### Noise sweep, true start, RMSE (%)

```
condition                            clean  noise_x0.5  corrupted  noise_x2
method                      n_files                                        
abl_gru_encoder              8        2.48        2.53       2.63      2.96
                             33       1.31        1.39       1.55      2.00
abl_linear                   8        7.26        7.42       7.59      7.96
                             33       6.44        6.60       6.77      7.13
abl_no_encoder               8        2.13        2.19       2.34      2.79
                             33       1.58        1.71       1.89      2.36
abl_open_loop                8        2.07        2.12       2.21      2.45
                             33       1.29        1.27       1.33      1.52
cc                          -1        0.02        0.47       0.96      1.92
ekf                          8        6.18        6.15       6.14      6.15
ekf_2rc                      8        3.19        3.24       3.34      3.79
ekf_2rc_pool                -1        2.43        2.35       2.43      2.79
ekf_pool                    -1        5.47        5.43       5.41      5.40
ekf_tsched                   8        4.62        4.50       4.48      4.50
ekf_tsched_pool             -1        4.26        4.16       4.17      4.26
ekf_v2                       8        5.80        6.00       6.20      6.75
ekf_v2_pool                 -1        5.19        5.37       5.48      5.82
fnn                          8        3.48        3.62       3.81      4.30
                             33       1.77        1.96       2.23      2.88
fnn_v2                       8        3.78        3.92       4.10      4.55
                             33       1.79        2.00       2.29      2.98
pretrained                   8        2.22        2.24       2.28      2.40
                             33       1.55        1.56       1.63      1.85
pretrained_bb1               8        2.21        2.24       2.28      2.42
pretrained_bb2               8        2.32        2.35       2.40      2.51
pretrained_c1000             8        1.79        1.80       1.84      1.99
pretrained_c10000            8        1.81        1.83       1.87      2.01
pretrained_c500              8        2.08        2.11       2.16      2.30
pretrained_c5000             8        1.85        1.87       1.92      2.08
pretrained_centered          8        1.80        1.83       1.88      2.04
pretrained_gru_head          8        2.83        2.90       2.99      3.23
pretrained_gru_head_lr1e4    8        3.56        3.64       3.72      3.94
pretrained_head              8        2.77        2.78       2.82      2.97
pretrained_large             8        1.77        1.79       1.83      1.97
pretrained_large_s1          8        1.74        1.75       1.79      1.92
pretrained_large_s2          8        1.92        1.93       1.96      2.07
pretrained_long              33       1.59        1.61       1.64      1.76
pretrained_multichem         8        2.28        2.29       2.32      2.41
pretrained_multichem_no_nca  8        2.30        2.30       2.30      2.35
pretrained_small_tf          8        2.84        2.87       2.92      3.07
pretrained_small_tf_lr1e4    8        3.19        3.24       3.31      3.48
scratch                      8        2.91        2.99       3.08      3.31
                             33       1.51        1.50       1.56      1.75
scratch_gru_head             8        2.09        2.18       2.35      2.81
scratch_long                 33       1.57        1.62       1.69      1.89
scratch_small                8        3.01        3.06       3.12      3.31
                             33       1.73        1.82       1.94      2.27
zero_shot                   -1       11.80       11.76      11.71     11.60
zero_shot_bb1               -1        9.55        9.54       9.53      9.49
zero_shot_bb2               -1        9.96        9.92       9.88      9.80
zero_shot_c1000             -1        9.24        9.20       9.17      9.11
zero_shot_c10000            -1        8.48        8.44       8.40      8.35
zero_shot_c500              -1        9.91        9.89       9.87      9.84
zero_shot_c5000             -1        8.57        8.53       8.51      8.47
zero_shot_centered          -1        7.35        7.32       7.29      7.21
zero_shot_fixed             -1       13.98       13.95      13.92     13.84
zero_shot_gru_head          -1        8.51        8.56       8.60      8.65
zero_shot_large             -1        9.66        9.61       9.57      9.51
zero_shot_large_s1          -1        9.89        9.85       9.82      9.78
zero_shot_large_s2          -1        9.36        9.29       9.21      9.09
zero_shot_multichem         -1        8.59        8.51       8.44      8.31
zero_shot_multichem_no_nca  -1       11.34       11.25      11.14     10.88
zero_shot_small_tf          -1        9.56        9.51       9.47      9.41
```

### No files or 8 files: RMSE after 20 min, all starts, by ambient temperature (%)

```
method     abl_gru_encoder  abl_linear  abl_no_encoder  abl_open_loop     cc    ekf  ekf_2rc  ekf_2rc_pool  ekf_pool  ekf_tsched  ekf_tsched_pool  ekf_v2  ekf_v2_pool   fnn  fnn_v2  pretrained  pretrained_bb1  pretrained_bb2  pretrained_c1000  pretrained_c10000  pretrained_c500  pretrained_c5000  pretrained_centered  pretrained_gru_head  pretrained_gru_head_lr1e4  pretrained_head  pretrained_large  pretrained_large_s1  pretrained_large_s2  pretrained_multichem  pretrained_multichem_no_nca  pretrained_small_tf  pretrained_small_tf_lr1e4  scratch  scratch_gru_head  scratch_small  zero_shot  zero_shot_bb1  zero_shot_bb2  zero_shot_c1000  zero_shot_c10000  zero_shot_c500  zero_shot_c5000  zero_shot_centered  zero_shot_fixed  zero_shot_gru_head  zero_shot_large  zero_shot_large_s1  zero_shot_large_s2  zero_shot_multichem  zero_shot_multichem_no_nca  zero_shot_small_tf
ambient_c                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  
-20                   4.04       15.12            1.65           1.46  13.88  28.66    12.77          8.50     21.20        8.95             8.20   10.36         6.67  4.60    5.30        5.01            4.31            5.92              3.36               3.71             2.50              3.49                 1.37                 3.87                       4.00             6.06              3.34                 3.96                 2.24                  3.77                         3.20                 5.58                       6.26     3.99              2.70           6.00      33.03          25.18          31.45            22.52             20.62           26.57            22.57                7.28            32.47               16.95            28.17               25.25               14.79                11.25                       18.56               20.12
-10                   2.41        6.99            1.43           1.75  13.41  16.34     3.96          3.48     13.58        3.75             3.10   12.57         9.37  4.89    5.94        2.32            1.83            2.80              1.50               1.96             1.72              1.77                 0.84                 2.50                       2.61             4.17              1.27                 1.16                 0.70                  3.15                         3.47                 3.18                       3.42     1.71              1.88           3.74      23.55          15.53          18.36            12.43             11.65           16.08            11.84                8.54            25.62               13.39            15.36               17.45               12.12                14.34                       20.13               14.10
 0                    3.08        8.68            2.54           2.60  13.75   4.30     3.39          2.73      4.06        3.73             3.52    5.33         4.65  3.94    4.11        2.48            2.48            2.44              2.02               2.04             2.46              2.11                 2.23                 3.11                       3.83             3.00              2.11                 1.94                 1.91                  2.50                         2.56                 2.97                       3.41     3.82              2.40           3.43      11.39           9.67           9.86             9.87              8.97            9.85             8.62                8.86            14.41                8.17             9.75                9.73               10.49                 9.44                       11.94                9.62
 10                   1.93        8.04            2.63           1.85  13.79   3.20     1.83          1.38      5.27        2.74             1.33    5.27         6.87  3.02    2.87        2.17            1.64            2.32              1.71               1.81             1.73              1.94                 1.73                 2.13                       2.41             2.31              1.24                 1.51                 3.26                  2.86                         2.57                 2.69                       2.29     2.55              2.69           2.12       7.27           6.78           6.78             6.89              6.60            7.18             7.22                7.09            12.44                7.01             5.99                7.94                8.81                 9.20                        9.73                7.13
 25                   1.26        4.28            1.89           1.36  13.42   1.66     1.34          1.15      1.43        3.79             3.71    2.61         2.43  2.12    1.90        1.47            1.75            2.25              1.52               1.57             1.42              1.29                 1.30                 2.15                       2.88             2.28              1.25                 0.86                 1.73                  1.92                         1.97                 2.03                       2.43     1.52              2.08           1.26       7.34           7.99           7.41             6.69              6.01            7.14             6.22                5.92            10.15                6.41             6.20                7.14                7.43                 7.45                        7.91                6.63
```

### Worst error after 20 minutes, all starts (%). mean = average over traces; worst = each seed's worst trace, median over seeds

```
                                     mean  worst
method                      n_files             
abl_gru_encoder              8        5.3   12.2
                             33       3.5   11.1
abl_linear                   8       13.8   20.5
                             33      12.4   22.0
abl_no_encoder               8        4.2    8.1
                             33       3.6    8.2
abl_open_loop                8        4.3    9.8
                             33       2.6   11.0
cc                          -1       14.2   24.2
ekf                          8        9.4   31.9
ekf_2rc                      8        6.0   15.5
ekf_2rc_pool                -1        5.3   15.2
ekf_pool                    -1        8.4   22.7
ekf_tsched                   8        6.9   15.2
ekf_tsched_pool             -1        6.4   14.8
ekf_v2                       8        8.7   16.2
ekf_v2_pool                 -1        7.9   15.4
fnn                          8        8.6   12.4
                             33       5.0    7.3
fnn_v2                       8        9.0   14.8
                             33       5.0    8.9
pretrained                   8        4.9   12.2
                             33       3.8   12.0
pretrained_bb1               8        5.1   11.8
pretrained_bb2               8        5.3   12.7
pretrained_c1000             8        4.0   11.5
pretrained_c10000            8        4.2   12.1
pretrained_c500              8        4.4   11.8
pretrained_c5000             8        4.1   11.8
pretrained_centered          8        3.9   13.2
pretrained_gru_head          8        5.8   13.1
pretrained_gru_head_lr1e4    8        6.6   13.2
pretrained_head              8        5.8   12.9
pretrained_large             8        3.9   12.0
pretrained_large_s1          8        3.8   10.8
pretrained_large_s2          8        4.1   11.5
pretrained_long              33       3.8   11.7
pretrained_multichem         8        5.1   11.6
pretrained_multichem_no_nca  8        5.2   12.0
pretrained_small_tf          8        5.9   12.9
pretrained_small_tf_lr1e4    8        6.6   13.5
scratch                      8        6.1   12.5
                             33       4.0   13.2
scratch_gru_head             8        4.4    9.7
scratch_long                 33       3.9   11.1
scratch_small                8        6.2   12.4
                             33       4.3   11.5
zero_shot                   -1       17.3   40.4
zero_shot_bb1               -1       14.5   32.9
zero_shot_bb2               -1       17.0   37.3
zero_shot_c1000             -1       14.4   25.9
zero_shot_c10000            -1       13.9   24.8
zero_shot_c500              -1       15.9   32.2
zero_shot_c5000             -1       13.5   26.5
zero_shot_centered          -1       12.0   17.0
zero_shot_fixed             -1       22.4   42.7
zero_shot_gru_head          -1       13.6   25.4
zero_shot_large             -1       15.0   32.1
zero_shot_large_s1          -1       15.4   30.0
zero_shot_large_s2          -1       15.1   18.8
zero_shot_multichem         -1       14.6   19.9
zero_shot_multichem_no_nca  -1       17.8   24.8
zero_shot_small_tf          -1       15.7   27.5
```

### Voltage-sensor offset of ±5 mV on top of the usual errors, and two more corruption draws: RMSE after 20 min, all starts (%)

```
                                     corruption_draw_2  corruption_draw_3  v_offset_+5mV  v_offset_-5mV  usual errors
method                      n_files                                                                                  
abl_gru_encoder              8                    2.74               2.92           2.93           2.91          2.87
                             33                   1.73               1.76           1.67           1.79          1.64
abl_linear                   8                    7.86               8.61           8.92           8.40          8.66
                             33                   6.96               7.81           8.05           7.50          7.77
abl_no_encoder               8                    2.46               2.53           2.47           2.31          2.34
                             33                   1.96               2.04           1.96           1.97          1.90
abl_open_loop                8                    2.26               2.36           2.45           2.32          2.30
                             33                   1.34               1.35           1.49           1.24          1.24
cc                          -1                   13.84              13.70          13.71          13.71         13.71
ekf                          8                    7.01               6.89           6.94           6.74          6.81
ekf_2rc                      8                    3.43               3.78           3.97           3.86          3.88
ekf_2rc_pool                -1                    2.63               3.01           2.94           3.16          3.01
ekf_pool                    -1                    6.12               6.11           6.14           5.92          6.00
ekf_tsched                   8                    4.29               4.15           3.81           4.36          4.06
ekf_tsched_pool             -1                    3.37               3.80           3.45           4.00          3.70
ekf_v2                       8                    6.08               6.12           6.36           5.78          6.06
ekf_v2_pool                 -1                    5.24               5.30           5.49           4.89          5.17
fnn                          8                    3.63               3.98           4.03           3.71          3.86
                             33                   2.03               2.04           2.37           2.12          2.23
fnn_v2                       8                    3.87               4.18           4.26           3.94          4.08
                             33                   2.15               2.10           2.37           2.14          2.24
pretrained                   8                    2.39               2.58           2.64           2.60          2.56
                             33                   1.70               1.83           1.98           1.89          1.86
pretrained_bb1               8                    2.38               2.38           2.47           2.55          2.45
pretrained_bb2               8                    2.49               2.63           2.68           2.85          2.71
pretrained_c1000             8                    1.92               1.99           2.03           2.16          2.02
pretrained_c10000            8                    1.94               2.09           2.10           2.25          2.10
pretrained_c500              8                    2.18               2.24           2.45           2.18          2.27
pretrained_c5000             8                    1.97               2.07           2.16           2.20          2.11
pretrained_centered          8                    1.86               1.92           2.02           2.02          1.95
pretrained_gru_head          8                    2.79               2.98           3.11           2.93          2.98
pretrained_gru_head_lr1e4    8                    3.34               3.56           3.72           3.48          3.56
pretrained_head              8                    3.10               3.12           3.25           3.27          3.22
pretrained_large             8                    1.91               2.00           2.07           2.09          2.01
pretrained_large_s1          8                    1.80               1.90           2.02           1.99          1.92
pretrained_large_s2          8                    1.97               1.98           1.96           2.10          1.94
pretrained_long              33                   1.75               1.79           1.96           1.95          1.89
pretrained_multichem         8                    2.54               2.57           2.53           2.84          2.63
pretrained_multichem_no_nca  8                    2.67               2.64           2.45           2.91          2.63
pretrained_small_tf          8                    3.05               3.03           2.97           3.29          3.09
pretrained_small_tf_lr1e4    8                    3.41               3.36           3.33           3.68          3.47
scratch                      8                    3.22               3.44           3.56           3.29          3.40
                             33                   1.87               1.74           1.78           1.73          1.67
scratch_gru_head             8                    2.37               2.56           2.51           2.35          2.38
scratch_long                 33                   2.09               1.92           1.95           1.73          1.77
scratch_small                8                    3.21               3.41           3.36           3.46          3.38
                             33                   1.87               2.00           2.16           2.02          2.05
zero_shot                   -1                   13.49              13.42          12.86          13.86         13.36
zero_shot_bb1               -1                   11.11              10.94          10.41          11.51         10.96
zero_shot_bb2               -1                   11.88              11.75          11.23          12.27         11.75
zero_shot_c1000             -1                   10.65              10.72           9.99          11.14         10.57
zero_shot_c10000            -1                    9.67               9.84           9.07          10.25          9.66
zero_shot_c500              -1                   11.26              11.31          10.61          11.78         11.20
zero_shot_c5000             -1                    9.68               9.80           9.06          10.23          9.65
zero_shot_centered          -1                    8.22               8.60           7.76           8.94          8.35
zero_shot_fixed             -1                   16.31              16.10          15.64          16.70         16.18
zero_shot_gru_head          -1                    8.89               9.21           8.46           9.58          9.03
zero_shot_large             -1                   11.18              11.28          10.46          11.61         11.04
zero_shot_large_s1          -1                   11.24              11.25          10.63          11.73         11.18
zero_shot_large_s2          -1                   10.72              10.67          10.01          11.15         10.58
zero_shot_multichem         -1                   10.03              10.02           9.19          10.41          9.79
zero_shot_multichem_no_nca  -1                   12.79              12.83          12.01          13.18         12.60
zero_shot_small_tf          -1                   10.51              10.48           9.80          10.96         10.35
```

### Long-horizon files (23 and 27 hours), corrupted, labels from 2.997 Ah: RMSE (%)

```
                           true_start             settled_all_starts             worst_settled_median_seed            
name                     -20degC_long 10degC_long       -20degC_long 10degC_long              -20degC_long 10degC_long
method           n_files                                                                                              
cc               -1              8.39       29.70              16.38       31.33                     35.53       70.99
ekf_2rc_pool     -1              2.97        3.14               2.95        3.17                      6.31        8.27
ekf_pool         -1             14.34        5.32              14.38        5.35                     32.13       13.64
ekf_tsched_pool  -1              3.51        3.59               3.44        3.59                      6.89        7.92
ekf_v2_pool      -1              3.17        3.23               3.16        3.25                      7.30       12.52
fnn               8              5.30        4.72               5.29        4.74                     21.52       11.77
                  33             5.36        4.66               5.35        4.69                     20.77       11.12
fnn_v2            8              4.61        4.07               4.59        4.08                     20.45       10.75
                  33             4.68        4.14               4.68        4.16                     21.13       11.88
pretrained        8              3.90        3.59               3.92        3.62                     10.75        9.61
                  33             3.38        3.26               3.39        3.28                      7.62        7.03
scratch           8              4.85        4.14               4.86        4.17                     11.03       10.05
                  33             5.07        3.75               5.08        3.77                      9.45        9.03
scratch_small     8              6.16        4.17               6.17        4.20                     11.88        9.62
zero_shot        -1              6.72        5.82               6.73        5.85                     19.68       16.78
zero_shot_charge -1              7.16        5.51               7.17        5.54                     23.90       18.13
```

### Long-horizon files (23 and 27 hours), corrupted, labels from the aged 2.58 Ah: RMSE (%)

```
                           true_start             settled_all_starts             worst_settled_median_seed            
name                     -20degC_long 10degC_long       -20degC_long 10degC_long              -20degC_long 10degC_long
method           n_files                                                                                              
cc               -1             12.42       26.79              18.30       29.11                     46.48       70.99
ekf_2rc_pool     -1              2.67        3.15               2.67        3.16                      8.53        8.25
ekf_pool         -1             16.08        5.61              16.13        5.64                     31.72       12.00
ekf_tsched_pool  -1              3.24        3.42               3.21        3.45                      8.50        6.94
ekf_v2_pool      -1              3.70        3.94               3.71        3.94                     10.20        9.43
fnn               8              5.58        5.50               5.59        5.53                     23.17       16.80
                  33             5.88        5.57               5.90        5.60                     19.43       18.92
fnn_v2            8              4.49        4.42               4.50        4.45                     20.19       14.18
                  33             3.54        3.31               3.55        3.33                     19.72       10.54
pretrained        8              5.27        5.28               5.28        5.30                     14.98       16.97
                  33             4.73        5.07               4.74        5.09                     13.58       15.46
scratch           8              5.48        4.45               5.49        4.47                     14.85       12.81
                  33             5.56        4.08               5.57        4.09                     16.61       11.71
scratch_small     8              6.79        4.94               6.81        4.97                     18.95       11.74
zero_shot        -1              4.91        3.93               4.92        3.96                     19.06       14.63
zero_shot_charge -1              5.71        3.86               5.72        3.89                     23.30       14.33
```

### Three pretraining seeds: RMSE after 20 minutes, all starts (%); positive differences mean the backbone average is better

```
   n_files  backbone 0  backbone 1  backbone 2  average scratch minus average (95% CI) scratch_small minus average (95% CI) fnn minus average (95% CI) fnn_v2 minus average (95% CI)
0        1        9.21        7.36        7.61     8.06           6.27 (1.22 to 12.77)                  3.68 (0.53 to 7.56)       1.27 (-1.84 to 4.76)           3.18 (0.04 to 6.17)
1        2        5.47        4.66        4.20     4.78            3.61 (0.43 to 7.35)                  2.30 (0.13 to 4.96)        3.70 (0.44 to 7.29)           4.26 (0.92 to 7.62)
2        4        3.78        3.34        3.23     3.45            1.35 (0.07 to 2.62)                  1.57 (0.19 to 2.88)       0.50 (-1.19 to 1.98)          1.00 (-0.73 to 2.48)
3        8        2.56        2.45        2.71     2.58           0.82 (-0.22 to 1.98)                 0.79 (-0.37 to 2.06)        1.30 (0.15 to 2.58)           1.50 (0.22 to 2.93)
```

### Ablations (post hoc), from scratch: RMSE after 20 minutes, all starts (%), and difference from the full model (positive means the variant is worse)

```
            variant  n_files  rmse_settled  minus full model  ci_low  ci_high
0           scratch        8          3.40              0.01   -1.01     1.05
1           scratch       33          1.67              0.00   -0.34     0.34
2     scratch_small        8          3.38             -0.04   -1.34     1.34
3     scratch_small       33          2.05              0.38   -0.04     0.82
4        abl_linear        8          8.66              5.24    3.36     6.91
5        abl_linear       33          7.77              6.12    4.76     7.72
6    abl_no_encoder        8          2.34             -1.05   -2.26     0.07
7    abl_no_encoder       33          1.90              0.24   -0.32     0.79
8   abl_gru_encoder        8          2.87             -0.53   -1.96     0.80
9   abl_gru_encoder       33          1.64             -0.03   -0.43     0.38
10    abl_open_loop        8          2.30             -1.10   -2.42     0.19
11    abl_open_loop       33          1.24             -0.43   -1.00     0.02
```
