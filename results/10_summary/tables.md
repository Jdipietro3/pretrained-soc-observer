
### Corrupted inputs, RMSE, true start (%), mean and 95% interval over files and seeds

```
method    ekf  ekf_2rc  ekf_tsched  ekf_v2   fnn  fnn_v2  pretrained  pretrained_bb1  pretrained_bb2  pretrained_fixed  pretrained_head  pretrained_large  scratch  scratch_small
n_files                                                                                                                                                                          
1        8.76     8.53        7.49    9.03  8.82    9.57        3.57            3.29            3.70              4.00             2.22              3.36     8.83           8.39
2        3.79     3.01        3.00    3.77  7.01    9.20        3.06            2.95            2.42              2.70             2.42              2.39     7.55           6.72
4        3.57     2.39        2.66    2.89  4.78    4.86        1.99            1.85            1.86              1.94             1.76              1.25     3.23           3.56
8        3.23     1.84        3.24    3.07  2.69    3.01        1.43            1.39            1.27              1.62             1.73              1.12     1.73           1.80
48        NaN      NaN         NaN     NaN  2.01    2.28        0.86             NaN             NaN               NaN              NaN               NaN     1.07           1.09
```

### Same, temperature-balanced (each test temperature weighted equally)

```
method     ekf  ekf_2rc  ekf_tsched  ekf_v2    fnn  fnn_v2  pretrained  pretrained_bb1  pretrained_bb2  pretrained_fixed  pretrained_head  pretrained_large  scratch  scratch_small
n_files                                                                                                                                                                            
1        12.40    10.04        9.09   11.21  11.95   13.07        5.08            4.54            5.02              4.99             3.28              4.04    10.66          10.72
2         5.90     3.42        4.03    4.23   7.99    9.85        3.46            3.22            2.81              3.11             2.96              2.39     6.93           6.71
4         5.64     3.12        3.37    4.04   5.97    6.30        2.72            2.39            2.51              2.70             2.49              1.55     4.33           4.36
8         4.37     2.24        4.51    3.35   2.50    2.83        1.38            1.23            1.27              1.70             1.95              1.08     1.63           1.93
48         NaN      NaN         NaN     NaN   1.50    1.62        0.89             NaN             NaN               NaN              NaN               NaN     1.04           1.12
```

### Same, as interval

```
method             ekf        ekf_2rc     ekf_tsched        ekf_v2            fnn         fnn_v2    pretrained pretrained_bb1 pretrained_bb2 pretrained_fixed pretrained_head pretrained_large        scratch  scratch_small
n_files                                                                                                                                                                                                                     
1        3.35 to 18.62  2.88 to 18.56  3.26 to 15.21  2.99 to 18.8  5.59 to 12.49  6.51 to 12.78   2.3 to 5.18   2.25 to 4.51    2.52 to 4.9      2.66 to 5.8    1.36 to 3.63     2.45 to 4.23  5.67 to 13.15  5.53 to 11.72
2         2.53 to 5.51   1.91 to 4.47   2.42 to 3.78  2.59 to 5.11    4.2 to 10.4    5.4 to 13.1   1.9 to 4.24    1.97 to 3.9   1.71 to 3.41     1.73 to 3.88     1.32 to 3.6      1.5 to 3.38  4.22 to 11.31   4.23 to 9.46
4         2.29 to 5.33   1.46 to 4.11   2.14 to 3.23  1.86 to 4.19   3.18 to 7.31   3.09 to 7.44  1.25 to 3.15    1.2 to 2.91   1.19 to 3.01     1.27 to 3.04    1.14 to 2.81     0.91 to 1.79   1.85 to 5.25   2.07 to 6.09
8          2.4 to 4.25   1.36 to 2.34   2.35 to 4.51  2.35 to 3.88   2.15 to 3.28   2.37 to 3.87  1.15 to 1.76   1.11 to 1.71   1.07 to 1.49      1.35 to 1.9     1.3 to 2.27     0.96 to 1.28   1.44 to 2.08   1.47 to 2.21
48                 NaN            NaN            NaN           NaN   1.57 to 2.43   1.74 to 2.86  0.74 to 0.99            NaN            NaN              NaN             NaN              NaN    0.9 to 1.26   0.89 to 1.35
```

### Paired difference, RMSE, true start (percentage points; positive means pretrained is better)

```
    n_files                          vs  other minus pretrained  ci_low  ci_high  P(pretrained better)
0         1                         ekf                    5.19    0.13    14.79                  0.99
1         2                         ekf                    0.73   -0.97     2.24                  0.81
2         4                         ekf                    1.59    0.78     2.54                  1.00
3         8                         ekf                    1.80    0.96     2.68                  1.00
4         1                     ekf_2rc                    4.95   -0.97    14.33                  0.92
5         2                     ekf_2rc                   -0.05   -1.25     1.28                  0.45
6         4                     ekf_2rc                    0.40   -0.48     1.39                  0.81
7         8                     ekf_2rc                    0.41   -0.10     0.91                  0.95
8         1                  ekf_tsched                    3.91   -0.68    11.45                  0.88
9         2                  ekf_tsched                   -0.06   -1.23     1.10                  0.46
10        4                  ekf_tsched                    0.67   -0.23     1.37                  0.94
11        8                  ekf_tsched                    1.82    0.87     2.96                  1.00
12        1                      ekf_v2                    5.46   -0.69    15.07                  0.93
13        2                      ekf_v2                    0.71   -0.20     1.78                  0.93
14        4                      ekf_v2                    0.90    0.29     1.57                  1.00
15        8                      ekf_v2                    1.65    1.03     2.32                  1.00
16        1                         fnn                    5.25    2.96     8.41                  1.00
17        2                         fnn                    3.95    1.86     6.59                  1.00
18        4                         fnn                    2.80    1.48     4.30                  1.00
19        8                         fnn                    1.26    0.67     1.93                  1.00
20       48                         fnn                    1.15    0.74     1.58                  1.00
21        1                      fnn_v2                    6.00    3.97     8.02                  1.00
22        2                      fnn_v2                    6.14    3.35     8.92                  1.00
23        4                      fnn_v2                    2.88    1.55     4.61                  1.00
24        8                      fnn_v2                    1.59    0.96     2.34                  1.00
25       48                      fnn_v2                    1.42    0.90     1.96                  1.00
26        1              pretrained_bb1                   -0.29   -0.84     0.10                  0.09
27        2              pretrained_bb1                   -0.11   -0.67     0.38                  0.36
28        4              pretrained_bb1                   -0.13   -0.42     0.08                  0.14
29        8              pretrained_bb1                   -0.03   -0.24     0.18                  0.39
30        1              pretrained_bb2                    0.12   -0.30     0.48                  0.75
31        2              pretrained_bb2                   -0.64   -1.64     0.28                  0.08
32        4              pretrained_bb2                   -0.12   -0.39     0.13                  0.16
33        8              pretrained_bb2                   -0.15   -0.39     0.09                  0.10
34        1            pretrained_fixed                    0.43   -0.66     1.69                  0.74
35        2            pretrained_fixed                   -0.36   -1.06     0.36                  0.17
36        4            pretrained_fixed                   -0.04   -0.32     0.21                  0.39
37        8            pretrained_fixed                    0.19   -0.11     0.47                  0.89
38        1             pretrained_head                   -1.35   -2.27    -0.44                  0.00
39        2             pretrained_head                   -0.64   -1.38    -0.07                  0.01
40        4             pretrained_head                   -0.23   -0.60     0.15                  0.12
41        8             pretrained_head                    0.30   -0.04     0.67                  0.96
42        1            pretrained_large                   -0.21   -1.32     0.58                  0.34
43        2            pretrained_large                   -0.67   -1.44     0.07                  0.04
44        4            pretrained_large                   -0.73   -1.44    -0.31                  0.00
45        8            pretrained_large                   -0.31   -0.59    -0.05                  0.01
46        1                     scratch                    5.25    2.75     9.08                  1.00
47        2                     scratch                    4.49    2.08     7.31                  1.00
48        4                     scratch                    1.24    0.45     2.35                  1.00
49        8                     scratch                    0.30    0.04     0.53                  0.99
50       48                     scratch                    0.20    0.06     0.35                  1.00
51        1               scratch_small                    4.81    2.92     7.36                  1.00
52        2               scratch_small                    3.66    1.67     5.84                  1.00
53        4               scratch_small                    1.57    0.60     3.13                  1.00
54        8               scratch_small                    0.37   -0.01     0.78                  0.97
55       48               scratch_small                    0.23    0.08     0.40                  1.00
56        8         ekf_pool (no files)                    1.40    0.62     2.27                  1.00
57        8  ekf_tsched_pool (no files)                    1.28    0.61     2.13                  1.00
58        8      ekf_v2_pool (no files)                    1.67    0.98     2.39                  1.00
59        8     ekf_2rc_pool (no files)                    0.31   -0.15     0.81                  0.90
60        8        zero_shot (no files)                    1.96    0.74     3.65                  1.00
61        8              fnn (48 files)                    0.59    0.15     1.07                  1.00
62        8           fnn_v2 (48 files)                    0.85    0.29     1.43                  1.00
63        8          scratch (48 files)                   -0.36   -0.70    -0.07                  0.00
64        8     scratch_long (48 files)                   -0.56   -0.94    -0.28                  0.00
65        8    scratch_small (48 files)                   -0.33   -0.73    -0.03                  0.02
```

### Corrupted inputs, RMSE after 20 minutes, all three starts (%), mean and 95% interval over files and seeds

```
method    ekf  ekf_2rc  ekf_tsched  ekf_v2   fnn  fnn_v2  pretrained  pretrained_bb1  pretrained_bb2  pretrained_fixed  pretrained_head  pretrained_large  scratch  scratch_small
n_files                                                                                                                                                                          
1        9.16     8.56        7.49    8.92  8.87    9.32        3.89            3.50            4.04              4.37             2.47              3.52     9.14           7.94
2        3.35     2.99        2.17    3.43  6.72    9.02        3.32            3.26            2.61              3.03             2.76              2.54     8.07           7.15
4        3.06     2.36        1.89    2.40  4.87    4.80        2.21            2.05            2.08              2.20             1.95              1.34     3.33           3.62
8        2.41     2.00        2.36    2.65  2.54    2.92        1.56            1.52            1.36              1.82             1.90              1.22     1.90           1.86
48        NaN      NaN         NaN     NaN  2.07    2.31        0.89             NaN             NaN               NaN              NaN               NaN     1.15           1.11
```

### Same, temperature-balanced (each test temperature weighted equally)

```
method     ekf  ekf_2rc  ekf_tsched  ekf_v2    fnn  fnn_v2  pretrained  pretrained_bb1  pretrained_bb2  pretrained_fixed  pretrained_head  pretrained_large  scratch  scratch_small
n_files                                                                                                                                                                            
1        13.02     9.93        9.05   10.84  11.69   12.56        5.70            4.91            5.65              5.51             3.86              4.23    10.94           9.68
2         5.29     3.16        2.85    3.58   7.61    9.65        3.80            3.60            3.17              3.48             3.57              2.56     7.19           6.84
4         5.04     2.94        2.31    3.37   5.96    6.15        3.07            2.63            2.83              3.05             2.92              1.60     4.33           4.15
8         3.22     2.55        3.36    2.72   2.12    2.55        1.51            1.32            1.35              1.92             2.23              1.12     1.79           1.90
48         NaN      NaN         NaN     NaN   1.45    1.52        0.84             NaN             NaN               NaN              NaN               NaN     1.15           1.10
```

### Same, as interval

```
method            ekf        ekf_2rc    ekf_tsched         ekf_v2            fnn         fnn_v2    pretrained pretrained_bb1 pretrained_bb2 pretrained_fixed pretrained_head pretrained_large        scratch  scratch_small
n_files                                                                                                                                                                                                                    
1        2.96 to 20.7  2.94 to 18.41  2.7 to 16.33  2.87 to 18.74  5.45 to 13.04  6.55 to 12.16  2.41 to 5.93    2.39 to 4.9    2.71 to 5.5      2.9 to 6.47    1.31 to 4.19      2.53 to 4.5  5.41 to 14.21  5.53 to 10.44
2        1.95 to 5.11   1.87 to 4.38  1.57 to 2.92   2.39 to 4.61   4.31 to 9.07   5.51 to 12.5  1.94 to 4.61   2.23 to 4.38   1.85 to 3.78     1.92 to 4.32    1.38 to 4.29     1.59 to 3.58  4.34 to 12.23  4.56 to 10.13
4         1.58 to 5.1   1.44 to 3.94   1.44 to 2.5   1.65 to 3.45   3.31 to 7.28   2.98 to 7.14  1.34 to 3.65    1.3 to 3.29   1.25 to 3.52     1.43 to 3.54    1.18 to 3.16      0.9 to 1.92   2.01 to 5.13   2.31 to 5.78
8         1.7 to 3.29   1.49 to 2.54  1.66 to 3.31   2.06 to 3.31   2.09 to 3.18    2.32 to 3.7  1.19 to 1.97   1.18 to 1.93   1.12 to 1.61     1.51 to 2.17    1.37 to 2.61     1.03 to 1.41   1.54 to 2.33   1.52 to 2.21
48                NaN            NaN           NaN            NaN   1.62 to 2.56   1.75 to 2.91  0.74 to 1.04            NaN            NaN              NaN             NaN              NaN   0.97 to 1.36   0.89 to 1.39
```

### Paired difference, RMSE after 20 minutes, all three starts (percentage points; positive means pretrained is better)

```
    n_files                          vs  other minus pretrained  ci_low  ci_high  P(pretrained better)
0         1                         ekf                    5.27   -0.45    15.66                  0.92
1         2                         ekf                    0.03   -1.42     1.47                  0.53
2         4                         ekf                    0.85    0.03     1.91                  0.98
3         8                         ekf                    0.85    0.17     1.62                  0.99
4         1                     ekf_2rc                    4.67   -1.40    13.35                  0.87
5         2                     ekf_2rc                   -0.34   -1.74     1.21                  0.33
6         4                     ekf_2rc                    0.15   -1.00     1.23                  0.64
7         8                     ekf_2rc                    0.44   -0.13     1.06                  0.93
8         1                  ekf_tsched                    3.60   -1.76    12.47                  0.75
9         2                  ekf_tsched                   -1.16   -2.40     0.10                  0.04
10        4                  ekf_tsched                   -0.32   -1.54     0.67                  0.30
11        8                  ekf_tsched                    0.80   -0.01     1.68                  0.97
12        1                      ekf_v2                    5.03   -1.10    14.52                  0.90
13        2                      ekf_v2                    0.11   -0.90     1.14                  0.58
14        4                      ekf_v2                    0.19   -0.42     0.79                  0.72
15        8                      ekf_v2                    1.09    0.55     1.75                  1.00
16        1                         fnn                    4.98    2.64     9.17                  1.00
17        2                         fnn                    3.39    1.66     5.46                  1.00
18        4                         fnn                    2.65    1.44     4.25                  1.00
19        8                         fnn                    0.98    0.39     1.67                  1.00
20       48                         fnn                    1.18    0.76     1.65                  1.00
21        1                      fnn_v2                    5.43    3.81     7.57                  1.00
22        2                      fnn_v2                    5.70    3.11     8.19                  1.00
23        4                      fnn_v2                    2.59    1.43     3.93                  1.00
24        8                      fnn_v2                    1.36    0.78     2.14                  1.00
25       48                      fnn_v2                    1.42    0.89     1.96                  1.00
26        1              pretrained_bb1                   -0.39   -1.23     0.13                  0.11
27        2              pretrained_bb1                   -0.06   -0.63     0.49                  0.42
28        4              pretrained_bb1                   -0.16   -0.55     0.11                  0.18
29        8              pretrained_bb1                   -0.03   -0.32     0.25                  0.42
30        1              pretrained_bb2                    0.15   -0.41     0.58                  0.73
31        2              pretrained_bb2                   -0.71   -1.81     0.32                  0.09
32        4              pretrained_bb2                   -0.13   -0.47     0.19                  0.19
33        8              pretrained_bb2                   -0.19   -0.55     0.15                  0.13
34        1            pretrained_fixed                    0.47   -0.57     1.82                  0.77
35        2            pretrained_fixed                   -0.29   -0.99     0.49                  0.19
36        4            pretrained_fixed                   -0.01   -0.40     0.36                  0.48
37        8            pretrained_fixed                    0.27   -0.10     0.63                  0.92
38        1             pretrained_head                   -1.42   -2.33    -0.56                  0.00
39        2             pretrained_head                   -0.56   -1.30     0.12                  0.05
40        4             pretrained_head                   -0.26   -0.68     0.19                  0.12
41        8             pretrained_head                    0.34   -0.09     0.85                  0.94
42        1            pretrained_large                   -0.37   -1.70     0.59                  0.29
43        2            pretrained_large                   -0.78   -1.62     0.00                  0.03
44        4            pretrained_large                   -0.87   -1.80    -0.37                  0.00
45        8            pretrained_large                   -0.34   -0.70    -0.03                  0.01
46        1                     scratch                    5.25    2.42     9.59                  1.00
47        2                     scratch                    4.74    1.94     8.49                  1.00
48        4                     scratch                    1.12    0.38     1.88                  1.00
49        8                     scratch                    0.34    0.03     0.63                  0.99
50       48                     scratch                    0.26    0.09     0.43                  1.00
51        1               scratch_small                    4.05    2.39     5.84                  1.00
52        2               scratch_small                    3.83    1.80     6.16                  1.00
53        4               scratch_small                    1.41    0.52     2.49                  1.00
54        8               scratch_small                    0.31   -0.17     0.79                  0.90
55       48               scratch_small                    0.23    0.04     0.43                  0.99
56        8         ekf_pool (no files)                    0.49   -0.29     1.48                  0.86
57        8  ekf_tsched_pool (no files)                    0.24   -0.37     0.94                  0.76
58        8      ekf_v2_pool (no files)                    0.96    0.37     1.57                  1.00
59        8     ekf_2rc_pool (no files)                    0.37   -0.17     0.92                  0.90
60        8        zero_shot (no files)                    2.41    0.90     4.56                  1.00
61        8              fnn (48 files)                    0.51   -0.06     1.06                  0.96
62        8           fnn_v2 (48 files)                    0.75    0.15     1.40                  0.99
63        8          scratch (48 files)                   -0.41   -0.84    -0.06                  0.01
64        8     scratch_long (48 files)                   -0.58   -1.05    -0.19                  0.00
65        8    scratch_small (48 files)                   -0.44   -0.92    -0.04                  0.02
```

### Noise sweep, true start, RMSE (%); n_files -1 means no real training files

```
condition                            clean  noise_x0.5  corrupted  noise_x2
method                      n_files                                        
abl_gru_encoder              8        1.61        1.62       1.72      2.09
                             48       1.22        1.22       1.30      1.68
abl_linear                   8        7.54        7.53       7.54      7.57
                             48       6.70        6.70       6.69      6.70
abl_no_encoder               8        1.56        1.61       1.73      2.10
                             48       1.06        1.14       1.31      1.77
abl_open_loop                8        1.67        1.66       1.69      1.82
                             48       0.80        0.85       0.95      1.22
cc                          -1        0.05        0.58       1.15      2.31
ekf                          8        3.17        3.19       3.23      3.36
ekf_2rc                      8        1.66        1.69       1.84      2.40
ekf_2rc_pool                -1        1.70        1.65       1.74      2.35
ekf_pool                    -1        2.76        2.78       2.82      2.96
ekf_tsched                   8        3.01        3.17       3.24      3.66
ekf_tsched_pool             -1        2.56        2.58       2.70      3.26
ekf_v2                       8        3.08        3.08       3.07      3.27
ekf_v2_pool                 -1        3.22        3.15       3.10      3.25
fnn                          8        2.58        2.58       2.69      3.13
                             48       1.88        1.88       2.01      2.61
fnn_v2                       8        2.92        2.93       3.01      3.40
                             48       2.19        2.18       2.28      2.80
pretrained                   8        1.41        1.41       1.43      1.52
                             48       0.79        0.81       0.86      1.04
pretrained_bb1               8        1.36        1.36       1.39      1.50
pretrained_bb2               8        1.23        1.24       1.27      1.39
pretrained_c1000             8        1.19        1.19       1.22      1.35
pretrained_c10000            8        1.06        1.07       1.11      1.24
pretrained_c500              8        1.26        1.25       1.27      1.39
pretrained_c5000             8        1.06        1.09       1.14      1.29
pretrained_centered          8        1.20        1.18       1.18      1.28
pretrained_fixed             8        1.58        1.59       1.62      1.71
pretrained_gru_head          8        1.80        1.78       1.79      1.91
pretrained_gru_head_lr1e4    8        1.91        1.89       1.90      2.03
pretrained_head              8        1.67        1.69       1.73      1.85
pretrained_large             8        1.10        1.09       1.12      1.24
pretrained_large_s1          8        1.19        1.20       1.22      1.34
pretrained_large_s2          8        1.16        1.16       1.18      1.30
pretrained_long              48       0.79        0.80       0.84      0.99
pretrained_mi300x            8        1.41        1.41       1.43      1.52
pretrained_multichem         8        1.16        1.16       1.19      1.30
pretrained_multichem_no_nca  8        1.16        1.16       1.18      1.29
pretrained_small_tf          8        1.28        1.29       1.33      1.49
pretrained_small_tf_lr1e4    8        1.37        1.36       1.39      1.55
scratch                      8        1.70        1.70       1.73      1.85
                             48       0.93        0.98       1.07      1.33
scratch_gru_head             8        1.50        1.56       1.69      2.06
scratch_long                 48       0.78        0.81       0.86      1.00
scratch_mi300x               8        1.70        1.70       1.72      1.85
scratch_small                8        1.63        1.68       1.80      2.15
                             48       0.87        0.94       1.09      1.52
zero_shot                   -1        3.36        3.37       3.38      3.43
zero_shot_bb1               -1        2.80        2.81       2.84      2.93
zero_shot_bb2               -1        3.32        3.35       3.38      3.45
zero_shot_c1000             -1        2.81        2.83       2.86      2.95
zero_shot_c10000            -1        2.36        2.35       2.36      2.45
zero_shot_c500              -1        3.08        3.09       3.10      3.15
zero_shot_c5000             -1        2.48        2.49       2.51      2.60
zero_shot_centered          -1        3.06        2.97       2.90      2.85
zero_shot_fixed             -1        6.74        6.76       6.78      6.81
zero_shot_gru_head          -1        3.02        3.01       3.02      3.13
zero_shot_large             -1        2.67        2.69       2.72      2.80
zero_shot_large_s1          -1        3.03        3.06       3.09      3.15
zero_shot_large_s2          -1        2.93        2.92       2.93      3.02
zero_shot_multichem         -1        2.63        2.62       2.62      2.72
zero_shot_multichem_no_nca  -1        3.39        3.42       3.46      3.57
zero_shot_small_tf          -1        2.62        2.64       2.70      2.89
```

### 8 files, corrupted, true start: RMSE by ambient temperature (%)

```
method     abl_gru_encoder  abl_linear  abl_no_encoder  abl_open_loop    cc   ekf  ekf_2rc  ekf_2rc_pool  ekf_pool  ekf_tsched  ekf_tsched_pool  ekf_v2  ekf_v2_pool   fnn  fnn_v2  pretrained  pretrained_bb1  pretrained_bb2  pretrained_c1000  pretrained_c10000  pretrained_c500  pretrained_c5000  pretrained_centered  pretrained_fixed  pretrained_gru_head  pretrained_gru_head_lr1e4  pretrained_head  pretrained_large  pretrained_large_s1  pretrained_large_s2  pretrained_mi300x  pretrained_multichem  pretrained_multichem_no_nca  pretrained_small_tf  pretrained_small_tf_lr1e4  scratch  scratch_gru_head  scratch_mi300x  scratch_small  zero_shot  zero_shot_bb1  zero_shot_bb2  zero_shot_c1000  zero_shot_c10000  zero_shot_c500  zero_shot_c5000  zero_shot_centered  zero_shot_fixed  zero_shot_gru_head  zero_shot_large  zero_shot_large_s1  zero_shot_large_s2  zero_shot_multichem  zero_shot_multichem_no_nca  zero_shot_small_tf
ambient_c                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     
-20                   1.89       10.83            2.05           1.99  0.36  7.13     2.62          2.42      4.05        9.40             9.13    5.57         5.38  3.24    4.40        2.31            2.28            1.91              1.45               1.21             1.61              1.42                 1.46              2.98                 2.33                       3.43             4.12              1.14                 1.24                 1.48               2.31                  1.05                         1.09                 1.60                       2.14     1.95              1.95            1.95           2.67      14.28           7.71          11.44             5.30              3.80            7.96             4.52                9.00            15.58                7.82             2.21                3.72                5.74                 7.19                        7.98                6.15
-10                   1.95        6.49            2.61           2.40  1.20  7.02     3.18          2.20      7.64        5.76             3.01    4.23         4.33  2.73    3.05        1.42            1.37            1.91              1.37               1.44             1.41              1.79                 1.05              1.98                 2.48                       2.76             3.26              1.54                 1.30                 1.26               1.42                  1.56                         1.87                 2.28                       2.25     1.94              2.55            1.94           3.20       7.75           5.66           6.80             5.89              4.67            6.50             5.45                5.16            11.04                3.10             5.53                6.18                3.08                 3.60                        4.28                3.75
 0                    1.89        7.60            1.78           1.74  1.09  2.54     1.60          1.71      2.34        2.48             2.15    2.90         2.99  2.80    3.12        1.45            1.49            1.28              1.28               1.15             1.31              1.13                 1.24              1.57                 1.76                       1.77             1.60              1.14                 1.31                 1.22               1.45                  1.20                         1.19                 1.26                       1.32     1.78              1.66            1.78           1.72       2.23           2.11           2.51             2.32              1.94            2.42             1.99                2.40             6.18                2.62             2.39                2.66                2.60                 2.14                        3.13                2.33
 10                   1.34        8.15            1.59           1.18  0.80  3.29     1.67          1.66      2.30        3.28             2.29    3.07         4.09  2.45    2.70        1.62            0.88            1.15              1.08               0.91             1.12              1.01                 1.32              1.52                 1.76                       1.94             0.91              1.03                 1.02                 1.16               1.62                  1.30                         1.19                 1.48                       1.40     1.70              1.47            1.70           1.66       2.41           3.26           2.96             3.88              3.31            3.33             3.70                2.34             6.14                3.94             3.92                4.30                3.94                 2.62                        3.92                3.43
 25                   0.93        7.17            1.04           1.27  1.46  2.42     2.45          2.27      2.51        2.30             2.26    2.40         1.79  1.75    1.66        0.84            0.73            0.69              0.70               0.71             0.91              0.80                 0.65              1.01                 1.23                       1.24             0.81              0.79                 0.95                 0.84               0.84                  0.98                         0.93                 1.04                       0.94     1.24              1.10            1.24           1.21       2.55           2.75           2.47             2.47              2.22            2.42             2.15                1.86             4.04                2.24             2.69                2.94                2.73                 2.43                        2.45                1.86
 40                   0.70        4.39            0.84           1.14  2.69  3.83     1.90          0.43      2.95        3.84             2.96    1.95         1.03  2.03    2.06        0.62            0.64            0.69              0.89               0.79             0.93              0.70                 0.77              1.12                 1.56                       1.63             0.99              0.81                 0.65                 0.72               0.62                  0.89                         0.80                 1.02                       0.98     1.17              1.65            1.17           1.10       2.63           2.88           2.74             2.71              2.51            2.76             2.51                1.63             3.68                2.37             2.91                2.93                2.77                 2.57                        2.34                2.42
```

### Corrupted, all starts: worst error after 20 minutes (%). mean = average over traces; worst = each seed's worst of its 48 traces, median over seeds

```
                                     mean  worst
method                      n_files             
abl_gru_encoder              8        3.9    6.1
                             48       2.7    4.0
abl_linear                   8       13.4   23.4
                             48      12.2   20.1
abl_no_encoder               8        3.6    5.7
                             48       2.5    4.3
abl_open_loop                8        3.6    6.9
                             48       1.9    3.9
cc                          -1       14.4   24.5
ekf                          8        3.7    9.7
ekf_2rc                      8        2.7    6.0
ekf_2rc_pool                -1        2.6    5.6
ekf_pool                    -1        3.2    9.3
ekf_tsched                   8        3.6    8.3
ekf_tsched_pool             -1        2.9    8.2
ekf_v2                       8        4.1    8.8
ekf_v2_pool                 -1        4.2    8.5
fnn                          8        6.5    9.9
                             48       4.9    7.4
fnn_v2                       8        7.2   10.7
                             48       5.1    8.0
pretrained                   8        2.9    5.5
                             48       1.7    2.5
pretrained_bb1               8        2.9    5.2
pretrained_bb2               8        2.7    4.5
pretrained_c1000             8        2.5    3.9
pretrained_c10000            8        2.2    3.2
pretrained_c500              8        2.6    4.0
pretrained_c5000             8        2.4    3.4
pretrained_centered          8        2.4    4.1
pretrained_fixed             8        4.0    6.2
pretrained_gru_head          8        4.0    6.2
pretrained_gru_head_lr1e4    8        4.2    6.6
pretrained_head              8        3.6    8.9
pretrained_large             8        2.3    3.5
pretrained_large_s1          8        2.5    4.0
pretrained_large_s2          8        2.5    4.2
pretrained_long              48       1.8    2.7
pretrained_mi300x            8        2.9    5.5
pretrained_multichem         8        2.8    4.0
pretrained_multichem_no_nca  8        2.7    4.8
pretrained_small_tf          8        2.6    4.3
pretrained_small_tf_lr1e4    8        2.8    4.7
scratch                      8        3.9    6.2
                             48       2.4    4.3
scratch_gru_head             8        3.5    5.7
scratch_long                 48       1.9    3.0
scratch_mi300x               8        3.9    6.2
scratch_small                8        3.9    7.6
                             48       2.2    3.9
zero_shot                   -1        6.6   24.9
zero_shot_bb1               -1        5.7   13.5
zero_shot_bb2               -1        6.8   21.7
zero_shot_c1000             -1        5.0   10.4
zero_shot_c10000            -1        4.5   11.7
zero_shot_c500              -1        5.6   13.2
zero_shot_c5000             -1        4.8   15.3
zero_shot_centered          -1        5.8   14.5
zero_shot_fixed             -1       12.2   28.2
zero_shot_gru_head          -1        5.6   16.1
zero_shot_large             -1        4.5    7.4
zero_shot_large_s1          -1        5.2    7.7
zero_shot_large_s2          -1        5.3   13.3
zero_shot_multichem         -1        5.5   15.6
zero_shot_multichem_no_nca  -1        6.8   17.1
zero_shot_small_tf          -1        4.4    7.3
```

### Voltage-sensor offset of ±5 mV on top of the usual errors, and two more corruption draws: RMSE after 20 minutes, all starts (%)

```
                                     corruption_draw_2  corruption_draw_3  v_offset_+5mV  v_offset_-5mV  usual errors
method                      n_files                                                                                  
abl_gru_encoder              8                    1.95               1.84           2.09           1.83          1.91
                             48                   1.54               1.43           1.73           1.31          1.46
abl_linear                   8                    8.27               8.28           8.63           7.91          8.26
                             48                   7.44               7.48           7.83           7.08          7.45
abl_no_encoder               8                    1.74               1.64           1.89           1.85          1.82
                             48                   1.25               1.10           1.44           1.41          1.35
abl_open_loop                8                    1.94               1.95           1.92           1.90          1.86
                             48                   0.89               0.88           1.10           1.03          0.95
cc                          -1                   13.74              13.82          13.79          13.79         13.79
ekf                          8                    2.43               2.42           2.47           2.43          2.41
ekf_2rc                      8                    1.88               1.85           2.26           1.82          2.00
ekf_2rc_pool                -1                    1.89               1.79           2.23           1.70          1.92
ekf_pool                    -1                    2.22               2.00           2.29           1.90          2.05
ekf_tsched                   8                    2.10               2.20           2.30           2.50          2.36
ekf_tsched_pool             -1                    1.66               1.82           1.90           1.80          1.80
ekf_v2                       8                    2.93               2.78           2.94           2.42          2.65
ekf_v2_pool                 -1                    2.95               2.73           2.88           2.19          2.52
fnn                          8                    2.57               2.55           2.66           2.48          2.54
                             48                   2.16               1.98           2.24           1.99          2.07
fnn_v2                       8                    2.98               2.89           3.11           2.78          2.92
                             48                   2.41               2.24           2.50           2.20          2.31
pretrained                   8                    1.59               1.57           1.73           1.54          1.56
                             48                   0.87               0.86           1.06           0.97          0.89
pretrained_bb1               8                    1.50               1.46           1.64           1.56          1.52
pretrained_bb2               8                    1.33               1.31           1.44           1.46          1.36
pretrained_c1000             8                    1.32               1.35           1.43           1.37          1.32
pretrained_c10000            8                    1.15               1.20           1.25           1.31          1.19
pretrained_c500              8                    1.37               1.37           1.46           1.45          1.38
pretrained_c5000             8                    1.19               1.19           1.39           1.30          1.26
pretrained_centered          8                    1.31               1.34           1.34           1.38          1.27
pretrained_fixed             8                    1.79               1.78           1.91           1.86          1.82
pretrained_gru_head          8                    2.07               1.95           2.12           1.82          1.91
pretrained_gru_head_lr1e4    8                    2.17               2.07           2.20           1.94          2.01
pretrained_head              8                    1.85               1.84           1.90           2.03          1.90
pretrained_large             8                    1.24               1.26           1.36           1.24          1.22
pretrained_large_s1          8                    1.38               1.35           1.53           1.27          1.32
pretrained_large_s2          8                    1.30               1.30           1.41           1.32          1.27
pretrained_long              48                   0.95               0.97           1.12           0.96          0.93
pretrained_mi300x            8                    1.59               1.57           1.73           1.54          1.56
pretrained_multichem         8                    1.29               1.26           1.36           1.37          1.28
pretrained_multichem_no_nca  8                    1.30               1.31           1.35           1.46          1.31
pretrained_small_tf          8                    1.36               1.35           1.40           1.47          1.36
pretrained_small_tf_lr1e4    8                    1.46               1.49           1.47           1.54          1.43
scratch                      8                    1.94               1.89           2.07           1.84          1.90
                             48                   1.11               0.99           1.31           1.16          1.15
scratch_gru_head             8                    1.68               1.59           1.84           1.80          1.77
scratch_long                 48                   0.94               0.87           1.08           1.07          0.97
scratch_mi300x               8                    1.94               1.89           2.07           1.84          1.90
scratch_small                8                    1.80               1.68           1.96           1.86          1.86
                             48                   1.06               0.92           1.26           1.14          1.11
zero_shot                   -1                    3.81               3.98           3.53           4.44          3.97
zero_shot_bb1               -1                    3.02               3.20           2.74           3.66          3.18
zero_shot_bb2               -1                    3.83               3.92           3.48           4.40          3.93
zero_shot_c1000             -1                    2.88               3.15           2.70           3.66          3.17
zero_shot_c10000            -1                    2.51               2.78           2.31           2.96          2.60
zero_shot_c500              -1                    3.22               3.49           3.01           4.00          3.49
zero_shot_c5000             -1                    2.66               2.84           2.47           3.13          2.77
zero_shot_centered          -1                    3.90               3.66           3.73           3.27          3.46
zero_shot_fixed             -1                    7.44               7.52           7.10           7.98          7.54
zero_shot_gru_head          -1                    3.09               3.32           2.85           3.31          3.05
zero_shot_large             -1                    2.60               2.82           2.43           3.36          2.88
zero_shot_large_s1          -1                    3.04               3.22           2.82           3.66          3.23
zero_shot_large_s2          -1                    3.26               3.41           2.82           3.66          3.22
zero_shot_multichem         -1                    2.94               3.06           2.73           3.17          2.90
zero_shot_multichem_no_nca  -1                    3.83               3.99           3.62           4.29          3.95
zero_shot_small_tf          -1                    2.22               2.57           2.16           2.87          2.49
```

### Only the 25 °C OCV table at test time, all methods: RMSE after 20 minutes, all starts (%)

```
                                     corrupted  usual errors
method                      n_files                         
abl_gru_encoder              8            1.78          1.91
                             48           1.36          1.46
abl_linear                   8            7.69          8.26
                             48           6.84          7.45
abl_no_encoder               8            2.15          1.82
                             48           1.86          1.35
abl_open_loop                8            2.41          1.86
                             48           1.85          0.95
cc                          -1           13.79         13.79
ekf                          8            2.54          2.41
ekf_2rc                      8            2.06          2.00
ekf_2rc_pool                -1            1.94          1.92
ekf_pool                    -1            2.03          2.05
ekf_tsched                   8            2.76          2.36
ekf_tsched_pool             -1            2.02          1.80
ekf_v2                       8            2.51          2.65
ekf_v2_pool                 -1            2.23          2.52
fnn                          8            2.54          2.54
                             48           2.07          2.07
fnn_v2                       8            2.92          2.92
                             48           2.31          2.31
pretrained                   8            1.69          1.56
                             48           1.39          0.89
pretrained_bb1               8            1.76          1.52
pretrained_bb2               8            1.81          1.36
pretrained_c1000             8            1.50          1.32
pretrained_c10000            8            1.61          1.19
pretrained_c500              8            1.59          1.38
pretrained_c5000             8            1.48          1.26
pretrained_centered          8            1.56          1.27
pretrained_fixed             8            1.96          1.82
pretrained_gru_head          8            1.64          1.91
pretrained_gru_head_lr1e4    8            1.73          2.01
pretrained_head              8            2.28          1.90
pretrained_large             8            1.41          1.22
pretrained_large_s1          8            1.41          1.32
pretrained_large_s2          8            1.53          1.27
pretrained_long              48           1.24          0.93
pretrained_mi300x            8            1.69          1.56
pretrained_multichem         8            1.68          1.28
pretrained_multichem_no_nca  8            1.83          1.31
pretrained_small_tf          8            1.81          1.36
pretrained_small_tf_lr1e4    8            1.84          1.43
scratch                      8            1.90          1.90
                             48           1.63          1.15
scratch_gru_head             8            2.12          1.77
scratch_long                 48           1.58          0.97
scratch_mi300x               8            1.90          1.90
scratch_small                8            2.18          1.86
                             48           1.67          1.11
zero_shot                   -1            5.35          3.97
zero_shot_bb1               -1            4.40          3.18
zero_shot_bb2               -1            5.36          3.93
zero_shot_c1000             -1            4.36          3.17
zero_shot_c10000            -1            3.30          2.60
zero_shot_c500              -1            4.77          3.49
zero_shot_c5000             -1            3.48          2.77
zero_shot_centered          -1            3.00          3.46
zero_shot_fixed             -1            9.19          7.54
zero_shot_gru_head          -1            3.36          3.05
zero_shot_large             -1            3.94          2.88
zero_shot_large_s1          -1            4.17          3.23
zero_shot_large_s2          -1            4.17          3.22
zero_shot_multichem         -1            3.47          2.90
zero_shot_multichem_no_nca  -1            4.67          3.95
zero_shot_small_tf          -1            3.30          2.49
```

### Three pretraining seeds: RMSE after 20 minutes, all starts (%); positive difference means the backbone average beats scratch

```
   n_files  backbone 0  backbone 1  backbone 2  average  scratch  scratch minus average  ci_low  ci_high
0        1        3.89        3.50        4.04     3.81     9.14                   5.33    2.52     9.40
1        2        3.32        3.26        2.61     3.07     8.07                   5.00    1.78     8.77
2        4        2.21        2.05        2.08     2.11     3.33                   1.22    0.49     1.98
3        8        1.56        1.52        1.36     1.48     1.90                   0.42    0.18     0.69
```

### Ablations, from scratch: RMSE after 20 minutes, all starts (%), and difference from the full model (positive means the variant is worse)

```
            variant  n_files  rmse_settled  temperature_balanced  minus full model  ci_low  ci_high
0           scratch        8          1.90                  1.79              0.00    0.00     0.00
1           scratch       48          1.15                  1.15              0.00    0.00     0.00
2     scratch_small        8          1.86                  1.90             -0.04   -0.51     0.37
3     scratch_small       48          1.11                  1.10             -0.03   -0.19     0.11
4        abl_linear        8          8.26                  8.34              6.37    5.70     7.09
5        abl_linear       48          7.45                  7.74              6.30    5.50     7.21
6    abl_no_encoder        8          1.82                  1.65             -0.08   -0.27     0.15
7    abl_no_encoder       48          1.35                  1.29              0.20    0.01     0.41
8   abl_gru_encoder        8          1.91                  1.57              0.01   -0.22     0.25
9   abl_gru_encoder       48          1.46                  1.18              0.31    0.03     0.63
10    abl_open_loop        8          1.86                  1.66             -0.04   -0.20     0.12
11    abl_open_loop       48          0.95                  1.02             -0.20   -0.32    -0.08
```
