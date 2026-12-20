
### Corrupted inputs, RMSE, true start (%), mean and 95% interval over files and seeds

```
method    ekf  ekf_tsched   fnn  pretrained  pretrained_fixed  scratch
n_files                                                               
1        8.76        7.49  8.82        3.57              4.00     8.83
2        3.79        3.00  7.01        3.06              2.70     7.55
4        3.57        2.66  4.78        1.99              1.94     3.23
8        3.23        3.24  2.69        1.43              1.62     1.73
48        NaN         NaN  2.01         NaN               NaN      NaN
```

### Same, as interval

```
method             ekf     ekf_tsched            fnn    pretrained pretrained_fixed        scratch
n_files                                                                                           
1        3.35 to 18.62  3.27 to 15.96  5.42 to 12.73  2.24 to 5.21     2.64 to 5.84   5.4 to 13.18
2         2.53 to 5.51   2.42 to 3.75  4.22 to 10.01  1.79 to 4.22     1.73 to 3.94  4.17 to 11.32
4         2.29 to 5.33   2.14 to 3.27   3.16 to 7.47  1.26 to 3.07     1.27 to 3.06   1.87 to 5.28
8          2.4 to 4.25   2.35 to 4.38    2.17 to 3.3  1.15 to 1.75     1.36 to 1.89   1.45 to 2.08
48                 NaN            NaN   1.58 to 2.45           NaN              NaN            NaN
```

### Paired difference, RMSE, true start (percentage points; positive means pretrained is better)

```
    n_files                vs  other minus pretrained  ci_low  ci_high  P(pretrained better)
0         1               ekf                    5.19    0.05    13.92                  0.98
1         2               ekf                    0.73   -0.91     2.24                  0.81
2         4               ekf                    1.59    0.81     2.53                  1.00
3         8               ekf                    1.80    0.99     2.66                  1.00
4         1        ekf_tsched                    3.91   -0.68    11.76                  0.88
5         2        ekf_tsched                   -0.06   -1.30     1.09                  0.45
6         4        ekf_tsched                    0.67   -0.18     1.35                  0.95
7         8        ekf_tsched                    1.82    0.92     2.93                  1.00
8         1               fnn                    5.25    3.01     8.41                  1.00
9         2               fnn                    3.95    1.86     6.60                  1.00
10        4               fnn                    2.80    1.54     4.42                  1.00
11        8               fnn                    1.26    0.65     1.89                  1.00
12        1  pretrained_fixed                    0.43   -0.65     1.77                  0.74
13        2  pretrained_fixed                   -0.36   -1.03     0.40                  0.18
14        4  pretrained_fixed                   -0.04   -0.35     0.20                  0.38
15        8  pretrained_fixed                    0.19   -0.10     0.46                  0.90
16        1           scratch                    5.25    2.69     9.06                  1.00
17        2           scratch                    4.49    2.24     7.35                  1.00
18        4           scratch                    1.24    0.44     2.30                  1.00
19        8           scratch                    0.30    0.04     0.52                  0.99
```

### Corrupted inputs, RMSE after 20 minutes, all three starts (%), mean and 95% interval over files and seeds

```
method    ekf  ekf_tsched   fnn  pretrained  pretrained_fixed  scratch
n_files                                                               
1        9.16        7.49  8.87        3.89              4.37     9.14
2        3.35        2.17  6.72        3.32              3.03     8.07
4        3.06        1.89  4.87        2.21              2.20     3.33
8        2.41        2.36  2.54        1.56              1.82     1.90
48        NaN         NaN  2.07         NaN               NaN      NaN
```

### Same, as interval

```
method             ekf    ekf_tsched            fnn    pretrained pretrained_fixed        scratch
n_files                                                                                          
1        2.92 to 19.45  2.7 to 16.89  5.37 to 12.95   2.39 to 5.8     2.92 to 6.48  5.65 to 13.67
2         2.01 to 5.16  1.55 to 2.97   4.46 to 9.04  1.88 to 4.62     1.85 to 4.34  4.15 to 12.54
4         1.63 to 5.43  1.44 to 2.51   3.22 to 7.09  1.32 to 3.53      1.41 to 3.5    1.98 to 5.1
8          1.7 to 3.27  1.65 to 3.25   2.07 to 3.14   1.2 to 1.99     1.51 to 2.17   1.56 to 2.32
48                 NaN           NaN   1.61 to 2.58           NaN              NaN            NaN
```

### Paired difference, RMSE after 20 minutes, all three starts (percentage points; positive means pretrained is better)

```
    n_files                vs  other minus pretrained  ci_low  ci_high  P(pretrained better)
0         1               ekf                    5.27   -0.52    15.72                  0.93
1         2               ekf                    0.03   -1.47     1.52                  0.52
2         4               ekf                    0.85   -0.01     1.89                  0.97
3         8               ekf                    0.85    0.17     1.59                  0.99
4         1        ekf_tsched                    3.60   -1.69    12.23                  0.76
5         2        ekf_tsched                   -1.16   -2.43     0.05                  0.03
6         4        ekf_tsched                   -0.32   -1.67     0.63                  0.28
7         8        ekf_tsched                    0.80   -0.05     1.71                  0.97
8         1               fnn                    4.98    2.63     9.10                  1.00
9         2               fnn                    3.39    1.68     5.37                  1.00
10        4               fnn                    2.65    1.36     4.19                  1.00
11        8               fnn                    0.98    0.39     1.69                  1.00
12        1  pretrained_fixed                    0.47   -0.54     1.80                  0.76
13        2  pretrained_fixed                   -0.29   -1.01     0.46                  0.22
14        4  pretrained_fixed                   -0.01   -0.40     0.35                  0.46
15        8  pretrained_fixed                    0.27   -0.10     0.64                  0.93
16        1           scratch                    5.25    2.46     9.39                  1.00
17        2           scratch                    4.74    1.90     8.23                  1.00
18        4           scratch                    1.12    0.41     1.91                  1.00
19        8           scratch                    0.34    0.01     0.64                  0.98
```

### Noise sweep, true start, RMSE (%); n_files -1 means no real training files

```
condition                 clean  noise_x0.5  corrupted  noise_x2
method           n_files                                        
cc               -1        0.05        0.58       1.15      2.31
ekf               8        3.17        3.19       3.23      3.36
ekf_pool         -1        2.76        2.78       2.82      2.96
ekf_tsched        8        3.01        3.17       3.24      3.66
ekf_tsched_pool  -1        2.56        2.58       2.70      3.26
fnn               8        2.58        2.58       2.69      3.13
                  48       1.88        1.88       2.01      2.61
pretrained        8        1.41        1.41       1.43      1.52
pretrained_fixed  8        1.58        1.59       1.62      1.71
scratch           8        1.70        1.70       1.73      1.85
zero_shot        -1        3.36        3.37       3.38      3.43
zero_shot_fixed  -1        6.74        6.76       6.78      6.81
```

### 8 files, corrupted, true start: RMSE by ambient temperature (%)

```
method       cc   ekf  ekf_pool  ekf_tsched  ekf_tsched_pool   fnn  pretrained  pretrained_fixed  scratch  zero_shot  zero_shot_fixed
ambient_c                                                                                                                            
-20        0.36  7.13      4.05        9.40             9.13  3.24        2.31              2.98     1.95      14.28            15.58
-10        1.20  7.02      7.64        5.76             3.01  2.73        1.42              1.98     1.94       7.75            11.04
 0         1.09  2.54      2.34        2.48             2.15  2.80        1.45              1.57     1.78       2.23             6.18
 10        0.80  3.29      2.30        3.28             2.29  2.45        1.62              1.52     1.70       2.41             6.14
 25        1.46  2.42      2.51        2.30             2.26  1.75        0.84              1.01     1.24       2.55             4.04
 40        2.69  3.83      2.95        3.84             2.96  2.03        0.62              1.12     1.17       2.63             3.68
```

### 8 files, corrupted, all starts: worst error after 20 minutes (%)

```
                  mean   max
method                      
cc                14.4  24.5
ekf                3.7  12.1
ekf_pool           3.2   9.3
ekf_tsched         3.6  17.1
ekf_tsched_pool    2.9   8.2
fnn                6.5  13.4
pretrained         2.9   6.5
pretrained_fixed   4.0   7.9
scratch            3.9   8.7
zero_shot          6.6  24.9
zero_shot_fixed   12.2  28.2
```
