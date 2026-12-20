# Simulated-data scaling and hardware check (post hoc)

### hg2: RMSE after 20 minutes, all starts (%), by simulated cells in pretraining. Differences are against the 200-cell backbone and against scratch on the same files (negative means better)

```
             backbone  sim_cells  n_files  rmse_settled  minus 200-cell  ci_low  ci_high  minus scratch  scratch ci_low  scratch ci_high
0          pretrained        200        1          3.89            0.01   -0.72     0.79          -5.18           -9.14            -2.08
1          pretrained        200        2          3.32           -0.00   -1.43     1.43          -4.74           -9.11            -0.80
2          pretrained        200        4          2.21            0.00   -0.77     0.83          -1.07           -2.37             0.21
3          pretrained        200        8          1.56            0.00   -0.40     0.43          -0.34           -0.82             0.18
4     pretrained_c500        500        1          3.97            0.07   -1.12     1.22          -5.16           -9.53            -1.84
5     pretrained_c500        500        2          3.21           -0.12   -1.50     1.43          -4.88           -9.41            -1.10
6     pretrained_c500        500        4          1.81           -0.42   -1.32     0.36          -1.56           -3.04            -0.36
7     pretrained_c500        500        8          1.38           -0.18   -0.56     0.14          -0.52           -0.92            -0.17
8    pretrained_c1000       1000        1          3.67           -0.22   -1.41     0.98          -5.49           -9.89            -2.20
9    pretrained_c1000       1000        2          3.07           -0.26   -1.71     1.18          -5.09           -9.43            -1.24
10   pretrained_c1000       1000        4          1.62           -0.60   -1.66     0.16          -1.74           -3.33            -0.53
11   pretrained_c1000       1000        8          1.32           -0.24   -0.62     0.09          -0.59           -0.99            -0.21
12   pretrained_large       2000        1          3.52           -0.38   -1.84     0.95          -5.62          -10.03            -2.14
13   pretrained_large       2000        2          2.54           -0.76   -2.20     0.72          -5.55           -9.70            -1.55
14   pretrained_large       2000        4          1.34           -0.88   -1.97    -0.18          -2.00           -3.61            -0.78
15   pretrained_large       2000        8          1.22           -0.34   -0.73    -0.01          -0.68           -1.09            -0.32
16   pretrained_c5000       5000        1          3.73           -0.18   -1.51     1.04          -5.44          -10.00            -2.14
17   pretrained_c5000       5000        2          2.81           -0.51   -1.90     0.96          -5.35           -9.62            -1.57
18   pretrained_c5000       5000        4          1.46           -0.75   -1.87    -0.04          -1.85           -3.47            -0.68
19   pretrained_c5000       5000        8          1.26           -0.29   -0.70     0.04          -0.65           -1.06            -0.28
20  pretrained_c10000      10000        1          3.49           -0.42   -2.02     1.00          -5.64          -10.12            -2.37
21  pretrained_c10000      10000        2          2.63           -0.67   -1.99     0.76          -5.40           -9.56            -1.57
22  pretrained_c10000      10000        4          1.39           -0.80   -1.74    -0.15          -1.96           -3.57            -0.75
23  pretrained_c10000      10000        8          1.19           -0.37   -0.83     0.06          -0.71           -1.16            -0.26
24          zero_shot        200        0          3.97             NaN     NaN      NaN            NaN             NaN              NaN
25     zero_shot_c500        500        0          3.49             NaN     NaN      NaN            NaN             NaN              NaN
26    zero_shot_c1000       1000        0          3.17             NaN     NaN      NaN            NaN             NaN              NaN
27    zero_shot_large       2000        0          2.88             NaN     NaN      NaN            NaN             NaN              NaN
28    zero_shot_c5000       5000        0          2.77             NaN     NaN      NaN            NaN             NaN              NaN
29   zero_shot_c10000      10000        0          2.60             NaN     NaN      NaN            NaN             NaN              NaN
```

### hg2: one chemistry or six, RMSE after 20 minutes, all starts (%). Differences against the NMC811 backbone with the same 2000 cells (negative means better)

```
                       backbone  n_files  rmse_settled  minus NMC811-2000  ci_low  ci_high  minus scratch
0                    pretrained        1          3.89               0.36   -0.98     1.90          -5.25
1                    pretrained        2          3.32               0.75   -0.78     2.16          -4.74
2                    pretrained        4          2.21               0.87    0.17     2.03          -1.12
3                    pretrained        8          1.56               0.34    0.01     0.77          -0.34
4              pretrained_large        1          3.52              -0.01   -1.09     1.07          -5.62
5              pretrained_large        2          2.54               0.00   -1.24     1.31          -5.52
6              pretrained_large        4          1.34              -0.01   -0.51     0.49          -1.99
7              pretrained_large        8          1.22              -0.00   -0.18     0.17          -0.68
8          pretrained_multichem        1          3.41              -0.11   -0.91     0.74          -5.73
9          pretrained_multichem        2          2.36              -0.18   -1.29     0.78          -5.71
10         pretrained_multichem        4          1.58               0.24   -0.29     0.76          -1.76
11         pretrained_multichem        8          1.28               0.07   -0.14     0.28          -0.62
12  pretrained_multichem_no_nca        1          3.27              -0.24   -1.17     0.71          -5.87
13  pretrained_multichem_no_nca        2          2.11              -0.45   -1.53     0.48          -5.96
14  pretrained_multichem_no_nca        4          1.62               0.28   -0.24     0.88          -1.71
15  pretrained_multichem_no_nca        8          1.31               0.10   -0.17     0.42          -0.58
16                    zero_shot        0          3.97                NaN     NaN      NaN            NaN
17              zero_shot_large        0          2.88                NaN     NaN      NaN            NaN
18          zero_shot_multichem        0          2.90                NaN     NaN      NaN            NaN
19   zero_shot_multichem_no_nca        0          3.95                NaN     NaN      NaN            NaN
```

### hg2: small models pretrained on 2000 simulated cells against the same models from scratch, RMSE after 20 minutes (%). Gain is scratch minus pretrained (positive means pretraining helps)

```
                 model  n_files  pretrained  from scratch  pretraining gain  ci_low  ci_high  big pretrained (2000 cells)
0  pretrained_gru_head        1        2.44          7.32              4.81    2.60     7.35                         3.52
1  pretrained_gru_head        2        2.46          6.33              3.80    0.27     7.74                         2.54
2  pretrained_gru_head        4        1.75          3.05              1.31    0.09     3.10                         1.34
3  pretrained_gru_head        8        1.91          1.77             -0.15   -0.52     0.22                         1.22
4  pretrained_small_tf        1        2.74          7.94              5.22    2.87     7.53                         3.52
5  pretrained_small_tf        2        2.09          7.15              5.10    2.57     7.95                         2.54
6  pretrained_small_tf        4        1.36          3.62              2.28    1.00     4.21                         1.34
7  pretrained_small_tf        8        1.36          1.86              0.51    0.04     0.93                         1.22
```

### hg2: 10x simulated data on three pretraining seeds each, RMSE after 20 minutes (%); difference is 2000 minus 200 cells, negative means more data helps

```
   n_files  200 cells (3 backbones)  2000 cells (3 backbones)  difference  ci_low  ci_high
0        1                     3.81                      3.36       -0.44   -1.53     0.53
1        2                     3.07                      2.54       -0.54   -1.31     0.27
2        4                     2.11                      1.45       -0.65   -1.41    -0.15
3        8                     1.48                      1.27       -0.21   -0.44    -0.02
4        0                     3.69                      3.11         NaN     NaN      NaN
```

### hg2: controls, RMSE after 20 minutes (%); difference is first minus second, negative means the first is better

```
                                       comparison  n_files  rmse  reference  difference  ci_low  ci_high
0     NMC811 prior centred on 1 vs shifted to HG2        1  2.73       3.52       -0.81   -1.82     0.16
1     NMC811 prior centred on 1 vs shifted to HG2        2  2.14       2.54       -0.40   -1.50     0.77
2     NMC811 prior centred on 1 vs shifted to HG2        4  1.23       1.34       -0.11   -0.73     0.37
3     NMC811 prior centred on 1 vs shifted to HG2        8  1.27       1.22        0.05   -0.20     0.32
4   six chemistries vs NMC811, same centred prior        1  3.41       2.73        0.67   -0.00     1.35
5   six chemistries vs NMC811, same centred prior        2  2.36       2.14        0.24   -0.66     1.09
6   six chemistries vs NMC811, same centred prior        4  1.58       1.23        0.35   -0.13     0.93
7   six chemistries vs NMC811, same centred prior        8  1.28       1.27        0.01   -0.27     0.27
8     five (no NCA) vs NMC811, same centred prior        1  3.27       2.73        0.55   -0.25     1.33
9     five (no NCA) vs NMC811, same centred prior        2  2.11       2.14       -0.04   -0.92     0.81
10    five (no NCA) vs NMC811, same centred prior        4  1.62       1.23        0.40   -0.10     1.03
11    five (no NCA) vs NMC811, same centred prior        8  1.31       1.27        0.04   -0.30     0.39
12                       NCA included vs left out        1  3.41       3.27        0.13   -0.45     0.78
13                       NCA included vs left out        2  2.36       2.11        0.27   -0.37     0.87
14                       NCA included vs left out        4  1.58       1.62       -0.04   -0.56     0.44
15                       NCA included vs left out        8  1.28       1.31       -0.03   -0.37     0.23
16            GRU head fine-tuned at 1e-4 vs 3e-4        1  2.42       2.44       -0.01   -0.90     0.81
17            GRU head fine-tuned at 1e-4 vs 3e-4        2  2.33       2.46       -0.13   -0.78     0.55
18            GRU head fine-tuned at 1e-4 vs 3e-4        4  1.85       1.75        0.11   -0.25     0.56
19            GRU head fine-tuned at 1e-4 vs 3e-4        8  2.01       1.91        0.10   -0.18     0.41
20              small transformer at 1e-4 vs 3e-4        1  1.77       2.74       -0.95   -1.63    -0.28
21              small transformer at 1e-4 vs 3e-4        2  1.98       2.09       -0.13   -1.03     0.85
22              small transformer at 1e-4 vs 3e-4        4  1.41       1.36        0.05   -0.38     0.46
23              small transformer at 1e-4 vs 3e-4        8  1.43       1.36        0.07   -0.36     0.50
```

### HG2: 05's fine-tunes on the laptop against the same runs repeated on the MI300X, RMSE after 20 minutes (%)

```
       method  n_files  laptop  MI300X  difference  ci_low  ci_high
0  pretrained        1    3.89    3.89       -0.00   -0.80     0.75
1  pretrained        2    3.32    3.32        0.03   -1.39     1.50
2  pretrained        4    2.21    2.21       -0.01   -0.78     0.83
3  pretrained        8    1.56    1.56        0.00   -0.40     0.40
4     scratch        1    9.14    9.13       -0.01   -5.40     5.48
5     scratch        2    8.07    8.06        0.03   -5.38     5.59
6     scratch        4    3.33    3.33        0.03   -1.64     1.70
7     scratch        8    1.90    1.90       -0.01   -0.52     0.47
```

### HG2: the pretraining gain on each machine (%)

```
  machine  n_files  scratch minus pretrained  ci_low  ci_high
0  laptop        1                      5.21    2.08     9.61
1  MI300X        1                      5.21    2.17     9.63
2  laptop        2                      4.68    0.94     8.97
3  MI300X        2                      4.79    0.87     8.95
4  laptop        4                      1.12   -0.18     2.49
5  MI300X        4                      1.13   -0.21     2.49
6  laptop        8                      0.33   -0.17     0.82
7  MI300X        8                      0.34   -0.18     0.84
```

### panasonic: RMSE after 20 minutes, all starts (%), by simulated cells in pretraining. Differences are against the 200-cell backbone and against scratch on the same files (negative means better)

```
             backbone  sim_cells  n_files  rmse_settled  minus 200-cell  ci_low  ci_high  minus scratch  scratch ci_low  scratch ci_high
0          pretrained        200        1          9.21           -0.02   -3.20     3.29          -5.12          -11.62             0.29
1          pretrained        200        2          5.47            0.00   -2.22     2.13          -3.00           -6.80             0.46
2          pretrained        200        4          3.78           -0.02   -1.53     1.47          -1.02           -2.40             0.54
3          pretrained        200        8          2.56           -0.00   -0.97     1.02          -0.87           -2.15             0.24
4     pretrained_c500        500        1          7.16           -2.10   -5.35     0.61          -7.20          -13.96            -2.24
5     pretrained_c500        500        2          4.21           -1.24   -3.18     0.76          -4.13           -7.90            -0.66
6     pretrained_c500        500        4          3.09           -0.71   -2.44     0.48          -1.74           -3.11            -0.61
7     pretrained_c500        500        8          2.27           -0.29   -1.34     0.72          -1.15           -2.28            -0.16
8    pretrained_c1000       1000        1          6.95           -2.30   -5.55     0.56          -7.36          -14.02            -2.62
9    pretrained_c1000       1000        2          3.60           -1.89   -3.74    -0.20          -4.82           -8.49            -1.66
10   pretrained_c1000       1000        4          2.74           -1.06   -2.76     0.05          -2.10           -3.33            -1.04
11   pretrained_c1000       1000        8          2.02           -0.53   -1.40     0.25          -1.38           -2.50            -0.54
12   pretrained_large       2000        1          7.66           -1.65   -4.97     1.40          -6.62          -13.05            -1.82
13   pretrained_large       2000        2          3.86           -1.65   -3.53    -0.14          -4.60           -8.40            -1.35
14   pretrained_large       2000        4          2.88           -0.90   -2.43     0.21          -1.92           -3.13            -0.85
15   pretrained_large       2000        8          2.01           -0.56   -1.44     0.25          -1.40           -2.41            -0.55
16   pretrained_c5000       5000        1          7.08           -2.19   -5.45     0.62          -7.27          -14.22            -2.45
17   pretrained_c5000       5000        2          3.78           -1.69   -3.39    -0.16          -4.62           -8.38            -1.33
18   pretrained_c5000       5000        4          3.01           -0.77   -2.34     0.36          -1.80           -3.04            -0.58
19   pretrained_c5000       5000        8          2.11           -0.45   -1.31     0.34          -1.27           -2.40            -0.46
20  pretrained_c10000      10000        1          6.88           -2.33   -5.42     0.58          -7.40          -13.85            -2.83
21  pretrained_c10000      10000        2          3.69           -1.75   -3.66    -0.21          -4.66           -8.49            -1.50
22  pretrained_c10000      10000        4          2.89           -0.89   -2.37     0.17          -1.92           -3.23            -0.83
23  pretrained_c10000      10000        8          2.10           -0.45   -1.32     0.32          -1.30           -2.40            -0.42
24          zero_shot        200        0         13.36             NaN     NaN      NaN            NaN             NaN              NaN
25     zero_shot_c500        500        0         11.20             NaN     NaN      NaN            NaN             NaN              NaN
26    zero_shot_c1000       1000        0         10.57             NaN     NaN      NaN            NaN             NaN              NaN
27    zero_shot_large       2000        0         11.04             NaN     NaN      NaN            NaN             NaN              NaN
28    zero_shot_c5000       5000        0          9.65             NaN     NaN      NaN            NaN             NaN              NaN
29   zero_shot_c10000      10000        0          9.66             NaN     NaN      NaN            NaN             NaN              NaN
```

### panasonic: one chemistry or six, RMSE after 20 minutes, all starts (%). Differences against the NMC811 backbone with the same 2000 cells (negative means better)

```
                       backbone  n_files  rmse_settled  minus NMC811-2000  ci_low  ci_high  minus scratch
0                    pretrained        1          9.21               1.58   -1.28     4.64          -5.09
1                    pretrained        2          5.47               1.61    0.12     3.42          -2.93
2                    pretrained        4          3.78               0.89   -0.21     2.53          -1.03
3                    pretrained        8          2.56               0.55   -0.29     1.45          -0.84
4              pretrained_large        1          7.66               0.01   -2.64     2.57          -6.65
5              pretrained_large        2          3.86               0.01   -0.89     0.89          -4.54
6              pretrained_large        4          2.88              -0.01   -0.96     0.82          -1.93
7              pretrained_large        8          2.01              -0.00   -0.54     0.59          -1.39
8          pretrained_multichem        1          6.54              -1.09   -4.24     1.96          -7.76
9          pretrained_multichem        2          4.51               0.67   -0.53     2.02          -3.89
10         pretrained_multichem        4          2.83              -0.06   -1.35     1.01          -1.99
11         pretrained_multichem        8          2.63               0.62   -0.08     1.37          -0.77
12  pretrained_multichem_no_nca        1          7.24              -0.39   -3.89     2.62          -7.06
13  pretrained_multichem_no_nca        2          4.70               0.84   -0.88     2.51          -3.71
14  pretrained_multichem_no_nca        4          2.66              -0.22   -1.44     0.70          -2.15
15  pretrained_multichem_no_nca        8          2.63               0.61   -0.01     1.22          -0.76
16                    zero_shot        0         13.36                NaN     NaN      NaN            NaN
17              zero_shot_large        0         11.04                NaN     NaN      NaN            NaN
18          zero_shot_multichem        0          9.79                NaN     NaN      NaN            NaN
19   zero_shot_multichem_no_nca        0         12.60                NaN     NaN      NaN            NaN
```

### panasonic: small models pretrained on 2000 simulated cells against the same models from scratch, RMSE after 20 minutes (%). Gain is scratch minus pretrained (positive means pretraining helps)

```
                 model  n_files  pretrained  from scratch  pretraining gain  ci_low  ci_high  big pretrained (2000 cells)
0  pretrained_gru_head        1        3.68         11.47              7.78    5.10    11.75                         7.66
1  pretrained_gru_head        2        3.77          8.37              4.62    0.57     9.26                         3.86
2  pretrained_gru_head        4        2.98          3.79              0.79   -0.44     2.12                         2.88
3  pretrained_gru_head        8        2.98          2.38             -0.59   -1.36     0.19                         2.01
4  pretrained_small_tf        1        5.09         11.74              6.71    3.97    10.54                         7.66
5  pretrained_small_tf        2        4.32          7.08              2.78    0.33     5.43                         3.86
6  pretrained_small_tf        4        3.23          5.00              1.76    0.54     3.07                         2.88
7  pretrained_small_tf        8        3.09          3.38              0.27   -0.74     1.42                         2.01
```

### panasonic: 10x simulated data on three pretraining seeds each, RMSE after 20 minutes (%); difference is 2000 minus 200 cells, negative means more data helps

```
   n_files  200 cells (3 backbones)  2000 cells (3 backbones)  difference  ci_low  ci_high
0        1                     8.06                      7.21       -0.84   -2.85     0.85
1        2                     4.78                      3.66       -1.13   -2.11    -0.22
2        4                     3.45                      2.71       -0.74   -1.67    -0.18
3        8                     2.58                      1.95       -0.63   -1.13    -0.12
4        0                    12.02                     10.93         NaN     NaN      NaN
```

### panasonic: controls, RMSE after 20 minutes (%); difference is first minus second, negative means the first is better

```
                                       comparison  n_files  rmse  reference  difference  ci_low  ci_high
0     NMC811 prior centred on 1 vs shifted to HG2        1  5.69       7.66       -1.91   -5.08     0.37
1     NMC811 prior centred on 1 vs shifted to HG2        2  3.40       3.86       -0.46   -1.70     0.65
2     NMC811 prior centred on 1 vs shifted to HG2        4  2.60       2.88       -0.29   -1.61     0.61
3     NMC811 prior centred on 1 vs shifted to HG2        8  1.95       2.01       -0.06   -0.70     0.57
4   six chemistries vs NMC811, same centred prior        1  6.54       5.69        0.87   -1.46     3.71
5   six chemistries vs NMC811, same centred prior        2  4.51       3.40        1.11   -0.17     2.43
6   six chemistries vs NMC811, same centred prior        4  2.83       2.60        0.24   -0.58     1.24
7   six chemistries vs NMC811, same centred prior        8  2.63       1.95        0.67   -0.07     1.44
8     five (no NCA) vs NMC811, same centred prior        1  7.24       5.69        1.51   -1.26     4.89
9     five (no NCA) vs NMC811, same centred prior        2  4.70       3.40        1.26   -0.31     3.05
10    five (no NCA) vs NMC811, same centred prior        4  2.66       2.60        0.06   -0.63     0.85
11    five (no NCA) vs NMC811, same centred prior        8  2.63       1.95        0.69   -0.03     1.33
12                       NCA included vs left out        1  6.54       7.24       -0.72   -3.81     2.55
13                       NCA included vs left out        2  4.51       4.70       -0.18   -1.84     1.44
14                       NCA included vs left out        4  2.83       2.66        0.17   -0.64     1.09
15                       NCA included vs left out        8  2.63       2.63       -0.00   -0.56     0.73
16            GRU head fine-tuned at 1e-4 vs 3e-4        1  3.65       3.68       -0.02   -0.79     0.57
17            GRU head fine-tuned at 1e-4 vs 3e-4        2  4.46       3.77        0.71   -1.51     3.07
18            GRU head fine-tuned at 1e-4 vs 3e-4        4  3.39       2.98        0.40   -0.45     1.18
19            GRU head fine-tuned at 1e-4 vs 3e-4        8  3.56       2.98        0.59   -0.12     1.44
20              small transformer at 1e-4 vs 3e-4        1  4.45       5.09       -0.62   -1.82     0.45
21              small transformer at 1e-4 vs 3e-4        2  4.59       4.32        0.30   -1.25     1.79
22              small transformer at 1e-4 vs 3e-4        4  3.68       3.23        0.43   -0.37     1.21
23              small transformer at 1e-4 vs 3e-4        8  3.47       3.09        0.38   -0.06     0.81
```
