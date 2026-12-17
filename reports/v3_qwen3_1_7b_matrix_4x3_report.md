# KV cache evaluation

MAE 1.3939 pp, MaxAE 3.2347 pp

Gate True, excellence False, stretch (0.3 pp) False

## Evaluation matrix

| Policy | KV slots | Server | Simulator | Error (pp) | Absolute (pp) | Server requests | Failed | Sim requests | Failed | Repeat SD (pp) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| lru | 28672 | 35.49% | 35.35% | -0.1409 | 0.1409 | 163 | 0 | 163 | 0 | N/A |
| slru | 28672 | 33.15% | 35.34% | 2.1844 | 2.1844 | 163 | 0 | 163 | 0 | N/A |
| tlru | 28672 | 32.82% | 35.34% | 2.5205 | 2.5205 | 163 | 0 | 163 | 0 | N/A |
| priority | 28672 | 33.07% | 35.06% | 1.9942 | 1.9942 | 163 | 0 | 163 | 0 | N/A |
| lru | 61440 | 56.78% | 58.20% | 1.4209 | 1.4209 | 163 | 0 | 163 | 0 | N/A |
| slru | 61440 | 59.21% | 61.17% | 1.9571 | 1.9571 | 163 | 0 | 163 | 0 | 0.0285 |
| tlru | 61440 | 56.15% | 59.38% | 3.2347 | 3.2347 | 163 | 0 | 163 | 0 | N/A |
| priority | 61440 | 57.20% | 59.60% | 2.4019 | 2.4019 | 163 | 0 | 163 | 0 | N/A |
| lru | 77824 | 64.81% | 64.56% | -0.2471 | 0.2471 | 163 | 0 | 163 | 0 | N/A |
| slru | 77824 | 64.95% | 65.10% | 0.1433 | 0.1433 | 163 | 0 | 163 | 0 | N/A |
| tlru | 77824 | 64.08% | 64.56% | 0.4819 | 0.4819 | 163 | 0 | 163 | 0 | N/A |
| priority | 77824 | 64.05% | 64.05% | 0.0000 | 0.0000 | 163 | 0 | 163 | 0 | N/A |

| Policy | MAE (pp) |
| --- | --- |
| lru | 0.6029 |
| slru | 1.4283 |
| tlru | 2.0790 |
| priority | 1.4654 |

| KV slots | MAE (pp) |
| --- | --- |
| 28672 | 1.7100 |
| 61440 | 2.2536 |
| 77824 | 0.2181 |

## Capacity plan

| KV slots | Server best | Hit rate | Sim best | Hit rate | Spearman | Kendall |
| --- | --- | --- | --- | --- | --- | --- |
| 28672 | lru | 35.49% | lru | 35.35% | 0.6325 | 0.5477 |
| 61440 | slru | 59.21% | slru | 61.17% | 0.8000 | 0.6667 |
| 77824 | slru | 64.95% | slru | 65.10% | 0.9487 | 0.9129 |

| Target | Server minimum | Policy | Sim minimum | Policy |
| --- | --- | --- | --- | --- |
| 50.00% | 61440 | slru | 61440 | slru |
| 70.00% | N/A | N/A | N/A | N/A |
| 85.00% | N/A | N/A | N/A | N/A |

## Repeat statistics

```json
{
  "slru@61440": {
    "runs": 3,
    "hit_rates_pct": [
      59.2116,
      59.1622,
      59.2116
    ],
    "mean_pct": 59.1951,
    "std_pp": 0.0285,
    "range_pp": 0.0494
  }
}
```

## Ablations

```json
[
  {
    "tier": "1_naive_serial_page_lru",
    "mae_pp": 32.3698,
    "max_abs_error_pp": 50.7883,
    "passes_gate": false,
    "passes_excellence": false
  },
  {
    "tier": "2_uncalibrated_linear_closed_loop_hisim",
    "mae_pp": 1.4699,
    "max_abs_error_pp": 3.2322,
    "passes_gate": true,
    "passes_excellence": false
  },
  {
    "tier": "3_calibrated_calibrated_ml_closed_loop_hisim",
    "mae_pp": 1.3939,
    "max_abs_error_pp": 3.2347,
    "passes_gate": true,
    "passes_excellence": false,
    "passes_stretch_0_3pp": false
  }
]
```

## Divergences

### lru@28672

First divergence 7498029bdea4c18e5572e1e616fa9dff6068:subagent:1:subagent_001_5067fe1d:0 | Request-level abs diff 1.4406 pp (net -0.1409 pp, cancellation gap 1.2998 pp, divergent 5/163)

Completion order flipped False, active request delta 0

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:1:subagent_001_5067fe1d:0 | 16384 | 0 | -16384 | 19440 | 0 | 9232 | 0 |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:2:subagent_002_2ac2737a:0 | 0 | 16384 | 16384 | 10240 | 16384 | 2048 | 9200 |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:2:subagent_002_2ac2737a:1 | 6144 | 4096 | -2048 | 23552 | 4096 | 1024 | 37520 |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:3:subagent_003_055eaec8:6 | 20480 | 18432 | -2048 | 9040 | 18432 | 1200 | 1335808 |
| 89629bb87e4c39185e192ade167a8ff4092b:main:2 | 0 | 448 | 448 | 17088 | 10688 | 896 | 871776 |

### slru@28672

First divergence 02bc0afb13f7a2d9efa86c28511261d85c0e:subagent:1:subagent_001_5b12db49:2 | Request-level abs diff 6.2617 pp (net +2.1844 pp, cancellation gap 4.0773 pp, divergent 15/163)

Completion order flipped False, active request delta 6

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 02bc0afb13f7a2d9efa86c28511261d85c0e:subagent:1:subagent_001_5b12db49:2 | 16576 | 0 | -16576 | 28080 | 0 | 592 | 162592 |
| 02bc0afb13f7a2d9efa86c28511261d85c0e:subagent:2:subagent_002_5cfd1090:3 | 16576 | 0 | -16576 | 20480 | 6144 | 2048 | 249328 |
| 02bc0afb13f7a2d9efa86c28511261d85c0e:subagent:3:subagent_003_e7ee775f:2 | 0 | 16384 | 16384 | 10752 | 16384 | 1536 | 179920 |
| 02bc0afb13f7a2d9efa86c28511261d85c0e:subagent:3:subagent_003_e7ee775f:3 | 0 | 16384 | 16384 | 10752 | 16384 | 1536 | 325472 |
| 02bc0afb13f7a2d9efa86c28511261d85c0e:subagent:3:subagent_003_e7ee775f:4 | 2048 | 16576 | 14528 | 8704 | 18432 | 1536 | 468416 |
| 02bc0afb13f7a2d9efa86c28511261d85c0e:subagent:3:subagent_003_e7ee775f:5 | 2048 | 16576 | 14528 | 8192 | 18432 | 2048 | 577856 |
| 02bc0afb13f7a2d9efa86c28511261d85c0e:subagent:3:subagent_003_e7ee775f:6 | 2048 | 16576 | 14528 | 8192 | 18432 | 2048 | 683520 |
| 02bc0afb13f7a2d9efa86c28511261d85c0e:subagent:3:subagent_003_e7ee775f:7 | 2048 | 16576 | 14528 | 4096 | 22528 | 2048 | 787248 |
| 02bc0afb13f7a2d9efa86c28511261d85c0e:subagent:3:subagent_003_e7ee775f:9 | 2560 | 16960 | 14400 | 11120 | 16960 | 592 | 855968 |
| 02bc0afb13f7a2d9efa86c28511261d85c0e:subagent:2:subagent_002_5cfd1090:4 | 16576 | 6144 | -10432 | 22480 | 6144 | 48 | 387152 |

### tlru@28672

First divergence 7498029bdea4c18e5572e1e616fa9dff6068:subagent:1:subagent_001_5067fe1d:0 | Request-level abs diff 7.8235 pp (net +2.5205 pp, cancellation gap 5.3030 pp, divergent 14/163)

Completion order flipped False, active request delta 0

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 02bc0afb13f7a2d9efa86c28511261d85c0e:subagent:1:subagent_001_5b12db49:2 | 16576 | 0 | -16576 | 26544 | 0 | 2128 | 166176 |
| 02bc0afb13f7a2d9efa86c28511261d85c0e:subagent:2:subagent_002_5cfd1090:3 | 16576 | 0 | -16576 | 20480 | 6144 | 2048 | 251376 |
| 02bc0afb13f7a2d9efa86c28511261d85c0e:subagent:2:subagent_002_5cfd1090:4 | 16576 | 0 | -16576 | 28624 | 0 | 48 | 389200 |
| 02bc0afb13f7a2d9efa86c28511261d85c0e:subagent:3:subagent_003_e7ee775f:4 | 0 | 16576 | 16576 | 8704 | 18432 | 1536 | 478656 |
| 02bc0afb13f7a2d9efa86c28511261d85c0e:subagent:3:subagent_003_e7ee775f:6 | 0 | 16576 | 16576 | 8192 | 18432 | 2048 | 699904 |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:1:subagent_001_5067fe1d:0 | 16384 | 0 | -16384 | 19440 | 0 | 9232 | 0 |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:2:subagent_002_2ac2737a:0 | 0 | 16384 | 16384 | 10240 | 16384 | 2048 | 9200 |
| 02bc0afb13f7a2d9efa86c28511261d85c0e:subagent:3:subagent_003_e7ee775f:2 | 0 | 16384 | 16384 | 10752 | 16384 | 1536 | 181968 |
| 02bc0afb13f7a2d9efa86c28511261d85c0e:subagent:3:subagent_003_e7ee775f:3 | 0 | 16384 | 16384 | 10752 | 16384 | 1536 | 327520 |
| 02bc0afb13f7a2d9efa86c28511261d85c0e:subagent:3:subagent_003_e7ee775f:5 | 2048 | 16576 | 14528 | 8192 | 18432 | 2048 | 592192 |

### priority@28672

First divergence 02bc0afb13f7a2d9efa86c28511261d85c0e:subagent:1:subagent_001_5b12db49:2 | Request-level abs diff 6.1851 pp (net +1.9942 pp, cancellation gap 4.1910 pp, divergent 17/163)

Completion order flipped False, active request delta 6

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 02bc0afb13f7a2d9efa86c28511261d85c0e:subagent:1:subagent_001_5b12db49:2 | 16576 | 0 | -16576 | 26544 | 0 | 2128 | 166688 |
| 02bc0afb13f7a2d9efa86c28511261d85c0e:subagent:2:subagent_002_5cfd1090:3 | 16576 | 0 | -16576 | 20480 | 6144 | 2048 | 251888 |
| 02bc0afb13f7a2d9efa86c28511261d85c0e:subagent:3:subagent_003_e7ee775f:7 | 0 | 16576 | 16576 | 4096 | 23232 | 1344 | 785584 |
| 02bc0afb13f7a2d9efa86c28511261d85c0e:subagent:3:subagent_003_e7ee775f:2 | 0 | 16384 | 16384 | 10240 | 16384 | 2048 | 182992 |
| 02bc0afb13f7a2d9efa86c28511261d85c0e:subagent:3:subagent_003_e7ee775f:4 | 2752 | 16576 | 13824 | 10752 | 17088 | 832 | 464768 |
| 02bc0afb13f7a2d9efa86c28511261d85c0e:subagent:3:subagent_003_e7ee775f:5 | 2752 | 16576 | 13824 | 8192 | 19136 | 1344 | 575552 |
| 02bc0afb13f7a2d9efa86c28511261d85c0e:subagent:3:subagent_003_e7ee775f:6 | 2752 | 16576 | 13824 | 8192 | 19136 | 1344 | 682560 |
| 02bc0afb13f7a2d9efa86c28511261d85c0e:subagent:3:subagent_003_e7ee775f:9 | 0 | 12864 | 12864 | 14208 | 12864 | 1600 | 852816 |
| 02bc0afb13f7a2d9efa86c28511261d85c0e:subagent:3:subagent_003_e7ee775f:3 | 4800 | 16576 | 11776 | 10752 | 17088 | 832 | 323232 |
| 02bc0afb13f7a2d9efa86c28511261d85c0e:subagent:2:subagent_002_5cfd1090:4 | 16576 | 4800 | -11776 | 22480 | 4800 | 1392 | 386256 |

### lru@61440

First divergence 61c4d4d16f2ff84b31dc5970560c55d07dc7:subagent:5:subagent_005_51c66662:0 | Request-level abs diff 6.1654 pp (net +1.4209 pp, cancellation gap 4.7445 pp, divergent 37/163)

Completion order flipped False, active request delta -7

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:3:subagent_003_055eaec8:4 | 6144 | 22400 | 16256 | 29888 | 30976 | 576 | 951632 |
| 61c4d4d16f2ff84b31dc5970560c55d07dc7:subagent:7:subagent_007_24375cd2:2 | 8192 | 22976 | 14784 | 16736 | 44160 | 544 | 894160 |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:3:subagent_003_055eaec8:5 | 10240 | 22848 | 12608 | 38256 | 22848 | 336 | 953680 |
| 61c4d4d16f2ff84b31dc5970560c55d07dc7:subagent:8:subagent_008_972a72fa:1 | 12288 | 21056 | 8768 | 17728 | 43584 | 128 | 885744 |
| 61c4d4d16f2ff84b31dc5970560c55d07dc7:subagent:7:subagent_007_24375cd2:1 | 21056 | 12288 | -8768 | 27888 | 33344 | 208 | 875584 |
| 02bc0afb13f7a2d9efa86c28511261d85c0e:subagent:4:subagent_004_73285f26:4 | 16576 | 24064 | 7488 | 32896 | 27392 | 1152 | 915184 |
| 02bc0afb13f7a2d9efa86c28511261d85c0e:subagent:4:subagent_004_73285f26:0 | 0 | 7168 | 7168 | 51248 | 9536 | 640 | 795488 |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:4:subagent_004_6319c8c9:1 | 17472 | 10816 | -6656 | 49552 | 10816 | 1072 | 866208 |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:3:subagent_003_055eaec8:3 | 10240 | 16896 | 6656 | 43008 | 16896 | 1536 | 929568 |
| 7498029bdea4c18e5572e1e616fa9dff6068:main:2 | 6528 | 0 | -6528 | 19264 | 41984 | 192 | 640560 |

### slru@61440

First divergence 61c4d4d16f2ff84b31dc5970560c55d07dc7:subagent:2:subagent_002_6c2dca75:0 | Request-level abs diff 6.1777 pp (net +1.9571 pp, cancellation gap 4.2206 pp, divergent 43/163)

Completion order flipped False, active request delta -4

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:3:subagent_003_055eaec8:4 | 6144 | 20992 | 14848 | 31456 | 29568 | 416 | 884080 |
| 02bc0afb13f7a2d9efa86c28511261d85c0e:subagent:6:subagent_006_f45d4f13:0 | 0 | 14848 | 14848 | 22752 | 38016 | 656 | 889344 |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:2:subagent_002_2ac2737a:2 | 0 | 13184 | 13184 | 47552 | 13184 | 704 | 35232 |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:3:subagent_003_055eaec8:5 | 10240 | 22848 | 12608 | 36608 | 22848 | 1984 | 889344 |
| 02bc0afb13f7a2d9efa86c28511261d85c0e:subagent:2:subagent_002_5cfd1090:3 | 0 | 9920 | 9920 | 28560 | 30912 | 1968 | 222640 |
| 02bc0afb13f7a2d9efa86c28511261d85c0e:subagent:2:subagent_002_5cfd1090:4 | 0 | 8192 | 8192 | 32624 | 27136 | 1680 | 348080 |
| 02bc0afb13f7a2d9efa86c28511261d85c0e:subagent:4:subagent_004_73285f26:4 | 16576 | 24064 | 7488 | 32896 | 27392 | 1152 | 845744 |
| 02bc0afb13f7a2d9efa86c28511261d85c0e:subagent:1:subagent_001_5b12db49:3 | 16576 | 9920 | -6656 | 30016 | 30400 | 1024 | 251824 |
| 7498029bdea4c18e5572e1e616fa9dff6068:main:5 | 6528 | 0 | -6528 | 18560 | 41152 | 1728 | 731136 |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:4:subagent_004_6319c8c9:1 | 15680 | 10816 | -4864 | 49552 | 10816 | 1072 | 805856 |

### tlru@61440

First divergence 61c4d4d16f2ff84b31dc5970560c55d07dc7:subagent:2:subagent_002_6c2dca75:0 | Request-level abs diff 7.6085 pp (net +3.2347 pp, cancellation gap 4.3738 pp, divergent 51/163)

Completion order flipped False, active request delta -4

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:3:subagent_003_055eaec8:5 | 0 | 22848 | 22848 | 38320 | 22848 | 272 | 929424 |
| 61c4d4d16f2ff84b31dc5970560c55d07dc7:subagent:4:subagent_004_af2d452e:1 | 4608 | 17920 | 13312 | 42128 | 18944 | 368 | 233520 |
| 61c4d4d16f2ff84b31dc5970560c55d07dc7:subagent:6:subagent_006_e136051a:1 | 17920 | 4608 | -13312 | 56656 | 4608 | 176 | 218992 |
| 02bc0afb13f7a2d9efa86c28511261d85c0e:subagent:6:subagent_006_f45d4f13:0 | 0 | 13184 | 13184 | 23232 | 36352 | 1840 | 932320 |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:3:subagent_003_055eaec8:4 | 6144 | 18880 | 12736 | 32160 | 27456 | 1824 | 925168 |
| 02bc0afb13f7a2d9efa86c28511261d85c0e:subagent:2:subagent_002_5cfd1090:3 | 0 | 11136 | 11136 | 28032 | 32128 | 1280 | 236480 |
| 02bc0afb13f7a2d9efa86c28511261d85c0e:subagent:4:subagent_004_73285f26:0 | 0 | 9088 | 9088 | 49408 | 11456 | 560 | 770512 |
| 02bc0afb13f7a2d9efa86c28511261d85c0e:subagent:4:subagent_004_73285f26:4 | 16576 | 24064 | 7488 | 32896 | 27392 | 1152 | 885360 |
| 02bc0afb13f7a2d9efa86c28511261d85c0e:subagent:2:subagent_002_5cfd1090:4 | 0 | 7040 | 7040 | 33984 | 25984 | 1472 | 356192 |
| 61c4d4d16f2ff84b31dc5970560c55d07dc7:subagent:6:subagent_006_e136051a:4 | 0 | 5760 | 5760 | 53568 | 5760 | 2112 | 526832 |

### priority@61440

First divergence 61c4d4d16f2ff84b31dc5970560c55d07dc7:subagent:2:subagent_002_6c2dca75:0 | Request-level abs diff 6.3507 pp (net +2.4019 pp, cancellation gap 3.9488 pp, divergent 39/163)

Completion order flipped False, active request delta -4

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:3:subagent_003_055eaec8:4 | 6144 | 20992 | 14848 | 30928 | 30080 | 432 | 898496 |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:2:subagent_002_2ac2737a:2 | 0 | 13184 | 13184 | 47552 | 13184 | 704 | 35232 |
| 02bc0afb13f7a2d9efa86c28511261d85c0e:subagent:2:subagent_002_5cfd1090:3 | 0 | 11136 | 11136 | 29008 | 32128 | 304 | 213488 |
| 61c4d4d16f2ff84b31dc5970560c55d07dc7:subagent:8:subagent_008_972a72fa:1 | 10240 | 21056 | 10816 | 17088 | 43584 | 768 | 828976 |
| 61c4d4d16f2ff84b31dc5970560c55d07dc7:subagent:7:subagent_007_24375cd2:1 | 21056 | 12288 | -8768 | 27872 | 33344 | 224 | 818192 |
| 89629bb87e4c39185e192ade167a8ff4092b:subagent:3:subagent_003_e7a016b8:0 | 11968 | 20672 | 8704 | 9680 | 51584 | 176 | 707552 |
| 02bc0afb13f7a2d9efa86c28511261d85c0e:subagent:2:subagent_002_5cfd1090:4 | 0 | 8192 | 8192 | 33552 | 27136 | 752 | 332496 |
| 02bc0afb13f7a2d9efa86c28511261d85c0e:subagent:4:subagent_004_73285f26:4 | 16576 | 24064 | 7488 | 33344 | 27392 | 704 | 857648 |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:4:subagent_004_6319c8c9:1 | 17472 | 10816 | -6656 | 49552 | 10816 | 1072 | 808800 |
| 61c4d4d16f2ff84b31dc5970560c55d07dc7:subagent:7:subagent_007_24375cd2:2 | 14464 | 21056 | 6592 | 19072 | 42240 | 128 | 836336 |

### lru@77824

First divergence 61c4d4d16f2ff84b31dc5970560c55d07dc7:subagent:6:subagent_006_e136051a:2 | Request-level abs diff 0.3855 pp (net -0.2471 pp, cancellation gap 0.1384 pp, divergent 2/163)

Completion order flipped False, active request delta -2

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 89629bb87e4c39185e192ade167a8ff4092b:subagent:1:subagent_001_64e09603:5 | 8192 | 0 | -8192 | 53776 | 23872 | 160 | 489712 |
| 61c4d4d16f2ff84b31dc5970560c55d07dc7:subagent:6:subagent_006_e136051a:2 | 4608 | 6400 | 1792 | 51360 | 24832 | 1632 | 257312 |

### slru@77824

First divergence 7498029bdea4c18e5572e1e616fa9dff6068:subagent:3:subagent_003_055eaec8:4 | Request-level abs diff 0.1779 pp (net +0.1433 pp, cancellation gap 0.0346 pp, divergent 3/163)

Completion order flipped False, active request delta -1

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:3:subagent_003_055eaec8:4 | 18752 | 22400 | 3648 | 35728 | 40576 | 1504 | 731312 |
| 02bc0afb13f7a2d9efa86c28511261d85c0e:subagent:4:subagent_004_73285f26:2 | 17664 | 18176 | 512 | 34128 | 42624 | 1056 | 731312 |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:3:subagent_003_055eaec8:5 | 22848 | 22400 | -448 | 20224 | 56064 | 1520 | 759488 |

### tlru@77824

First divergence 7498029bdea4c18e5572e1e616fa9dff6068:subagent:3:subagent_003_055eaec8:2 | Request-level abs diff 0.4819 pp (net +0.4819 pp, cancellation gap 0.0000 pp, divergent 5/163)

Completion order flipped False, active request delta -2

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:3:subagent_003_055eaec8:4 | 17792 | 22400 | 4608 | 36784 | 40576 | 448 | 739792 |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:3:subagent_003_055eaec8:2 | 14336 | 18176 | 3840 | 33040 | 43200 | 1584 | 714400 |
| 02bc0afb13f7a2d9efa86c28511261d85c0e:subagent:4:subagent_004_73285f26:4 | 20736 | 22784 | 2048 | 49184 | 28160 | 464 | 776608 |
| 02bc0afb13f7a2d9efa86c28511261d85c0e:subagent:4:subagent_004_73285f26:2 | 16576 | 18176 | 1600 | 35168 | 42624 | 16 | 739808 |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:3:subagent_003_055eaec8:5 | 17792 | 18176 | 384 | 24320 | 51840 | 1648 | 769152 |

### priority@77824

First divergence 7498029bdea4c18e5572e1e616fa9dff6068:subagent:5:subagent_005_5ad27e24:1 | Request-level abs diff 0.1582 pp (net +0.0000 pp, cancellation gap 0.1582 pp, divergent 3/163)

Completion order flipped False, active request delta 0

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 7498029bdea4c18e5572e1e616fa9dff6068:main:7 | 2048 | 0 | -2048 | 56864 | 20096 | 864 | 836800 |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:5:subagent_005_5ad27e24:2 | 17856 | 19008 | 1152 | 56688 | 19008 | 2128 | 811856 |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:5:subagent_005_5ad27e24:1 | 16640 | 17536 | 896 | 40432 | 37376 | 16 | 807392 |
