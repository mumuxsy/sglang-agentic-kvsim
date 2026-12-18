# KV cache evaluation

MAE 0.6376 pp, MaxAE 1.4630 pp

Gate True, excellence True, stretch (0.3 pp) False

## Evaluation matrix

| Policy | KV slots | Server | Simulator | Error (pp) | Absolute (pp) | Server requests | Failed | Sim requests | Failed | Repeat SD (pp) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| lru | 28672 | 30.74% | 29.98% | -0.7607 | 0.7607 | 95 | 0 | 95 | 0 | N/A |
| slru | 28672 | 31.51% | 30.58% | -0.9363 | 0.9363 | 95 | 0 | 95 | 0 | N/A |
| tlru | 28672 | 31.32% | 30.48% | -0.8412 | 0.8412 | 95 | 0 | 95 | 0 | N/A |
| priority | 28672 | 31.34% | 30.49% | -0.8485 | 0.8485 | 95 | 0 | 95 | 0 | N/A |
| lru | 45056 | 37.45% | 37.34% | -0.1079 | 0.1079 | 95 | 0 | 95 | 0 | N/A |
| slru | 45056 | 40.75% | 39.57% | -1.1832 | 1.1832 | 95 | 0 | 95 | 0 | N/A |
| tlru | 45056 | 37.76% | 37.73% | -0.0274 | 0.0274 | 95 | 0 | 95 | 0 | N/A |
| priority | 45056 | 37.38% | 36.38% | -1.0003 | 1.0003 | 95 | 0 | 95 | 0 | N/A |
| lru | 65536 | 49.03% | 49.39% | 0.3657 | 0.3657 | 95 | 0 | 95 | 0 | N/A |
| slru | 65536 | 50.02% | 50.05% | 0.0293 | 0.0293 | 95 | 0 | 95 | 0 | N/A |
| tlru | 65536 | 47.68% | 47.60% | -0.0878 | 0.0878 | 95 | 0 | 95 | 0 | N/A |
| priority | 65536 | 46.70% | 48.17% | 1.4630 | 1.4630 | 95 | 0 | 95 | 0 | N/A |

| Policy | MAE (pp) |
| --- | --- |
| lru | 0.4115 |
| slru | 0.7162 |
| tlru | 0.3188 |
| priority | 1.1039 |

| KV slots | MAE (pp) |
| --- | --- |
| 28672 | 0.8467 |
| 45056 | 0.5797 |
| 65536 | 0.4864 |

## Capacity plan

| KV slots | Server best | Hit rate | Sim best | Hit rate | Spearman | Kendall |
| --- | --- | --- | --- | --- | --- | --- |
| 28672 | slru | 31.51% | slru | 30.58% | 1.0000 | 1.0000 |
| 45056 | slru | 40.75% | slru | 39.57% | 1.0000 | 1.0000 |
| 65536 | slru | 50.02% | slru | 50.05% | 0.8000 | 0.6667 |

| Target | Server minimum | Policy | Sim minimum | Policy |
| --- | --- | --- | --- | --- |
| 50.00% | 65536 | slru | 65536 | slru |
| 70.00% | N/A | N/A | N/A | N/A |
| 85.00% | N/A | N/A | N/A | N/A |

## Ablations

```json
[
  {
    "tier": "1_naive_serial_page_lru",
    "mae_pp": 16.6075,
    "max_abs_error_pp": 25.1774,
    "passes_gate": false,
    "passes_excellence": false
  },
  {
    "tier": "2_uncalibrated_linear_closed_loop_hisim",
    "mae_pp": 0.9838,
    "max_abs_error_pp": 2.5309,
    "passes_gate": true,
    "passes_excellence": true
  },
  {
    "tier": "3_calibrated_calibrated_ml_closed_loop_hisim",
    "mae_pp": 0.6376,
    "max_abs_error_pp": 1.463,
    "passes_gate": true,
    "passes_excellence": true,
    "passes_stretch_0_3pp": false
  }
]
```

## Divergences

### lru@28672

First divergence ecd3ea07309dd8a6b62b2f90fd8c60fa92b2:subagent:1:subagent_001_c0050e8b:4 | Request-level abs diff 2.9113 pp (net -0.7607 pp, cancellation gap 2.1505 pp, divergent 4/95)

Completion order flipped True, active request delta 0

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ecd3ea07309dd8a6b62b2f90fd8c60fa92b2:subagent:2:subagent_002_b8b3c25e:4 | 16000 | 0 | -16000 | 26576 | 2048 | 48 | 259712 |
| ecd3ea07309dd8a6b62b2f90fd8c60fa92b2:subagent:1:subagent_001_c0050e8b:4 | 0 | 9344 | 9344 | 17456 | 9344 | 1872 | 300784 |
| ecd3ea07309dd8a6b62b2f90fd8c60fa92b2:subagent:4:subagent_004_4e65601c:6 | 0 | 64 | 64 | 23920 | 4160 | 592 | 421920 |
| ecd3ea07309dd8a6b62b2f90fd8c60fa92b2:subagent:4:subagent_004_4e65601c:7 | 64 | 0 | -64 | 10464 | 16384 | 1824 | 460256 |

### slru@28672

First divergence ecd3ea07309dd8a6b62b2f90fd8c60fa92b2:subagent:3:subagent_003_cc8b1c42:2 | Request-level abs diff 3.2039 pp (net -0.9363 pp, cancellation gap 2.2676 pp, divergent 7/95)

Completion order flipped True, active request delta -3

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ecd3ea07309dd8a6b62b2f90fd8c60fa92b2:subagent:2:subagent_002_b8b3c25e:4 | 16000 | 0 | -16000 | 26576 | 2048 | 48 | 253568 |
| ecd3ea07309dd8a6b62b2f90fd8c60fa92b2:subagent:1:subagent_001_c0050e8b:4 | 0 | 5248 | 5248 | 21552 | 5248 | 1872 | 294640 |
| ecd3ea07309dd8a6b62b2f90fd8c60fa92b2:subagent:3:subagent_003_cc8b1c42:2 | 0 | 2048 | 2048 | 26528 | 2048 | 96 | 116720 |
| 7ff48bb238572dba164f441fc274d0cb6e52:subagent:5:subagent_005_28b2ba7c:1 | 2048 | 0 | -2048 | 27920 | 0 | 752 | 151584 |
| 7ff48bb238572dba164f441fc274d0cb6e52:subagent:6:subagent_006_930af4ca:3 | 576 | 2048 | 1472 | 16880 | 10240 | 1552 | 322320 |
| ecd3ea07309dd8a6b62b2f90fd8c60fa92b2:subagent:2:subagent_002_b8b3c25e:5 | 0 | 1152 | 1152 | 24288 | 3200 | 1184 | 339760 |
| ecd3ea07309dd8a6b62b2f90fd8c60fa92b2:subagent:4:subagent_004_4e65601c:7 | 64 | 0 | -64 | 10400 | 16384 | 1888 | 455136 |

### tlru@28672

First divergence ecd3ea07309dd8a6b62b2f90fd8c60fa92b2:subagent:1:subagent_001_c0050e8b:4 | Request-level abs diff 3.2404 pp (net -0.8412 pp, cancellation gap 2.3992 pp, divergent 5/95)

Completion order flipped True, active request delta 1

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ecd3ea07309dd8a6b62b2f90fd8c60fa92b2:subagent:2:subagent_002_b8b3c25e:4 | 16000 | 0 | -16000 | 26576 | 2048 | 48 | 259712 |
| ecd3ea07309dd8a6b62b2f90fd8c60fa92b2:subagent:1:subagent_001_c0050e8b:4 | 0 | 9344 | 9344 | 17456 | 9344 | 1872 | 300784 |
| cc95f57029d3e5e668d7809fbefc9f310c49:subagent:4:subagent_004_b00e0eec:6 | 5056 | 3264 | -1792 | 18432 | 9408 | 832 | 423056 |
| ecd3ea07309dd8a6b62b2f90fd8c60fa92b2:subagent:2:subagent_002_b8b3c25e:5 | 0 | 1152 | 1152 | 24288 | 3200 | 1184 | 343856 |
| ecd3ea07309dd8a6b62b2f90fd8c60fa92b2:subagent:4:subagent_004_4e65601c:7 | 64 | 0 | -64 | 10304 | 16384 | 1984 | 456064 |

### priority@28672

First divergence ecd3ea07309dd8a6b62b2f90fd8c60fa92b2:subagent:1:subagent_001_c0050e8b:4 | Request-level abs diff 2.8381 pp (net -0.8485 pp, cancellation gap 1.9896 pp, divergent 6/95)

Completion order flipped True, active request delta 1

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ecd3ea07309dd8a6b62b2f90fd8c60fa92b2:subagent:2:subagent_002_b8b3c25e:4 | 16000 | 0 | -16000 | 26576 | 2048 | 48 | 259712 |
| cc95f57029d3e5e668d7809fbefc9f310c49:subagent:4:subagent_004_b00e0eec:6 | 960 | 5312 | 4352 | 16384 | 11456 | 832 | 425104 |
| ecd3ea07309dd8a6b62b2f90fd8c60fa92b2:subagent:1:subagent_001_c0050e8b:4 | 4096 | 7296 | 3200 | 21232 | 7296 | 144 | 299056 |
| ecd3ea07309dd8a6b62b2f90fd8c60fa92b2:subagent:2:subagent_002_b8b3c25e:5 | 0 | 1152 | 1152 | 23920 | 3200 | 1552 | 346272 |
| ecd3ea07309dd8a6b62b2f90fd8c60fa92b2:subagent:4:subagent_004_4e65601c:5 | 64 | 0 | -64 | 18688 | 8192 | 1792 | 376688 |
| ecd3ea07309dd8a6b62b2f90fd8c60fa92b2:subagent:4:subagent_004_4e65601c:6 | 64 | 0 | -64 | 23744 | 4096 | 832 | 423056 |

### lru@45056

First divergence 7ff48bb238572dba164f441fc274d0cb6e52:main:1 | Request-level abs diff 5.7988 pp (net -0.1079 pp, cancellation gap 5.6909 pp, divergent 10/95)

Completion order flipped False, active request delta 2

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ecd3ea07309dd8a6b62b2f90fd8c60fa92b2:subagent:2:subagent_002_b8b3c25e:5 | 20800 | 4096 | -16704 | 39808 | 4096 | 1152 | 317200 |
| ecd3ea07309dd8a6b62b2f90fd8c60fa92b2:subagent:3:subagent_003_cc8b1c42:1 | 0 | 14336 | 14336 | 10112 | 34816 | 128 | 21264 |
| ecd3ea07309dd8a6b62b2f90fd8c60fa92b2:subagent:1:subagent_001_c0050e8b:4 | 8192 | 0 | -8192 | 43632 | 0 | 1424 | 236480 |
| ecd3ea07309dd8a6b62b2f90fd8c60fa92b2:subagent:3:subagent_003_cc8b1c42:2 | 4096 | 10240 | 6144 | 33520 | 10240 | 1296 | 91296 |
| ecd3ea07309dd8a6b62b2f90fd8c60fa92b2:subagent:2:subagent_002_b8b3c25e:6 | 18112 | 20480 | 2368 | 21952 | 22528 | 576 | 352256 |
| ecd3ea07309dd8a6b62b2f90fd8c60fa92b2:subagent:2:subagent_002_b8b3c25e:3 | 0 | 2048 | 2048 | 41296 | 2048 | 1712 | 159024 |
| 7ff48bb238572dba164f441fc274d0cb6e52:subagent:2:subagent_002_7a9dda55:0 | 14784 | 14336 | -448 | 29488 | 14336 | 1232 | 72048 |
| 7ff48bb238572dba164f441fc274d0cb6e52:main:1 | 368 | 0 | -368 | 28544 | 16384 | 128 | 17168 |
| 7ff48bb238572dba164f441fc274d0cb6e52:subagent:3:subagent_003_b72a643d:0 | 15872 | 15808 | -64 | 27440 | 16000 | 1616 | 74096 |
| ecd3ea07309dd8a6b62b2f90fd8c60fa92b2:subagent:4:subagent_004_4e65601c:5 | 64 | 0 | -64 | 23968 | 20480 | 608 | 333040 |

### slru@45056

First divergence 7ff48bb238572dba164f441fc274d0cb6e52:main:1 | Request-level abs diff 6.0987 pp (net -1.1832 pp, cancellation gap 4.9155 pp, divergent 13/95)

Completion order flipped False, active request delta 3

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ecd3ea07309dd8a6b62b2f90fd8c60fa92b2:subagent:2:subagent_002_b8b3c25e:5 | 20800 | 4096 | -16704 | 39808 | 4096 | 1152 | 297104 |
| ecd3ea07309dd8a6b62b2f90fd8c60fa92b2:subagent:3:subagent_003_cc8b1c42:1 | 2048 | 16000 | 13952 | 7392 | 36480 | 1184 | 22320 |
| 7ff48bb238572dba164f441fc274d0cb6e52:subagent:6:subagent_006_930af4ca:2 | 8512 | 0 | -8512 | 43488 | 0 | 1568 | 190464 |
| ecd3ea07309dd8a6b62b2f90fd8c60fa92b2:subagent:2:subagent_002_b8b3c25e:6 | 18112 | 20480 | 2368 | 21952 | 22528 | 576 | 332800 |
| ecd3ea07309dd8a6b62b2f90fd8c60fa92b2:subagent:3:subagent_003_cc8b1c42:2 | 12288 | 10240 | -2048 | 33520 | 10240 | 1296 | 89632 |
| ecd3ea07309dd8a6b62b2f90fd8c60fa92b2:subagent:2:subagent_002_b8b3c25e:3 | 4096 | 2048 | -2048 | 41296 | 2048 | 1712 | 149168 |
| 7ff48bb238572dba164f441fc274d0cb6e52:subagent:5:subagent_005_28b2ba7c:1 | 6272 | 8192 | 1920 | 36256 | 8192 | 608 | 114960 |
| 7ff48bb238572dba164f441fc274d0cb6e52:subagent:6:subagent_006_930af4ca:3 | 128 | 2048 | 1920 | 33904 | 10240 | 912 | 267296 |
| 7ff48bb238572dba164f441fc274d0cb6e52:subagent:2:subagent_002_7a9dda55:0 | 15808 | 14336 | -1472 | 29488 | 14336 | 1232 | 70384 |
| 7ff48bb238572dba164f441fc274d0cb6e52:subagent:3:subagent_003_b72a643d:0 | 14464 | 15808 | 1344 | 27440 | 16000 | 1616 | 72432 |

### tlru@45056

First divergence 7ff48bb238572dba164f441fc274d0cb6e52:main:1 | Request-level abs diff 5.3233 pp (net -0.0274 pp, cancellation gap 5.2959 pp, divergent 14/95)

Completion order flipped False, active request delta 2

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ecd3ea07309dd8a6b62b2f90fd8c60fa92b2:subagent:2:subagent_002_b8b3c25e:5 | 16000 | 4096 | -11904 | 39808 | 4096 | 1152 | 313104 |
| ecd3ea07309dd8a6b62b2f90fd8c60fa92b2:subagent:3:subagent_003_cc8b1c42:1 | 0 | 10240 | 10240 | 14208 | 30720 | 128 | 21264 |
| 7ff48bb238572dba164f441fc274d0cb6e52:subagent:6:subagent_006_930af4ca:2 | 8384 | 0 | -8384 | 43488 | 0 | 1568 | 202368 |
| ecd3ea07309dd8a6b62b2f90fd8c60fa92b2:subagent:3:subagent_003_cc8b1c42:2 | 4096 | 10240 | 6144 | 33520 | 10240 | 1296 | 95392 |
| 7ff48bb238572dba164f441fc274d0cb6e52:subagent:5:subagent_005_28b2ba7c:1 | 0 | 2048 | 2048 | 42400 | 2048 | 608 | 120720 |
| ecd3ea07309dd8a6b62b2f90fd8c60fa92b2:subagent:2:subagent_002_b8b3c25e:3 | 4096 | 2048 | -2048 | 41296 | 2048 | 1712 | 161072 |
| ecd3ea07309dd8a6b62b2f90fd8c60fa92b2:subagent:1:subagent_001_c0050e8b:4 | 4096 | 6144 | 2048 | 38224 | 6144 | 688 | 237792 |
| ecd3ea07309dd8a6b62b2f90fd8c60fa92b2:subagent:2:subagent_002_b8b3c25e:6 | 18624 | 20480 | 1856 | 21952 | 22528 | 576 | 348800 |
| cc95f57029d3e5e668d7809fbefc9f310c49:subagent:4:subagent_004_b00e0eec:6 | 5056 | 5824 | 768 | 5056 | 38592 | 1408 | 342032 |
| 7ff48bb238572dba164f441fc274d0cb6e52:subagent:2:subagent_002_7a9dda55:0 | 14784 | 14336 | -448 | 29696 | 14336 | 1024 | 75936 |

### priority@45056

First divergence 7ff48bb238572dba164f441fc274d0cb6e52:main:1 | Request-level abs diff 4.6138 pp (net -1.0003 pp, cancellation gap 3.6135 pp, divergent 12/95)

Completion order flipped False, active request delta 2

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ecd3ea07309dd8a6b62b2f90fd8c60fa92b2:subagent:2:subagent_002_b8b3c25e:5 | 16000 | 4096 | -11904 | 39808 | 4096 | 1152 | 325648 |
| ecd3ea07309dd8a6b62b2f90fd8c60fa92b2:subagent:1:subagent_001_c0050e8b:1 | 8192 | 16000 | 7808 | 2048 | 41856 | 1104 | 65248 |
| 7ff48bb238572dba164f441fc274d0cb6e52:subagent:6:subagent_006_930af4ca:2 | 6656 | 0 | -6656 | 43488 | 0 | 1568 | 210816 |
| ecd3ea07309dd8a6b62b2f90fd8c60fa92b2:subagent:3:subagent_003_cc8b1c42:1 | 0 | 4096 | 4096 | 19008 | 24576 | 1472 | 22608 |
| ecd3ea07309dd8a6b62b2f90fd8c60fa92b2:subagent:2:subagent_002_b8b3c25e:6 | 16576 | 20480 | 3904 | 21904 | 22528 | 624 | 360752 |
| ecd3ea07309dd8a6b62b2f90fd8c60fa92b2:subagent:2:subagent_002_b8b3c25e:3 | 4096 | 2048 | -2048 | 41296 | 2048 | 1712 | 169520 |
| ecd3ea07309dd8a6b62b2f90fd8c60fa92b2:subagent:1:subagent_001_c0050e8b:4 | 4096 | 2048 | -2048 | 42320 | 2048 | 688 | 246240 |
| ecd3ea07309dd8a6b62b2f90fd8c60fa92b2:subagent:3:subagent_003_cc8b1c42:2 | 10496 | 9984 | -512 | 33520 | 9984 | 1552 | 101792 |
| 7ff48bb238572dba164f441fc274d0cb6e52:subagent:6:subagent_006_930af4ca:3 | 512 | 0 | -512 | 35280 | 8192 | 1584 | 294464 |
| 7ff48bb238572dba164f441fc274d0cb6e52:subagent:2:subagent_002_7a9dda55:0 | 14784 | 14336 | -448 | 29440 | 14336 | 1280 | 82336 |

### lru@65536

First divergence 7ff48bb238572dba164f441fc274d0cb6e52:subagent:2:subagent_002_7a9dda55:0 | Request-level abs diff 4.9155 pp (net +0.3657 pp, cancellation gap 4.5498 pp, divergent 9/95)

Completion order flipped False, active request delta -1

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ecd3ea07309dd8a6b62b2f90fd8c60fa92b2:subagent:3:subagent_003_cc8b1c42:1 | 0 | 16768 | 16768 | 24960 | 39808 | 768 | 22032 |
| 7ff48bb238572dba164f441fc274d0cb6e52:subagent:5:subagent_005_28b2ba7c:1 | 16576 | 4096 | -12480 | 23264 | 40448 | 1824 | 59360 |
| ecd3ea07309dd8a6b62b2f90fd8c60fa92b2:subagent:4:subagent_004_4e65601c:1 | 0 | 3968 | 3968 | 60592 | 3968 | 976 | 42128 |
| ecd3ea07309dd8a6b62b2f90fd8c60fa92b2:subagent:2:subagent_002_b8b3c25e:3 | 19200 | 16000 | -3200 | 15392 | 49792 | 352 | 130416 |
| ecd3ea07309dd8a6b62b2f90fd8c60fa92b2:subagent:3:subagent_003_cc8b1c42:2 | 17792 | 16000 | -1792 | 7536 | 56832 | 1168 | 75088 |
| 7ff48bb238572dba164f441fc274d0cb6e52:subagent:2:subagent_002_7a9dda55:0 | 15808 | 14336 | -1472 | 49920 | 14336 | 1280 | 13840 |
| 7ff48bb238572dba164f441fc274d0cb6e52:subagent:3:subagent_003_b72a643d:0 | 14336 | 15808 | 1472 | 47872 | 16000 | 1664 | 15888 |
| 7ff48bb238572dba164f441fc274d0cb6e52:subagent:1:subagent_001_928e80e0:2 | 16768 | 15808 | -960 | 10464 | 53888 | 1184 | 135344 |
| ecd3ea07309dd8a6b62b2f90fd8c60fa92b2:subagent:2:subagent_002_b8b3c25e:1 | 16000 | 16896 | 896 | 8064 | 57088 | 384 | 38032 |

### slru@65536

First divergence 7ff48bb238572dba164f441fc274d0cb6e52:subagent:5:subagent_005_28b2ba7c:1 | Request-level abs diff 1.7994 pp (net +0.0293 pp, cancellation gap 1.7702 pp, divergent 6/95)

Completion order flipped True, active request delta -8

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 7ff48bb238572dba164f441fc274d0cb6e52:subagent:5:subagent_005_28b2ba7c:1 | 8192 | 15808 | 7616 | 13088 | 52288 | 160 | 63456 |
| ecd3ea07309dd8a6b62b2f90fd8c60fa92b2:subagent:1:subagent_001_c0050e8b:4 | 20800 | 16256 | -4544 | 31088 | 32640 | 1808 | 173424 |
| ecd3ea07309dd8a6b62b2f90fd8c60fa92b2:subagent:2:subagent_002_b8b3c25e:3 | 19200 | 16000 | -3200 | 15456 | 49792 | 288 | 124272 |
| ecd3ea07309dd8a6b62b2f90fd8c60fa92b2:subagent:1:subagent_001_c0050e8b:3 | 16000 | 16256 | 256 | 47168 | 16256 | 2112 | 139344 |
| ecd3ea07309dd8a6b62b2f90fd8c60fa92b2:subagent:4:subagent_004_4e65601c:3 | 0 | 64 | 64 | 8928 | 56000 | 608 | 130736 |
| ecd3ea07309dd8a6b62b2f90fd8c60fa92b2:subagent:4:subagent_004_4e65601c:4 | 0 | 64 | 64 | 10224 | 54464 | 848 | 154464 |

### tlru@65536

First divergence 7ff48bb238572dba164f441fc274d0cb6e52:subagent:6:subagent_006_930af4ca:1 | Request-level abs diff 0.0878 pp (net -0.0878 pp, cancellation gap 0.0000 pp, divergent 1/95)

Completion order flipped True, active request delta 0

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 7ff48bb238572dba164f441fc274d0cb6e52:subagent:6:subagent_006_930af4ca:1 | 15808 | 15040 | -768 | 17472 | 47104 | 960 | 101024 |

### priority@65536

First divergence ecd3ea07309dd8a6b62b2f90fd8c60fa92b2:subagent:3:subagent_003_cc8b1c42:1 | Request-level abs diff 2.3554 pp (net +1.4630 pp, cancellation gap 0.8924 pp, divergent 8/95)

Completion order flipped True, active request delta -3

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 7ff48bb238572dba164f441fc274d0cb6e52:subagent:5:subagent_005_28b2ba7c:1 | 8192 | 16576 | 8384 | 10688 | 53120 | 1728 | 78976 |
| ecd3ea07309dd8a6b62b2f90fd8c60fa92b2:subagent:3:subagent_003_cc8b1c42:1 | 0 | 4096 | 4096 | 36992 | 27136 | 1408 | 22672 |
| ecd3ea07309dd8a6b62b2f90fd8c60fa92b2:subagent:1:subagent_001_c0050e8b:3 | 16000 | 18176 | 2176 | 47104 | 18176 | 256 | 150288 |
| ecd3ea07309dd8a6b62b2f90fd8c60fa92b2:subagent:1:subagent_001_c0050e8b:1 | 16000 | 14016 | -1984 | 31360 | 32448 | 1728 | 74880 |
| ecd3ea07309dd8a6b62b2f90fd8c60fa92b2:subagent:4:subagent_004_4e65601c:1 | 1920 | 0 | -1920 | 64752 | 0 | 784 | 55504 |
| ecd3ea07309dd8a6b62b2f90fd8c60fa92b2:subagent:1:subagent_001_c0050e8b:2 | 16000 | 17920 | 1920 | 3840 | 60352 | 1344 | 115488 |
| ecd3ea07309dd8a6b62b2f90fd8c60fa92b2:subagent:4:subagent_004_4e65601c:3 | 0 | 64 | 64 | 8768 | 56448 | 320 | 143696 |
| ecd3ea07309dd8a6b62b2f90fd8c60fa92b2:subagent:4:subagent_004_4e65601c:4 | 0 | 64 | 64 | 12848 | 52480 | 208 | 168672 |
