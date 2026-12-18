# KV cache evaluation

MAE 1.5952 pp, MaxAE 7.2721 pp

Gate False, excellence False, stretch (0.3 pp) False

## Evaluation matrix

| Policy | KV slots | Server | Simulator | Error (pp) | Absolute (pp) | Server requests | Failed | Sim requests | Failed | Repeat SD (pp) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| lru | 28672 | 33.21% | 33.21% | 0.0000 | 0.0000 | 59 | 0 | 59 | 0 | N/A |
| slru | 28672 | 34.61% | 34.61% | 0.0000 | 0.0000 | 59 | 0 | 59 | 0 | N/A |
| tlru | 28672 | 34.14% | 34.14% | 0.0000 | 0.0000 | 59 | 0 | 59 | 0 | N/A |
| priority | 28672 | 35.54% | 35.54% | 0.0000 | 0.0000 | 59 | 0 | 59 | 0 | N/A |
| lru | 45056 | 48.06% | 50.71% | 2.6444 | 2.6444 | 59 | 0 | 59 | 0 | 1.8581 |
| slru | 45056 | 44.32% | 51.59% | 7.2721 | 7.2721 | 59 | 0 | 59 | 0 | N/A |
| tlru | 45056 | 49.47% | 51.63% | 2.1649 | 2.1649 | 59 | 0 | 59 | 0 | N/A |
| priority | 45056 | 42.41% | 47.03% | 4.6131 | 4.6131 | 59 | 0 | 59 | 0 | 2.8899 |
| lru | 65536 | 64.61% | 64.28% | -0.3342 | 0.3342 | 59 | 0 | 59 | 0 | N/A |
| slru | 65536 | 65.35% | 64.86% | -0.4940 | 0.4940 | 59 | 0 | 59 | 0 | N/A |
| tlru | 65536 | 63.31% | 64.31% | 0.9953 | 0.9953 | 59 | 0 | 59 | 0 | N/A |
| priority | 65536 | 62.32% | 62.95% | 0.6248 | 0.6248 | 59 | 0 | 59 | 0 | N/A |

| Policy | MAE (pp) |
| --- | --- |
| lru | 0.9929 |
| slru | 2.5887 |
| tlru | 1.0534 |
| priority | 1.7460 |

| KV slots | MAE (pp) |
| --- | --- |
| 28672 | 0.0000 |
| 45056 | 4.1736 |
| 65536 | 0.6121 |

## Capacity plan

| KV slots | Server best | Hit rate | Sim best | Hit rate | Spearman | Kendall |
| --- | --- | --- | --- | --- | --- | --- |
| 28672 | priority | 35.54% | priority | 35.54% | 1.0000 | 1.0000 |
| 45056 | tlru | 49.47% | tlru | 51.63% | 0.8000 | 0.6667 |
| 65536 | slru | 65.35% | slru | 64.86% | 0.8000 | 0.6667 |

| Target | Server minimum | Policy | Sim minimum | Policy |
| --- | --- | --- | --- | --- |
| 50.00% | 65536 | slru | 45056 | tlru |
| 70.00% | N/A | N/A | N/A | N/A |
| 85.00% | N/A | N/A | N/A | N/A |

## Repeat statistics

```json
{
  "lru@45056": {
    "runs": 3,
    "hit_rates_pct": [
      48.0639,
      51.2822,
      48.0639
    ],
    "mean_pct": 49.1367,
    "std_pp": 1.8581,
    "range_pp": 3.2183
  },
  "priority@45056": {
    "runs": 3,
    "hit_rates_pct": [
      42.4119,
      46.9742,
      47.7661
    ],
    "mean_pct": 45.7174,
    "std_pp": 2.8899,
    "range_pp": 5.3542
  }
}
```

## Ablations

```json
[
  {
    "tier": "1_naive_serial_page_lru",
    "mae_pp": 27.5651,
    "max_abs_error_pp": 41.4965,
    "passes_gate": false,
    "passes_excellence": false
  },
  {
    "tier": "2_uncalibrated_linear_closed_loop_hisim",
    "mae_pp": 4.2929,
    "max_abs_error_pp": 9.9673,
    "passes_gate": false,
    "passes_excellence": false
  },
  {
    "tier": "3_calibrated_calibrated_ml_closed_loop_hisim",
    "mae_pp": 1.5952,
    "max_abs_error_pp": 7.2721,
    "passes_gate": false,
    "passes_excellence": false,
    "passes_stretch_0_3pp": false
  }
]
```

## Divergences

### lru@28672

First divergence N/A | Request-level abs diff 0.0000 pp (net +0.0000 pp, cancellation gap 0.0000 pp, divergent 0/59)

Completion order flipped False, active request delta 0

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |

### slru@28672

First divergence N/A | Request-level abs diff 0.0000 pp (net +0.0000 pp, cancellation gap 0.0000 pp, divergent 0/59)

Completion order flipped False, active request delta 0

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |

### tlru@28672

First divergence N/A | Request-level abs diff 0.0000 pp (net +0.0000 pp, cancellation gap 0.0000 pp, divergent 0/59)

Completion order flipped False, active request delta 0

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |

### priority@28672

First divergence N/A | Request-level abs diff 0.0000 pp (net +0.0000 pp, cancellation gap 0.0000 pp, divergent 0/59)

Completion order flipped False, active request delta 0

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |

### lru@45056

First divergence 748b75ff61b2e460c3a0da7db15be271afa0:subagent:4:subagent_004_7e1136bc:0 | Request-level abs diff 5.8845 pp (net +2.6444 pp, cancellation gap 3.2401 pp, divergent 9/59)

Completion order flipped False, active request delta -1

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| e4651429d2af8cb77124d4315de492809f70:subagent:1:subagent_001_d9fc8945:5 | 0 | 20928 | 20928 | 720 | 42368 | 880 | 231024 |
| 748b75ff61b2e460c3a0da7db15be271afa0:subagent:4:subagent_004_7e1136bc:0 | 22336 | 15936 | -6400 | 9504 | 35520 | 32 | 54160 |
| 748b75ff61b2e460c3a0da7db15be271afa0:subagent:5:subagent_005_931fa04b:0 | 15936 | 22336 | 6400 | 22080 | 22336 | 640 | 63664 |
| 748b75ff61b2e460c3a0da7db15be271afa0:subagent:5:subagent_005_931fa04b:1 | 15936 | 22336 | 6400 | 11392 | 32576 | 1088 | 95568 |
| 61e3eb63c3a5bb497d6857c036d11e1d225d:subagent:1:subagent_001_05f44560:2 | 13696 | 7552 | -6144 | 36064 | 7552 | 1440 | 271280 |
| 748b75ff61b2e460c3a0da7db15be271afa0:subagent:4:subagent_004_7e1136bc:3 | 0 | 2752 | 2752 | 40368 | 2752 | 1936 | 167344 |
| 748b75ff61b2e460c3a0da7db15be271afa0:subagent:5:subagent_005_931fa04b:2 | 23936 | 22464 | -1472 | 21984 | 22464 | 608 | 112288 |
| 748b75ff61b2e460c3a0da7db15be271afa0:subagent:4:subagent_004_7e1136bc:2 | 22336 | 23424 | 1088 | 1632 | 43008 | 416 | 110784 |
| e4651429d2af8cb77124d4315de492809f70:subagent:1:subagent_001_d9fc8945:3 | 7552 | 7296 | -256 | 36176 | 7296 | 1584 | 99664 |

### slru@45056

First divergence e4651429d2af8cb77124d4315de492809f70:subagent:1:subagent_001_d9fc8945:1 | Request-level abs diff 10.5558 pp (net +7.2721 pp, cancellation gap 3.2837 pp, divergent 16/59)

Completion order flipped False, active request delta 0

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0470d446a4514dfe0c6ad0be92853bd13287:subagent:1:subagent_001_28e3add7:2 | 0 | 23616 | 23616 | 2688 | 41728 | 624 | 352496 |
| 748b75ff61b2e460c3a0da7db15be271afa0:subagent:4:subagent_004_7e1136bc:2 | 0 | 22656 | 22656 | 2768 | 42240 | 48 | 92880 |
| e4651429d2af8cb77124d4315de492809f70:subagent:1:subagent_001_d9fc8945:5 | 0 | 19712 | 19712 | 2752 | 41152 | 64 | 213568 |
| 61e3eb63c3a5bb497d6857c036d11e1d225d:subagent:1:subagent_001_05f44560:3 | 13184 | 19264 | 6080 | 14336 | 30080 | 640 | 303216 |
| 61e3eb63c3a5bb497d6857c036d11e1d225d:subagent:1:subagent_001_05f44560:2 | 19264 | 13696 | -5568 | 30368 | 13696 | 992 | 255408 |
| 61e3eb63c3a5bb497d6857c036d11e1d225d:subagent:2:subagent_002_f0036ffc:3 | 19264 | 13696 | -5568 | 31312 | 13696 | 48 | 286240 |
| e4651429d2af8cb77124d4315de492809f70:subagent:1:subagent_001_d9fc8945:1 | 8192 | 10240 | 2048 | 33936 | 10240 | 880 | 8480 |
| 748b75ff61b2e460c3a0da7db15be271afa0:subagent:4:subagent_004_7e1136bc:3 | 832 | 2752 | 1920 | 40368 | 2752 | 1936 | 150704 |
| 61e3eb63c3a5bb497d6857c036d11e1d225d:subagent:2:subagent_002_f0036ffc:2 | 19264 | 20928 | 1664 | 23888 | 20928 | 240 | 216320 |
| 748b75ff61b2e460c3a0da7db15be271afa0:subagent:3:subagent_003_ce3b4898:0 | 20736 | 19136 | -1600 | 10240 | 31424 | 1344 | 37040 |

### tlru@45056

First divergence 748b75ff61b2e460c3a0da7db15be271afa0:subagent:4:subagent_004_7e1136bc:0 | Request-level abs diff 5.0999 pp (net +2.1649 pp, cancellation gap 2.9350 pp, divergent 9/59)

Completion order flipped False, active request delta -1

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| e4651429d2af8cb77124d4315de492809f70:subagent:1:subagent_001_d9fc8945:5 | 2048 | 17664 | 15616 | 4800 | 39104 | 64 | 221440 |
| 748b75ff61b2e460c3a0da7db15be271afa0:subagent:4:subagent_004_7e1136bc:0 | 22336 | 15936 | -6400 | 8192 | 36416 | 448 | 42288 |
| 748b75ff61b2e460c3a0da7db15be271afa0:subagent:5:subagent_005_931fa04b:0 | 15936 | 22336 | 6400 | 22080 | 22336 | 640 | 50480 |
| 748b75ff61b2e460c3a0da7db15be271afa0:subagent:5:subagent_005_931fa04b:1 | 17088 | 22336 | 5248 | 11392 | 33472 | 192 | 85584 |
| 748b75ff61b2e460c3a0da7db15be271afa0:subagent:4:subagent_004_7e1136bc:1 | 22336 | 19136 | -3200 | 15488 | 29376 | 192 | 81488 |
| 748b75ff61b2e460c3a0da7db15be271afa0:subagent:3:subagent_003_ce3b4898:2 | 19008 | 15936 | -3072 | 18768 | 24384 | 1904 | 106736 |
| 748b75ff61b2e460c3a0da7db15be271afa0:subagent:4:subagent_004_7e1136bc:3 | 0 | 2752 | 2752 | 40368 | 2752 | 1936 | 158576 |
| 748b75ff61b2e460c3a0da7db15be271afa0:subagent:5:subagent_005_931fa04b:2 | 20352 | 22336 | 1984 | 21984 | 22336 | 736 | 103520 |
| e4651429d2af8cb77124d4315de492809f70:subagent:1:subagent_001_d9fc8945:3 | 7552 | 7296 | -256 | 36176 | 7296 | 1584 | 89680 |

### priority@45056

First divergence 748b75ff61b2e460c3a0da7db15be271afa0:subagent:1:subagent_001_1e35a06d:1 | Request-level abs diff 20.3197 pp (net +4.6131 pp, cancellation gap 15.7065 pp, divergent 22/59)

Completion order flipped False, active request delta 0

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0470d446a4514dfe0c6ad0be92853bd13287:subagent:1:subagent_001_28e3add7:2 | 0 | 23616 | 23616 | 3312 | 41728 | 0 | 391616 |
| 61e3eb63c3a5bb497d6857c036d11e1d225d:subagent:2:subagent_002_f0036ffc:3 | 21376 | 0 | -21376 | 44880 | 0 | 176 | 319840 |
| e4651429d2af8cb77124d4315de492809f70:subagent:1:subagent_001_d9fc8945:5 | 0 | 20928 | 20928 | 704 | 42368 | 896 | 235392 |
| 61e3eb63c3a5bb497d6857c036d11e1d225d:subagent:2:subagent_002_f0036ffc:2 | 0 | 20928 | 20928 | 23888 | 20928 | 240 | 236096 |
| 61e3eb63c3a5bb497d6857c036d11e1d225d:subagent:1:subagent_001_05f44560:2 | 19264 | 0 | -19264 | 43936 | 0 | 1120 | 275312 |
| 61e3eb63c3a5bb497d6857c036d11e1d225d:subagent:1:subagent_001_05f44560:3 | 0 | 19264 | 19264 | 13568 | 30720 | 768 | 351152 |
| 0470d446a4514dfe0c6ad0be92853bd13287:subagent:1:subagent_001_28e3add7:1 | 10240 | 0 | -10240 | 43776 | 0 | 1280 | 357296 |
| 748b75ff61b2e460c3a0da7db15be271afa0:subagent:3:subagent_003_ce3b4898:0 | 15936 | 6848 | -9088 | 22848 | 19136 | 1024 | 38640 |
| e4651429d2af8cb77124d4315de492809f70:subagent:2:subagent_002_9b7ecf72:0 | 0 | 7424 | 7424 | 14336 | 29952 | 768 | 379312 |
| 748b75ff61b2e460c3a0da7db15be271afa0:subagent:3:subagent_003_ce3b4898:1 | 8880 | 15936 | 7056 | 26688 | 17984 | 384 | 84496 |

### lru@65536

First divergence e4651429d2af8cb77124d4315de492809f70:subagent:1:subagent_001_d9fc8945:3 | Request-level abs diff 10.0690 pp (net -0.3342 pp, cancellation gap 9.7348 pp, divergent 11/59)

Completion order flipped True, active request delta 3

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 748b75ff61b2e460c3a0da7db15be271afa0:subagent:5:subagent_005_931fa04b:2 | 256 | 23936 | 23680 | 9424 | 54400 | 1648 | 30064 |
| 0470d446a4514dfe0c6ad0be92853bd13287:subagent:1:subagent_001_28e3add7:2 | 23616 | 704 | -22912 | 64336 | 704 | 496 | 173712 |
| 61e3eb63c3a5bb497d6857c036d11e1d225d:subagent:1:subagent_001_05f44560:2 | 19264 | 4224 | -15040 | 31136 | 33600 | 800 | 150784 |
| 0470d446a4514dfe0c6ad0be92853bd13287:subagent:1:subagent_001_28e3add7:1 | 10048 | 23104 | 13056 | 20624 | 44480 | 416 | 130464 |
| 748b75ff61b2e460c3a0da7db15be271afa0:subagent:6:subagent_006_6ba1c2bb:0 | 6400 | 10944 | 4544 | 22352 | 42048 | 1072 | 132656 |
| 748b75ff61b2e460c3a0da7db15be271afa0:subagent:4:subagent_004_7e1136bc:3 | 22336 | 18240 | -4096 | 6800 | 58368 | 368 | 70224 |
| 61e3eb63c3a5bb497d6857c036d11e1d225d:subagent:2:subagent_002_f0036ffc:3 | 21376 | 19264 | -2112 | 12304 | 52032 | 1200 | 169616 |
| 748b75ff61b2e460c3a0da7db15be271afa0:subagent:3:subagent_003_ce3b4898:0 | 20736 | 22336 | 1600 | 9488 | 55808 | 176 | 12208 |
| e4651429d2af8cb77124d4315de492809f70:subagent:3:subagent_003_2f542886:0 | 16384 | 15488 | -896 | 25792 | 39616 | 128 | 212256 |
| 61e3eb63c3a5bb497d6857c036d11e1d225d:subagent:1:subagent_001_05f44560:3 | 22336 | 21696 | -640 | 42416 | 21696 | 1424 | 216352 |

### slru@65536

First divergence e4651429d2af8cb77124d4315de492809f70:subagent:1:subagent_001_d9fc8945:3 | Request-level abs diff 10.9699 pp (net -0.4940 pp, cancellation gap 10.4758 pp, divergent 12/59)

Completion order flipped True, active request delta 3

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 748b75ff61b2e460c3a0da7db15be271afa0:subagent:5:subagent_005_931fa04b:2 | 0 | 23936 | 23936 | 9424 | 54400 | 1648 | 30064 |
| 748b75ff61b2e460c3a0da7db15be271afa0:subagent:4:subagent_004_7e1136bc:3 | 22336 | 2752 | -19584 | 20928 | 42880 | 1728 | 71584 |
| 0470d446a4514dfe0c6ad0be92853bd13287:subagent:1:subagent_001_28e3add7:2 | 22336 | 2752 | -19584 | 60928 | 2752 | 1856 | 169568 |
| 0470d446a4514dfe0c6ad0be92853bd13287:subagent:1:subagent_001_28e3add7:1 | 10048 | 23104 | 13056 | 20432 | 44480 | 608 | 126880 |
| 61e3eb63c3a5bb497d6857c036d11e1d225d:subagent:1:subagent_001_05f44560:2 | 14336 | 6144 | -8192 | 29632 | 35328 | 576 | 146784 |
| e4651429d2af8cb77124d4315de492809f70:main:1 | 0 | 6528 | 6528 | 13904 | 51008 | 608 | 126880 |
| 61e3eb63c3a5bb497d6857c036d11e1d225d:subagent:2:subagent_002_f0036ffc:3 | 21376 | 19264 | -2112 | 13376 | 51712 | 448 | 163040 |
| 61e3eb63c3a5bb497d6857c036d11e1d225d:subagent:2:subagent_002_f0036ffc:2 | 19264 | 20928 | 1664 | 43536 | 20928 | 1072 | 126880 |
| e4651429d2af8cb77124d4315de492809f70:subagent:3:subagent_003_2f542886:0 | 16384 | 15488 | -896 | 23872 | 39616 | 2048 | 206624 |
| 748b75ff61b2e460c3a0da7db15be271afa0:subagent:6:subagent_006_6ba1c2bb:0 | 10240 | 10752 | 512 | 22864 | 41856 | 752 | 128560 |

### tlru@65536

First divergence e4651429d2af8cb77124d4315de492809f70:subagent:1:subagent_001_d9fc8945:3 | Request-level abs diff 9.9310 pp (net +0.9953 pp, cancellation gap 8.9357 pp, divergent 16/59)

Completion order flipped True, active request delta 3

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 748b75ff61b2e460c3a0da7db15be271afa0:subagent:5:subagent_005_931fa04b:2 | 0 | 23936 | 23936 | 9360 | 54400 | 1712 | 32176 |
| 0470d446a4514dfe0c6ad0be92853bd13287:subagent:1:subagent_001_28e3add7:2 | 22336 | 4800 | -17536 | 58880 | 4800 | 1856 | 176416 |
| 748b75ff61b2e460c3a0da7db15be271afa0:subagent:4:subagent_004_7e1136bc:3 | 22336 | 8896 | -13440 | 16384 | 49024 | 128 | 72032 |
| 0470d446a4514dfe0c6ad0be92853bd13287:subagent:1:subagent_001_28e3add7:1 | 10048 | 23104 | 13056 | 20432 | 44480 | 608 | 140000 |
| e4651429d2af8cb77124d4315de492809f70:main:1 | 2560 | 6528 | 3968 | 13904 | 51008 | 608 | 140000 |
| 61e3eb63c3a5bb497d6857c036d11e1d225d:subagent:1:subagent_001_05f44560:2 | 15552 | 12416 | -3136 | 23232 | 41600 | 704 | 160032 |
| e4651429d2af8cb77124d4315de492809f70:subagent:1:subagent_001_d9fc8945:3 | 20288 | 18112 | -2176 | 3088 | 60416 | 1968 | 23760 |
| 61e3eb63c3a5bb497d6857c036d11e1d225d:subagent:2:subagent_002_f0036ffc:3 | 21376 | 19264 | -2112 | 12992 | 51840 | 704 | 170272 |
| 61e3eb63c3a5bb497d6857c036d11e1d225d:subagent:2:subagent_002_f0036ffc:1 | 0 | 2048 | 2048 | 34304 | 30720 | 512 | 116448 |
| 61e3eb63c3a5bb497d6857c036d11e1d225d:subagent:2:subagent_002_f0036ffc:2 | 19264 | 20928 | 1664 | 43536 | 20928 | 1072 | 140000 |

### priority@65536

First divergence 748b75ff61b2e460c3a0da7db15be271afa0:subagent:3:subagent_003_ce3b4898:0 | Request-level abs diff 12.7715 pp (net +0.6248 pp, cancellation gap 12.1467 pp, divergent 16/59)

Completion order flipped False, active request delta 0

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 748b75ff61b2e460c3a0da7db15be271afa0:subagent:5:subagent_005_931fa04b:2 | 0 | 23936 | 23936 | 9360 | 54400 | 1712 | 33840 |
| 0470d446a4514dfe0c6ad0be92853bd13287:subagent:1:subagent_001_28e3add7:2 | 23616 | 704 | -22912 | 64320 | 704 | 512 | 180960 |
| 748b75ff61b2e460c3a0da7db15be271afa0:subagent:4:subagent_004_7e1136bc:3 | 22336 | 2752 | -19584 | 21056 | 42880 | 1600 | 75168 |
| 0470d446a4514dfe0c6ad0be92853bd13287:subagent:1:subagent_001_28e3add7:1 | 10048 | 23104 | 13056 | 20432 | 44480 | 608 | 137568 |
| 61e3eb63c3a5bb497d6857c036d11e1d225d:subagent:1:subagent_001_05f44560:2 | 11456 | 4096 | -7360 | 31104 | 33280 | 1152 | 158048 |
| e4651429d2af8cb77124d4315de492809f70:main:1 | 0 | 6528 | 6528 | 13904 | 51008 | 608 | 137568 |
| 61e3eb63c3a5bb497d6857c036d11e1d225d:subagent:1:subagent_001_05f44560:3 | 11840 | 17280 | 5440 | 45168 | 17280 | 3088 | 225248 |
| 61e3eb63c3a5bb497d6857c036d11e1d225d:subagent:2:subagent_002_f0036ffc:1 | 8192 | 12288 | 4096 | 24000 | 40960 | 576 | 124320 |
| 61e3eb63c3a5bb497d6857c036d11e1d225d:subagent:2:subagent_002_f0036ffc:3 | 21376 | 19264 | -2112 | 12288 | 51712 | 1536 | 176864 |
| 748b75ff61b2e460c3a0da7db15be271afa0:subagent:3:subagent_003_ce3b4898:0 | 17088 | 19136 | 2048 | 11872 | 52608 | 992 | 13024 |
