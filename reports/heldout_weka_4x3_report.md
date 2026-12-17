# KV cache evaluation

MAE 0.3197 pp, MaxAE 0.6974 pp

Gate True, excellence True, stretch (0.3 pp) False

## Evaluation matrix

| Policy | KV slots | Server | Simulator | Error (pp) | Absolute (pp) | Server requests | Failed | Sim requests | Failed | Repeat SD (pp) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| lru | 28672 | 33.11% | 33.34% | 0.2325 | 0.2325 | 59 | 0 | 59 | 0 | N/A |
| slru | 28672 | 34.63% | 34.63% | 0.0000 | 0.0000 | 59 | 0 | 59 | 0 | N/A |
| tlru | 28672 | 33.57% | 33.57% | 0.0000 | 0.0000 | 59 | 0 | 59 | 0 | N/A |
| priority | 28672 | 34.53% | 34.76% | 0.2325 | 0.2325 | 59 | 0 | 59 | 0 | N/A |
| lru | 45056 | 44.41% | 43.71% | -0.6974 | 0.6974 | 59 | 0 | 59 | 0 | 0.3551 |
| slru | 45056 | 43.84% | 43.15% | -0.6974 | 0.6974 | 59 | 0 | 59 | 0 | 0.0000 |
| tlru | 45056 | 43.73% | 43.32% | -0.4068 | 0.4068 | 59 | 0 | 59 | 0 | N/A |
| priority | 45056 | 43.50% | 43.04% | -0.4577 | 0.4577 | 59 | 0 | 59 | 0 | N/A |
| lru | 65536 | 58.31% | 58.07% | -0.2325 | 0.2325 | 59 | 0 | 59 | 0 | N/A |
| slru | 65536 | 58.70% | 58.63% | -0.0726 | 0.0726 | 59 | 0 | 59 | 0 | N/A |
| tlru | 65536 | 59.82% | 59.56% | -0.2615 | 0.2615 | 59 | 0 | 59 | 0 | N/A |
| priority | 65536 | 57.40% | 56.85% | -0.5449 | 0.5449 | 59 | 0 | 59 | 0 | N/A |

| Policy | MAE (pp) |
| --- | --- |
| lru | 0.3875 |
| slru | 0.2567 |
| tlru | 0.2228 |
| priority | 0.4117 |

| KV slots | MAE (pp) |
| --- | --- |
| 28672 | 0.1162 |
| 45056 | 0.5648 |
| 65536 | 0.2779 |

## Capacity plan

| KV slots | Server best | Hit rate | Sim best | Hit rate | Spearman | Kendall |
| --- | --- | --- | --- | --- | --- | --- |
| 28672 | slru | 34.63% | priority | 34.76% | 0.8000 | 0.6667 |
| 45056 | lru | 44.41% | lru | 43.71% | 0.8000 | 0.6667 |
| 65536 | tlru | 59.82% | tlru | 59.56% | 1.0000 | 1.0000 |

| Target | Server minimum | Policy | Sim minimum | Policy |
| --- | --- | --- | --- | --- |
| 50.00% | 65536 | tlru | 65536 | tlru |
| 70.00% | N/A | N/A | N/A | N/A |
| 85.00% | N/A | N/A | N/A | N/A |

## Repeat statistics

```json
{
  "lru@45056": {
    "runs": 3,
    "hit_rates_pct": [
      44.4097,
      44.8747,
      45.1072
    ],
    "mean_pct": 44.7972,
    "std_pp": 0.3551,
    "range_pp": 0.6974
  },
  "slru@45056": {
    "runs": 3,
    "hit_rates_pct": [
      43.8431,
      43.8431,
      43.8431
    ],
    "mean_pct": 43.8431,
    "std_pp": 0.0,
    "range_pp": 0.0
  }
}
```

## Ablations

```json
[
  {
    "tier": "1_naive_serial_page_lru",
    "mae_pp": 30.2179,
    "max_abs_error_pp": 41.6055,
    "passes_gate": false,
    "passes_excellence": false
  },
  {
    "tier": "2_uncalibrated_linear_closed_loop_hisim",
    "mae_pp": 2.0777,
    "max_abs_error_pp": 4.2281,
    "passes_gate": false,
    "passes_excellence": false
  },
  {
    "tier": "3_calibrated_calibrated_ml_closed_loop_hisim",
    "mae_pp": 0.3197,
    "max_abs_error_pp": 0.6974,
    "passes_gate": true,
    "passes_excellence": true,
    "passes_stretch_0_3pp": false
  }
]
```

## Divergences

### lru@28672

First divergence 748b75ff61b2e460c3a0da7db15be271afa0:subagent:1:subagent_001_1e35a06d:0

Completion order flipped False, active request delta 0

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 748b75ff61b2e460c3a0da7db15be271afa0:subagent:1:subagent_001_1e35a06d:0 | 15936 | 0 | -15936 | 19184 | 3008 | 6464 | 0 |
| 748b75ff61b2e460c3a0da7db15be271afa0:subagent:2:subagent_002_555e1c12:0 | 0 | 15936 | 15936 | 12256 | 15936 | 480 | 17136 |
| 748b75ff61b2e460c3a0da7db15be271afa0:subagent:1:subagent_001_1e35a06d:1 | 4096 | 6144 | 2048 | 21088 | 6144 | 1440 | 48688 |

### slru@28672

First divergence 748b75ff61b2e460c3a0da7db15be271afa0:subagent:1:subagent_001_1e35a06d:0

Completion order flipped False, active request delta 0

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 748b75ff61b2e460c3a0da7db15be271afa0:subagent:1:subagent_001_1e35a06d:0 | 15936 | 0 | -15936 | 19184 | 3008 | 6464 | 0 |
| 748b75ff61b2e460c3a0da7db15be271afa0:subagent:2:subagent_002_555e1c12:0 | 0 | 15936 | 15936 | 12256 | 15936 | 480 | 17136 |

### tlru@28672

First divergence 748b75ff61b2e460c3a0da7db15be271afa0:subagent:1:subagent_001_1e35a06d:0

Completion order flipped False, active request delta 0

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 748b75ff61b2e460c3a0da7db15be271afa0:subagent:1:subagent_001_1e35a06d:0 | 15936 | 0 | -15936 | 19184 | 3008 | 6464 | 0 |
| 748b75ff61b2e460c3a0da7db15be271afa0:subagent:2:subagent_002_555e1c12:0 | 0 | 15936 | 15936 | 12256 | 15936 | 480 | 17136 |

### priority@28672

First divergence 748b75ff61b2e460c3a0da7db15be271afa0:subagent:1:subagent_001_1e35a06d:0

Completion order flipped False, active request delta 0

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 748b75ff61b2e460c3a0da7db15be271afa0:subagent:1:subagent_001_1e35a06d:0 | 15936 | 0 | -15936 | 19184 | 3008 | 6464 | 0 |
| 748b75ff61b2e460c3a0da7db15be271afa0:subagent:2:subagent_002_555e1c12:0 | 0 | 15936 | 15936 | 12256 | 15936 | 480 | 17136 |
| e4651429d2af8cb77124d4315de492809f70:subagent:1:subagent_001_d9fc8945:1 | 0 | 2048 | 2048 | 25888 | 2048 | 736 | 26896 |

### lru@45056

First divergence 748b75ff61b2e460c3a0da7db15be271afa0:subagent:1:subagent_001_1e35a06d:0

Completion order flipped False, active request delta 0

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 748b75ff61b2e460c3a0da7db15be271afa0:subagent:4:subagent_004_7e1136bc:2 | 22336 | 832 | -21504 | 43696 | 832 | 528 | 214688 |
| 748b75ff61b2e460c3a0da7db15be271afa0:subagent:5:subagent_005_931fa04b:2 | 832 | 22336 | 21504 | 20944 | 23360 | 752 | 237440 |
| 748b75ff61b2e460c3a0da7db15be271afa0:subagent:1:subagent_001_1e35a06d:0 | 15936 | 0 | -15936 | 1696 | 20480 | 22832 | 0 |
| 748b75ff61b2e460c3a0da7db15be271afa0:subagent:2:subagent_002_555e1c12:0 | 0 | 15936 | 15936 | 18208 | 26112 | 704 | 976 |
| 748b75ff61b2e460c3a0da7db15be271afa0:subagent:1:subagent_001_1e35a06d:1 | 22080 | 15936 | -6144 | 24608 | 18880 | 1536 | 24224 |

### slru@45056

First divergence 748b75ff61b2e460c3a0da7db15be271afa0:subagent:1:subagent_001_1e35a06d:0

Completion order flipped False, active request delta 0

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 748b75ff61b2e460c3a0da7db15be271afa0:subagent:1:subagent_001_1e35a06d:0 | 15936 | 0 | -15936 | 1696 | 20480 | 22832 | 0 |
| 748b75ff61b2e460c3a0da7db15be271afa0:subagent:2:subagent_002_555e1c12:0 | 0 | 15936 | 15936 | 18208 | 26112 | 704 | 976 |
| 748b75ff61b2e460c3a0da7db15be271afa0:subagent:1:subagent_001_1e35a06d:1 | 22080 | 15936 | -6144 | 24608 | 18880 | 1536 | 24224 |

### tlru@45056

First divergence 748b75ff61b2e460c3a0da7db15be271afa0:subagent:1:subagent_001_1e35a06d:0

Completion order flipped False, active request delta 0

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 748b75ff61b2e460c3a0da7db15be271afa0:subagent:1:subagent_001_1e35a06d:0 | 15936 | 0 | -15936 | 1696 | 20480 | 22832 | 0 |
| 748b75ff61b2e460c3a0da7db15be271afa0:subagent:2:subagent_002_555e1c12:0 | 0 | 15936 | 15936 | 18208 | 26112 | 704 | 976 |
| 748b75ff61b2e460c3a0da7db15be271afa0:subagent:1:subagent_001_1e35a06d:1 | 20032 | 16384 | -3648 | 24608 | 19328 | 1088 | 23776 |
| 748b75ff61b2e460c3a0da7db15be271afa0:main:5 | 0 | 64 | 64 | 43712 | 64 | 1280 | 445312 |

### priority@45056

First divergence 748b75ff61b2e460c3a0da7db15be271afa0:subagent:1:subagent_001_1e35a06d:0

Completion order flipped False, active request delta 0

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 748b75ff61b2e460c3a0da7db15be271afa0:subagent:4:subagent_004_7e1136bc:2 | 22336 | 0 | -22336 | 43696 | 0 | 1360 | 220512 |
| 748b75ff61b2e460c3a0da7db15be271afa0:subagent:5:subagent_005_931fa04b:2 | 0 | 22336 | 22336 | 21056 | 22528 | 1472 | 243152 |
| 748b75ff61b2e460c3a0da7db15be271afa0:subagent:1:subagent_001_1e35a06d:0 | 15936 | 0 | -15936 | 1696 | 20480 | 22832 | 0 |
| 748b75ff61b2e460c3a0da7db15be271afa0:subagent:2:subagent_002_555e1c12:0 | 0 | 15936 | 15936 | 18192 | 26112 | 720 | 992 |
| 748b75ff61b2e460c3a0da7db15be271afa0:subagent:1:subagent_001_1e35a06d:1 | 20032 | 15936 | -4096 | 24592 | 18880 | 1552 | 24240 |
| 748b75ff61b2e460c3a0da7db15be271afa0:main:5 | 0 | 64 | 64 | 43712 | 64 | 1280 | 447744 |

### lru@65536

First divergence 748b75ff61b2e460c3a0da7db15be271afa0:subagent:1:subagent_001_1e35a06d:0

Completion order flipped False, active request delta 0

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 748b75ff61b2e460c3a0da7db15be271afa0:subagent:1:subagent_001_1e35a06d:0 | 15936 | 0 | -15936 | 1696 | 20480 | 43312 | 0 |
| 748b75ff61b2e460c3a0da7db15be271afa0:subagent:2:subagent_002_555e1c12:0 | 0 | 15936 | 15936 | 1696 | 43008 | 20784 | 0 |
| 0470d446a4514dfe0c6ad0be92853bd13287:subagent:1:subagent_001_28e3add7:1 | 10048 | 8192 | -1856 | 31520 | 32576 | 1440 | 202624 |
| 61e3eb63c3a5bb497d6857c036d11e1d225d:subagent:2:subagent_002_f0036ffc:2 | 10240 | 10048 | -192 | 54640 | 10048 | 848 | 187696 |

### slru@65536

First divergence 748b75ff61b2e460c3a0da7db15be271afa0:subagent:1:subagent_001_1e35a06d:0

Completion order flipped False, active request delta 0

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 748b75ff61b2e460c3a0da7db15be271afa0:subagent:1:subagent_001_1e35a06d:0 | 15936 | 0 | -15936 | 1696 | 20480 | 43312 | 0 |
| 748b75ff61b2e460c3a0da7db15be271afa0:subagent:2:subagent_002_555e1c12:0 | 0 | 15936 | 15936 | 1696 | 43008 | 20784 | 0 |
| 748b75ff61b2e460c3a0da7db15be271afa0:subagent:5:subagent_005_931fa04b:0 | 22080 | 21440 | -640 | 4208 | 60608 | 672 | 20464 |

### tlru@65536

First divergence 748b75ff61b2e460c3a0da7db15be271afa0:subagent:1:subagent_001_1e35a06d:0

Completion order flipped False, active request delta 0

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 748b75ff61b2e460c3a0da7db15be271afa0:subagent:1:subagent_001_1e35a06d:0 | 15936 | 0 | -15936 | 1696 | 20480 | 43312 | 0 |
| 748b75ff61b2e460c3a0da7db15be271afa0:subagent:2:subagent_002_555e1c12:0 | 0 | 15936 | 15936 | 1696 | 43008 | 20784 | 0 |
| 0470d446a4514dfe0c6ad0be92853bd13287:subagent:1:subagent_001_28e3add7:1 | 10048 | 16384 | 6336 | 24128 | 40768 | 640 | 197728 |
| 61e3eb63c3a5bb497d6857c036d11e1d225d:subagent:2:subagent_002_f0036ffc:2 | 16384 | 10048 | -6336 | 54640 | 10048 | 848 | 183600 |
| 61e3eb63c3a5bb497d6857c036d11e1d225d:subagent:1:subagent_001_05f44560:3 | 22336 | 20224 | -2112 | 39328 | 24320 | 1888 | 216272 |
| e4651429d2af8cb77124d4315de492809f70:subagent:1:subagent_001_d9fc8945:5 | 2048 | 0 | -2048 | 23936 | 39744 | 1808 | 69392 |
| 0470d446a4514dfe0c6ad0be92853bd13287:subagent:7:subagent_007_c36dc180:0 | 16384 | 17664 | 1280 | 28032 | 36544 | 944 | 281264 |
| 748b75ff61b2e460c3a0da7db15be271afa0:subagent:4:subagent_004_7e1136bc:3 | 15936 | 16384 | 448 | 20224 | 45056 | 256 | 173424 |
| 0470d446a4514dfe0c6ad0be92853bd13287:subagent:1:subagent_001_28e3add7:2 | 22336 | 22464 | 128 | 15696 | 48832 | 1008 | 217440 |

### priority@65536

First divergence 748b75ff61b2e460c3a0da7db15be271afa0:subagent:1:subagent_001_1e35a06d:0

Completion order flipped False, active request delta 0

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 748b75ff61b2e460c3a0da7db15be271afa0:subagent:1:subagent_001_1e35a06d:0 | 15936 | 0 | -15936 | 1696 | 20480 | 43312 | 0 |
| 748b75ff61b2e460c3a0da7db15be271afa0:subagent:2:subagent_002_555e1c12:0 | 0 | 15936 | 15936 | 1696 | 43008 | 20784 | 0 |
| 0470d446a4514dfe0c6ad0be92853bd13287:subagent:1:subagent_001_28e3add7:2 | 20288 | 22656 | 2368 | 15680 | 49216 | 640 | 241456 |
| e4651429d2af8cb77124d4315de492809f70:subagent:1:subagent_001_d9fc8945:5 | 2048 | 0 | -2048 | 23936 | 39744 | 1808 | 75344 |
| 61e3eb63c3a5bb497d6857c036d11e1d225d:subagent:2:subagent_002_f0036ffc:2 | 2048 | 0 | -2048 | 63728 | 0 | 1808 | 184560 |
| 61e3eb63c3a5bb497d6857c036d11e1d225d:subagent:1:subagent_001_05f44560:3 | 21888 | 20416 | -1472 | 39328 | 24512 | 1696 | 240464 |
| 748b75ff61b2e460c3a0da7db15be271afa0:subagent:3:subagent_003_ce3b4898:0 | 17472 | 16384 | -1088 | 15296 | 48512 | 1680 | 15328 |
| 748b75ff61b2e460c3a0da7db15be271afa0:subagent:5:subagent_005_931fa04b:0 | 22336 | 21632 | -704 | 2880 | 60800 | 1808 | 27744 |
| 0470d446a4514dfe0c6ad0be92853bd13287:subagent:1:subagent_001_28e3add7:1 | 1856 | 2048 | 192 | 40576 | 24576 | 384 | 205664 |
