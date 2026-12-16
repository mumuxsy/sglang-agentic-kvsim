# KV cache evaluation

MAE 0.5891 pp, MaxAE 1.0098 pp

Gate True, excellence True, stretch (0.3 pp) False

## Evaluation matrix

| Policy | KV slots | Server | Simulator | Error (pp) | Absolute (pp) | Server requests | Failed | Sim requests | Failed | Repeat SD (pp) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| lru | 28672 | 34.08% | 33.34% | -0.7410 | 0.7410 | 59 | 0 | 59 | 0 | N/A |
| slru | 28672 | 35.14% | 34.63% | -0.5085 | 0.5085 | 59 | 0 | 59 | 0 | N/A |
| tlru | 28672 | 34.54% | 33.57% | -0.9735 | 0.9735 | 59 | 0 | 59 | 0 | N/A |
| priority | 28672 | 35.24% | 34.76% | -0.4795 | 0.4795 | 59 | 0 | 59 | 0 | N/A |
| lru | 45056 | 44.41% | 43.76% | -0.6466 | 0.6466 | 59 | 0 | 59 | 0 | 0.0000 |
| slru | 45056 | 43.84% | 43.15% | -0.6974 | 0.6974 | 59 | 0 | 59 | 0 | 0.0000 |
| tlru | 45056 | 43.73% | 43.32% | -0.4068 | 0.4068 | 59 | 0 | 59 | 0 | N/A |
| priority | 45056 | 43.50% | 43.04% | -0.4577 | 0.4577 | 59 | 0 | 59 | 0 | N/A |
| lru | 65536 | 60.19% | 60.33% | 0.1380 | 0.1380 | 59 | 0 | 59 | 0 | N/A |
| slru | 65536 | 58.50% | 59.51% | 1.0098 | 1.0098 | 59 | 0 | 59 | 0 | N/A |
| tlru | 65536 | 59.82% | 59.26% | -0.5594 | 0.5594 | 59 | 0 | 59 | 0 | N/A |
| priority | 65536 | 57.20% | 56.75% | -0.4504 | 0.4504 | 59 | 0 | 59 | 0 | N/A |

| Policy | MAE (pp) |
| --- | --- |
| lru | 0.5085 |
| slru | 0.7386 |
| tlru | 0.6466 |
| priority | 0.4625 |

| KV slots | MAE (pp) |
| --- | --- |
| 28672 | 0.6756 |
| 45056 | 0.5521 |
| 65536 | 0.5394 |

## Capacity plan

| KV slots | Server best | Hit rate | Sim best | Hit rate | Spearman | Kendall |
| --- | --- | --- | --- | --- | --- | --- |
| 28672 | priority | 35.24% | priority | 34.76% | 1.0000 | 1.0000 |
| 45056 | lru | 44.41% | lru | 43.76% | 0.8000 | 0.6667 |
| 65536 | lru | 60.19% | lru | 60.33% | 0.8000 | 0.6667 |

| Target | Server minimum | Policy | Sim minimum | Policy |
| --- | --- | --- | --- | --- |
| 50.00% | 65536 | lru | 65536 | lru |
| 70.00% | N/A | N/A | N/A | N/A |
| 85.00% | N/A | N/A | N/A | N/A |

## Repeat statistics

```json
{
  "lru@45056": {
    "runs": 3,
    "hit_rates_pct": [
      44.4097,
      44.4097,
      44.4097
    ],
    "mean_pct": 44.4097,
    "std_pp": 0.0,
    "range_pp": 0.0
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
    "mae_pp": 29.8299,
    "max_abs_error_pp": 40.632,
    "passes_gate": false,
    "passes_excellence": false
  },
  {
    "tier": "2_uncalibrated_linear_closed_loop_hisim",
    "mae_pp": 1.9476,
    "max_abs_error_pp": 4.2281,
    "passes_gate": true,
    "passes_excellence": false
  },
  {
    "tier": "3_calibrated_calibrated_ml_closed_loop_hisim",
    "mae_pp": 0.5891,
    "max_abs_error_pp": 1.0098,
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
| 748b75ff61b2e460c3a0da7db15be271afa0:subagent:3:subagent_003_ce3b4898:1 | 4096 | 0 | -4096 | 27856 | 0 | 816 | 204752 |
| 61e3eb63c3a5bb497d6857c036d11e1d225d:subagent:2:subagent_002_f0036ffc:3 | 4096 | 0 | -4096 | 28240 | 0 | 432 | 449568 |
| 748b75ff61b2e460c3a0da7db15be271afa0:subagent:1:subagent_001_1e35a06d:1 | 4096 | 6144 | 2048 | 21088 | 6144 | 1440 | 48688 |
| e4651429d2af8cb77124d4315de492809f70:subagent:3:subagent_003_2f542886:0 | 16384 | 15936 | -448 | 10240 | 16384 | 2048 | 495952 |
| 748b75ff61b2e460c3a0da7db15be271afa0:main:5 | 0 | 64 | 64 | 27536 | 64 | 1072 | 556608 |

### slru@28672

First divergence 748b75ff61b2e460c3a0da7db15be271afa0:subagent:1:subagent_001_1e35a06d:0

Completion order flipped False, active request delta 0

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 748b75ff61b2e460c3a0da7db15be271afa0:subagent:1:subagent_001_1e35a06d:0 | 15936 | 0 | -15936 | 19184 | 3008 | 6464 | 0 |
| 748b75ff61b2e460c3a0da7db15be271afa0:subagent:2:subagent_002_555e1c12:0 | 0 | 15936 | 15936 | 12256 | 15936 | 480 | 17136 |
| 748b75ff61b2e460c3a0da7db15be271afa0:subagent:3:subagent_003_ce3b4898:1 | 6144 | 0 | -6144 | 27856 | 0 | 816 | 201552 |
| 748b75ff61b2e460c3a0da7db15be271afa0:subagent:3:subagent_003_ce3b4898:2 | 0 | 4096 | 4096 | 22624 | 4096 | 1952 | 302576 |
| 61e3eb63c3a5bb497d6857c036d11e1d225d:subagent:2:subagent_002_f0036ffc:3 | 4096 | 0 | -4096 | 28240 | 0 | 432 | 438176 |
| e4651429d2af8cb77124d4315de492809f70:subagent:1:subagent_001_d9fc8945:4 | 1152 | 3200 | 2048 | 23904 | 3200 | 1568 | 143536 |
| 748b75ff61b2e460c3a0da7db15be271afa0:subagent:4:subagent_004_7e1136bc:3 | 2048 | 4096 | 2048 | 24480 | 4096 | 96 | 386272 |
| 61e3eb63c3a5bb497d6857c036d11e1d225d:subagent:2:subagent_002_f0036ffc:2 | 2048 | 0 | -2048 | 27728 | 0 | 944 | 362640 |
| e4651429d2af8cb77124d4315de492809f70:subagent:3:subagent_003_2f542886:0 | 16384 | 15936 | -448 | 10240 | 16384 | 2048 | 484560 |
| 748b75ff61b2e460c3a0da7db15be271afa0:main:5 | 0 | 64 | 64 | 27536 | 64 | 1072 | 545216 |

### tlru@28672

First divergence 748b75ff61b2e460c3a0da7db15be271afa0:subagent:1:subagent_001_1e35a06d:0

Completion order flipped False, active request delta 0

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 748b75ff61b2e460c3a0da7db15be271afa0:subagent:1:subagent_001_1e35a06d:0 | 15936 | 0 | -15936 | 19184 | 3008 | 6464 | 0 |
| 748b75ff61b2e460c3a0da7db15be271afa0:subagent:2:subagent_002_555e1c12:0 | 0 | 15936 | 15936 | 12256 | 15936 | 480 | 17136 |
| 748b75ff61b2e460c3a0da7db15be271afa0:subagent:3:subagent_003_ce3b4898:1 | 6144 | 0 | -6144 | 27856 | 0 | 816 | 202704 |
| 0470d446a4514dfe0c6ad0be92853bd13287:subagent:1:subagent_001_28e3add7:2 | 2048 | 0 | -2048 | 27984 | 0 | 688 | 423632 |
| e4651429d2af8cb77124d4315de492809f70:subagent:3:subagent_003_2f542886:0 | 16384 | 15936 | -448 | 10240 | 16384 | 2048 | 493904 |
| 748b75ff61b2e460c3a0da7db15be271afa0:main:5 | 0 | 64 | 64 | 27536 | 64 | 1072 | 554560 |

### priority@28672

First divergence 748b75ff61b2e460c3a0da7db15be271afa0:subagent:1:subagent_001_1e35a06d:0

Completion order flipped False, active request delta 0

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 748b75ff61b2e460c3a0da7db15be271afa0:subagent:1:subagent_001_1e35a06d:0 | 15936 | 0 | -15936 | 19184 | 3008 | 6464 | 0 |
| 748b75ff61b2e460c3a0da7db15be271afa0:subagent:2:subagent_002_555e1c12:0 | 0 | 15936 | 15936 | 12256 | 15936 | 480 | 17136 |
| 748b75ff61b2e460c3a0da7db15be271afa0:subagent:3:subagent_003_ce3b4898:1 | 6144 | 0 | -6144 | 26960 | 0 | 1712 | 200400 |
| 748b75ff61b2e460c3a0da7db15be271afa0:subagent:3:subagent_003_ce3b4898:2 | 6144 | 0 | -6144 | 27872 | 0 | 800 | 296176 |
| e4651429d2af8cb77124d4315de492809f70:subagent:1:subagent_001_d9fc8945:4 | 0 | 3200 | 3200 | 24032 | 3200 | 1440 | 141360 |
| e4651429d2af8cb77124d4315de492809f70:subagent:1:subagent_001_d9fc8945:5 | 0 | 3200 | 3200 | 25056 | 3200 | 416 | 232176 |
| e4651429d2af8cb77124d4315de492809f70:subagent:1:subagent_001_d9fc8945:1 | 0 | 2048 | 2048 | 25888 | 2048 | 736 | 26896 |
| e4651429d2af8cb77124d4315de492809f70:subagent:3:subagent_003_2f542886:0 | 16384 | 15936 | -448 | 10240 | 16384 | 2048 | 483408 |
| 748b75ff61b2e460c3a0da7db15be271afa0:main:5 | 0 | 64 | 64 | 27536 | 64 | 1072 | 544064 |

### lru@45056

First divergence 748b75ff61b2e460c3a0da7db15be271afa0:subagent:1:subagent_001_1e35a06d:0

Completion order flipped False, active request delta 0

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 748b75ff61b2e460c3a0da7db15be271afa0:subagent:4:subagent_004_7e1136bc:2 | 22336 | 832 | -21504 | 43696 | 832 | 528 | 214240 |
| 748b75ff61b2e460c3a0da7db15be271afa0:subagent:5:subagent_005_931fa04b:2 | 832 | 22336 | 21504 | 20944 | 23360 | 752 | 236992 |
| 748b75ff61b2e460c3a0da7db15be271afa0:subagent:1:subagent_001_1e35a06d:0 | 15936 | 0 | -15936 | 1696 | 20480 | 22832 | 0 |
| 748b75ff61b2e460c3a0da7db15be271afa0:subagent:2:subagent_002_555e1c12:0 | 0 | 15936 | 15936 | 18208 | 26112 | 704 | 976 |
| 748b75ff61b2e460c3a0da7db15be271afa0:subagent:1:subagent_001_1e35a06d:1 | 22080 | 16384 | -5696 | 24608 | 19328 | 1088 | 23776 |

### slru@45056

First divergence 748b75ff61b2e460c3a0da7db15be271afa0:subagent:1:subagent_001_1e35a06d:0

Completion order flipped False, active request delta 0

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 748b75ff61b2e460c3a0da7db15be271afa0:subagent:4:subagent_004_7e1136bc:2 | 22336 | 832 | -21504 | 43696 | 832 | 528 | 219680 |
| 748b75ff61b2e460c3a0da7db15be271afa0:subagent:5:subagent_005_931fa04b:2 | 832 | 22336 | 21504 | 20944 | 23360 | 752 | 242432 |
| 748b75ff61b2e460c3a0da7db15be271afa0:subagent:1:subagent_001_1e35a06d:0 | 15936 | 0 | -15936 | 1696 | 20480 | 22832 | 0 |
| 748b75ff61b2e460c3a0da7db15be271afa0:subagent:2:subagent_002_555e1c12:0 | 0 | 15936 | 15936 | 18208 | 26112 | 704 | 976 |
| 748b75ff61b2e460c3a0da7db15be271afa0:subagent:1:subagent_001_1e35a06d:1 | 22080 | 15936 | -6144 | 24608 | 18880 | 1536 | 24224 |

### tlru@45056

First divergence 748b75ff61b2e460c3a0da7db15be271afa0:subagent:1:subagent_001_1e35a06d:0

Completion order flipped False, active request delta 0

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 748b75ff61b2e460c3a0da7db15be271afa0:subagent:4:subagent_004_7e1136bc:2 | 22336 | 832 | -21504 | 43696 | 832 | 528 | 216736 |
| 748b75ff61b2e460c3a0da7db15be271afa0:subagent:5:subagent_005_931fa04b:2 | 832 | 22336 | 21504 | 20032 | 23360 | 1664 | 240400 |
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
| 0470d446a4514dfe0c6ad0be92853bd13287:subagent:1:subagent_001_28e3add7:1 | 10048 | 12288 | 2240 | 52912 | 12288 | 336 | 189312 |
| 61e3eb63c3a5bb497d6857c036d11e1d225d:subagent:1:subagent_001_05f44560:2 | 20928 | 19264 | -1664 | 13328 | 50368 | 1840 | 203104 |
| 0470d446a4514dfe0c6ad0be92853bd13287:subagent:7:subagent_007_c36dc180:0 | 16384 | 17664 | 1280 | 27072 | 36544 | 1904 | 275504 |
| 748b75ff61b2e460c3a0da7db15be271afa0:subagent:5:subagent_005_931fa04b:0 | 22080 | 21440 | -640 | 3632 | 60608 | 1248 | 21040 |

### slru@65536

First divergence 748b75ff61b2e460c3a0da7db15be271afa0:subagent:1:subagent_001_1e35a06d:0

Completion order flipped False, active request delta 0

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 748b75ff61b2e460c3a0da7db15be271afa0:subagent:1:subagent_001_1e35a06d:0 | 15936 | 0 | -15936 | 1696 | 20480 | 43312 | 0 |
| 748b75ff61b2e460c3a0da7db15be271afa0:subagent:2:subagent_002_555e1c12:0 | 0 | 15936 | 15936 | 1696 | 43008 | 20784 | 0 |
| 61e3eb63c3a5bb497d6857c036d11e1d225d:subagent:2:subagent_002_f0036ffc:2 | 10048 | 19264 | 9216 | 23520 | 41792 | 224 | 185584 |
| 748b75ff61b2e460c3a0da7db15be271afa0:subagent:4:subagent_004_7e1136bc:3 | 16384 | 12288 | -4096 | 51568 | 12288 | 1680 | 176800 |
| 0470d446a4514dfe0c6ad0be92853bd13287:subagent:1:subagent_001_28e3add7:1 | 8192 | 12288 | 4096 | 52912 | 12288 | 336 | 189312 |
| 61e3eb63c3a5bb497d6857c036d11e1d225d:subagent:1:subagent_001_05f44560:3 | 20224 | 22336 | 2112 | 41872 | 22336 | 1328 | 216240 |
| 748b75ff61b2e460c3a0da7db15be271afa0:subagent:6:subagent_006_6ba1c2bb:0 | 8192 | 6144 | -2048 | 57600 | 6144 | 1792 | 220256 |
| 61e3eb63c3a5bb497d6857c036d11e1d225d:subagent:2:subagent_002_f0036ffc:3 | 21376 | 19840 | -1536 | 12288 | 52608 | 640 | 210096 |
| 0470d446a4514dfe0c6ad0be92853bd13287:subagent:7:subagent_007_c36dc180:0 | 16384 | 17664 | 1280 | 28224 | 36544 | 752 | 281456 |
| 748b75ff61b2e460c3a0da7db15be271afa0:subagent:5:subagent_005_931fa04b:0 | 22080 | 21440 | -640 | 4208 | 60608 | 672 | 20464 |

### tlru@65536

First divergence 748b75ff61b2e460c3a0da7db15be271afa0:subagent:1:subagent_001_1e35a06d:0

Completion order flipped False, active request delta 0

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 748b75ff61b2e460c3a0da7db15be271afa0:subagent:1:subagent_001_1e35a06d:0 | 15936 | 0 | -15936 | 1696 | 20480 | 43312 | 0 |
| 748b75ff61b2e460c3a0da7db15be271afa0:subagent:2:subagent_002_555e1c12:0 | 0 | 15936 | 15936 | 1696 | 43008 | 20784 | 0 |
| 0470d446a4514dfe0c6ad0be92853bd13287:subagent:1:subagent_001_28e3add7:1 | 10048 | 16384 | 6336 | 48288 | 16384 | 864 | 195984 |
| 748b75ff61b2e460c3a0da7db15be271afa0:subagent:4:subagent_004_7e1136bc:3 | 15936 | 12288 | -3648 | 51568 | 12288 | 1680 | 179872 |
| 61e3eb63c3a5bb497d6857c036d11e1d225d:subagent:1:subagent_001_05f44560:1 | 19264 | 16192 | -3072 | 25344 | 38720 | 1472 | 166816 |
| e4651429d2af8cb77124d4315de492809f70:main:1 | 0 | 2880 | 2880 | 39296 | 25408 | 832 | 202096 |
| 61e3eb63c3a5bb497d6857c036d11e1d225d:subagent:1:subagent_001_05f44560:2 | 19264 | 16768 | -2496 | 18432 | 46272 | 832 | 206192 |
| 61e3eb63c3a5bb497d6857c036d11e1d225d:subagent:2:subagent_002_f0036ffc:3 | 21376 | 19264 | -2112 | 12288 | 52416 | 832 | 212336 |
| e4651429d2af8cb77124d4315de492809f70:subagent:1:subagent_001_d9fc8945:5 | 2048 | 0 | -2048 | 23936 | 39744 | 1808 | 69392 |
| 748b75ff61b2e460c3a0da7db15be271afa0:subagent:6:subagent_006_6ba1c2bb:0 | 8192 | 6144 | -2048 | 58432 | 6144 | 960 | 221664 |

### priority@65536

First divergence 748b75ff61b2e460c3a0da7db15be271afa0:subagent:1:subagent_001_1e35a06d:0

Completion order flipped False, active request delta 0

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 748b75ff61b2e460c3a0da7db15be271afa0:subagent:1:subagent_001_1e35a06d:0 | 15936 | 0 | -15936 | 1696 | 20480 | 43312 | 0 |
| 748b75ff61b2e460c3a0da7db15be271afa0:subagent:2:subagent_002_555e1c12:0 | 0 | 15936 | 15936 | 1696 | 43008 | 20784 | 0 |
| 61e3eb63c3a5bb497d6857c036d11e1d225d:subagent:1:subagent_001_05f44560:1 | 19264 | 8000 | -11264 | 33472 | 30528 | 1536 | 172832 |
| 0470d446a4514dfe0c6ad0be92853bd13287:subagent:1:subagent_001_28e3add7:1 | 1856 | 12288 | 10432 | 52896 | 12288 | 352 | 214288 |
| 748b75ff61b2e460c3a0da7db15be271afa0:subagent:4:subagent_004_7e1136bc:3 | 22336 | 12288 | -10048 | 51568 | 12288 | 1680 | 194016 |
| 61e3eb63c3a5bb497d6857c036d11e1d225d:subagent:2:subagent_002_f0036ffc:2 | 2048 | 11520 | 9472 | 30608 | 34048 | 880 | 203456 |
| 0470d446a4514dfe0c6ad0be92853bd13287:subagent:1:subagent_001_28e3add7:2 | 20288 | 22528 | 2240 | 17728 | 46784 | 1024 | 242368 |
| e4651429d2af8cb77124d4315de492809f70:subagent:1:subagent_001_d9fc8945:5 | 2048 | 0 | -2048 | 23936 | 39744 | 1808 | 75344 |
| 748b75ff61b2e460c3a0da7db15be271afa0:subagent:6:subagent_006_6ba1c2bb:0 | 8192 | 6144 | -2048 | 57568 | 6144 | 1824 | 244800 |
| 0470d446a4514dfe0c6ad0be92853bd13287:subagent:7:subagent_007_c36dc180:0 | 16384 | 17664 | 1280 | 27200 | 36544 | 1776 | 306992 |
