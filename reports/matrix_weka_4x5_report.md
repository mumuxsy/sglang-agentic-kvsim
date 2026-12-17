# KV cache evaluation

MAE 0.2731 pp, MaxAE 2.0436 pp

Gate True, excellence True, stretch (0.3 pp) True

## Evaluation matrix

| Policy | KV slots | Server | Simulator | Error (pp) | Absolute (pp) | Server requests | Failed | Sim requests | Failed | Repeat SD (pp) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| lru | 28672 | 32.64% | 32.64% | 0.0000 | 0.0000 | 163 | 0 | 163 | 0 | N/A |
| slru | 28672 | 32.95% | 33.15% | 0.1977 | 0.1977 | 163 | 0 | 163 | 0 | N/A |
| tlru | 28672 | 32.82% | 32.82% | 0.0000 | 0.0000 | 163 | 0 | 163 | 0 | N/A |
| priority | 28672 | 32.93% | 33.07% | 0.1384 | 0.1384 | 163 | 0 | 163 | 0 | N/A |
| lru | 45056 | 48.93% | 49.92% | 0.9884 | 0.9884 | 163 | 0 | 163 | 0 | 0.6150 |
| slru | 45056 | 51.32% | 51.31% | -0.0099 | 0.0099 | 163 | 0 | 163 | 0 | 0.0000 |
| tlru | 45056 | 49.26% | 50.20% | 0.9415 | 0.9415 | 163 | 0 | 163 | 0 | N/A |
| priority | 45056 | 51.34% | 49.30% | -2.0436 | 2.0436 | 163 | 0 | 163 | 0 | N/A |
| lru | 61440 | 57.93% | 58.14% | 0.2076 | 0.2076 | 163 | 0 | 163 | 0 | N/A |
| slru | 61440 | 60.51% | 60.56% | 0.0494 | 0.0494 | 163 | 0 | 163 | 0 | N/A |
| tlru | 61440 | 57.91% | 57.97% | 0.0642 | 0.0642 | 163 | 0 | 163 | 0 | N/A |
| priority | 61440 | 57.76% | 57.77% | 0.0148 | 0.0148 | 163 | 0 | 163 | 0 | 0.0000 |
| lru | 77824 | 64.81% | 64.56% | -0.2471 | 0.2471 | 163 | 0 | 163 | 0 | N/A |
| slru | 77824 | 64.95% | 64.95% | 0.0000 | 0.0000 | 163 | 0 | 163 | 0 | N/A |
| tlru | 77824 | 64.08% | 64.08% | 0.0000 | 0.0000 | 163 | 0 | 163 | 0 | N/A |
| priority | 77824 | 63.90% | 63.90% | 0.0000 | 0.0000 | 163 | 0 | 163 | 0 | N/A |
| lru | 94208 | 70.81% | 70.47% | -0.3385 | 0.3385 | 163 | 0 | 163 | 0 | N/A |
| slru | 94208 | 70.90% | 70.80% | -0.1063 | 0.1063 | 163 | 0 | 163 | 0 | N/A |
| tlru | 94208 | 70.77% | 70.66% | -0.1112 | 0.1112 | 163 | 0 | 163 | 0 | N/A |
| priority | 94208 | 69.97% | 69.97% | -0.0025 | 0.0025 | 163 | 0 | 163 | 0 | N/A |

| Policy | MAE (pp) |
| --- | --- |
| lru | 0.3563 |
| slru | 0.0726 |
| tlru | 0.2234 |
| priority | 0.4399 |

| KV slots | MAE (pp) |
| --- | --- |
| 28672 | 0.0840 |
| 45056 | 0.9958 |
| 61440 | 0.0840 |
| 77824 | 0.0618 |
| 94208 | 0.1396 |

## Capacity plan

| KV slots | Server best | Hit rate | Sim best | Hit rate | Spearman | Kendall |
| --- | --- | --- | --- | --- | --- | --- |
| 28672 | slru | 32.95% | slru | 33.15% | 1.0000 | 1.0000 |
| 45056 | priority | 51.34% | slru | 51.31% | -0.2000 | 0.0000 |
| 61440 | slru | 60.51% | slru | 60.56% | 1.0000 | 1.0000 |
| 77824 | slru | 64.95% | slru | 64.95% | 1.0000 | 1.0000 |
| 94208 | slru | 70.90% | slru | 70.80% | 0.8000 | 0.6667 |

| Target | Server minimum | Policy | Sim minimum | Policy |
| --- | --- | --- | --- | --- |
| 50.00% | 45056 | priority | 45056 | slru |
| 70.00% | 94208 | slru | 94208 | slru |
| 85.00% | N/A | N/A | N/A | N/A |

## Repeat statistics

```json
{
  "lru@45056": {
    "runs": 3,
    "hit_rates_pct": [
      48.9325,
      49.7628,
      50.1334
    ],
    "mean_pct": 49.6096,
    "std_pp": 0.615,
    "range_pp": 1.2009
  },
  "slru@45056": {
    "runs": 3,
    "hit_rates_pct": [
      51.3196,
      51.3196,
      51.3196
    ],
    "mean_pct": 51.3196,
    "std_pp": 0.0,
    "range_pp": 0.0
  },
  "priority@61440": {
    "runs": 3,
    "hit_rates_pct": [
      57.7561,
      57.7561,
      57.7561
    ],
    "mean_pct": 57.7561,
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
    "mae_pp": 28.8369,
    "max_abs_error_pp": 50.9662,
    "passes_gate": false,
    "passes_excellence": false
  },
  {
    "tier": "2_uncalibrated_linear_closed_loop_hisim",
    "mae_pp": 1.9188,
    "max_abs_error_pp": 5.2313,
    "passes_gate": false,
    "passes_excellence": false
  },
  {
    "tier": "3_calibrated_calibrated_ml_closed_loop_hisim",
    "mae_pp": 0.2731,
    "max_abs_error_pp": 2.0436,
    "passes_gate": true,
    "passes_excellence": true,
    "passes_stretch_0_3pp": true
  }
]
```

## Divergences

### lru@28672

First divergence 7498029bdea4c18e5572e1e616fa9dff6068:subagent:2:subagent_002_2ac2737a:0

Completion order flipped False, active request delta 0

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:2:subagent_002_2ac2737a:0 | 0 | 16384 | 16384 | 10240 | 16384 | 2048 | 9200 |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:1:subagent_001_5067fe1d:0 | 16384 | 0 | -16384 | 19440 | 0 | 9232 | 0 |
| 61c4d4d16f2ff84b31dc5970560c55d07dc7:subagent:4:subagent_004_af2d452e:1 | 4608 | 17920 | 13312 | 8592 | 18944 | 1136 | 309824 |
| 61c4d4d16f2ff84b31dc5970560c55d07dc7:subagent:6:subagent_006_e136051a:1 | 17920 | 4608 | -13312 | 23152 | 4608 | 912 | 295264 |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:2:subagent_002_2ac2737a:1 | 6144 | 4096 | -2048 | 23552 | 4096 | 1024 | 37520 |
| 02bc0afb13f7a2d9efa86c28511261d85c0e:main:2 | 0 | 2048 | 2048 | 25952 | 2048 | 672 | 1400544 |

### slru@28672

First divergence 7498029bdea4c18e5572e1e616fa9dff6068:subagent:2:subagent_002_2ac2737a:0

Completion order flipped False, active request delta 0

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:2:subagent_002_2ac2737a:0 | 0 | 16384 | 16384 | 10240 | 16384 | 2048 | 9200 |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:1:subagent_001_5067fe1d:0 | 16384 | 0 | -16384 | 19440 | 0 | 9232 | 0 |
| 61c4d4d16f2ff84b31dc5970560c55d07dc7:subagent:5:subagent_005_51c66662:0 | 4608 | 16896 | 12288 | 9728 | 16896 | 2048 | 161840 |
| 61c4d4d16f2ff84b31dc5970560c55d07dc7:subagent:4:subagent_004_af2d452e:0 | 12800 | 4608 | -8192 | 23376 | 4608 | 688 | 148192 |
| 61c4d4d16f2ff84b31dc5970560c55d07dc7:subagent:6:subagent_006_e136051a:0 | 16896 | 17920 | 1024 | 7680 | 18688 | 2304 | 163888 |

### tlru@28672

First divergence 7498029bdea4c18e5572e1e616fa9dff6068:subagent:2:subagent_002_2ac2737a:0

Completion order flipped False, active request delta 0

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:2:subagent_002_2ac2737a:0 | 0 | 16384 | 16384 | 10240 | 16384 | 2048 | 9200 |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:1:subagent_001_5067fe1d:0 | 16384 | 0 | -16384 | 19440 | 0 | 9232 | 0 |
| 61c4d4d16f2ff84b31dc5970560c55d07dc7:subagent:4:subagent_004_af2d452e:1 | 4608 | 17920 | 13312 | 7680 | 18944 | 2048 | 310736 |
| 61c4d4d16f2ff84b31dc5970560c55d07dc7:subagent:6:subagent_006_e136051a:1 | 17920 | 4608 | -13312 | 23152 | 4608 | 912 | 295264 |

### priority@28672

First divergence 7498029bdea4c18e5572e1e616fa9dff6068:subagent:2:subagent_002_2ac2737a:0

Completion order flipped False, active request delta 0

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:2:subagent_002_2ac2737a:0 | 0 | 16384 | 16384 | 10240 | 16384 | 2048 | 9200 |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:1:subagent_001_5067fe1d:0 | 16384 | 0 | -16384 | 19440 | 0 | 9232 | 0 |
| 61c4d4d16f2ff84b31dc5970560c55d07dc7:subagent:5:subagent_005_51c66662:0 | 4608 | 17920 | 13312 | 8192 | 18432 | 2048 | 165936 |
| 61c4d4d16f2ff84b31dc5970560c55d07dc7:subagent:4:subagent_004_af2d452e:0 | 12800 | 2048 | -10752 | 25936 | 2048 | 688 | 148192 |
| 61c4d4d16f2ff84b31dc5970560c55d07dc7:subagent:6:subagent_006_e136051a:0 | 16896 | 17920 | 1024 | 8192 | 18432 | 2048 | 165936 |

### lru@45056

First divergence 7498029bdea4c18e5572e1e616fa9dff6068:subagent:2:subagent_002_2ac2737a:0

Completion order flipped False, active request delta 0

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 02bc0afb13f7a2d9efa86c28511261d85c0e:subagent:5:subagent_005_fb7f13d2:2 | 16704 | 0 | -16704 | 23696 | 20480 | 880 | 1004160 |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:1:subagent_001_5067fe1d:2 | 0 | 16576 | 16576 | 2384 | 41408 | 1248 | 144624 |
| 02bc0afb13f7a2d9efa86c28511261d85c0e:subagent:4:subagent_004_73285f26:2 | 0 | 16576 | 16576 | 3136 | 40960 | 960 | 1024720 |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:2:subagent_002_2ac2737a:0 | 0 | 15232 | 15232 | 0 | 34624 | 10432 | 0 |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:1:subagent_001_5067fe1d:0 | 15232 | 0 | -15232 | 0 | 18240 | 26816 | 0 |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:3:subagent_003_055eaec8:5 | 8192 | 22848 | 14656 | 11504 | 33216 | 336 | 1167088 |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:4:subagent_004_6319c8c9:1 | 17472 | 3136 | -14336 | 41280 | 3136 | 640 | 956832 |
| 61c4d4d16f2ff84b31dc5970560c55d07dc7:subagent:4:subagent_004_af2d452e:1 | 4608 | 17920 | 13312 | 8192 | 36352 | 448 | 239664 |
| 61c4d4d16f2ff84b31dc5970560c55d07dc7:subagent:6:subagent_006_e136051a:1 | 17920 | 4608 | -13312 | 22224 | 22016 | 752 | 225632 |
| 02bc0afb13f7a2d9efa86c28511261d85c0e:subagent:5:subagent_005_fb7f13d2:4 | 7552 | 16576 | 9024 | 20480 | 22720 | 1856 | 1080144 |

### slru@45056

First divergence 61c4d4d16f2ff84b31dc5970560c55d07dc7:subagent:4:subagent_004_af2d452e:1

Completion order flipped False, active request delta 1

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 61c4d4d16f2ff84b31dc5970560c55d07dc7:subagent:4:subagent_004_af2d452e:1 | 4608 | 17920 | 13312 | 8192 | 36352 | 448 | 243952 |
| 61c4d4d16f2ff84b31dc5970560c55d07dc7:subagent:6:subagent_006_e136051a:1 | 17920 | 4608 | -13312 | 22528 | 22016 | 448 | 229616 |
| 02bc0afb13f7a2d9efa86c28511261d85c0e:subagent:7:subagent_007_533c0636:4 | 20096 | 18176 | -1920 | 24992 | 18176 | 1888 | 1196176 |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:6:subagent_006_2bac5fcb:8 | 21760 | 23040 | 1280 | 784 | 43136 | 1120 | 1194224 |
| 02bc0afb13f7a2d9efa86c28511261d85c0e:main:5 | 6144 | 6528 | 384 | 16576 | 28352 | 128 | 1180272 |

### tlru@45056

First divergence 7498029bdea4c18e5572e1e616fa9dff6068:subagent:2:subagent_002_2ac2737a:0

Completion order flipped False, active request delta 0

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:3:subagent_003_055eaec8:5 | 0 | 20480 | 20480 | 13856 | 30848 | 352 | 1158720 |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:2:subagent_002_2ac2737a:0 | 0 | 15232 | 15232 | 0 | 34624 | 10432 | 0 |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:1:subagent_001_5067fe1d:0 | 15232 | 0 | -15232 | 0 | 18240 | 26816 | 0 |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:1:subagent_001_5067fe1d:2 | 0 | 14336 | 14336 | 4608 | 39168 | 1264 | 144640 |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:4:subagent_004_6319c8c9:1 | 17472 | 3136 | -14336 | 41280 | 3136 | 640 | 959648 |
| 61c4d4d16f2ff84b31dc5970560c55d07dc7:subagent:4:subagent_004_af2d452e:1 | 4608 | 17920 | 13312 | 8192 | 36352 | 448 | 241904 |
| 61c4d4d16f2ff84b31dc5970560c55d07dc7:subagent:6:subagent_006_e136051a:1 | 17920 | 4608 | -13312 | 22528 | 22016 | 448 | 227568 |
| 89629bb87e4c39185e192ade167a8ff4092b:subagent:3:subagent_003_e7a016b8:0 | 20672 | 8192 | -12480 | 36768 | 8192 | 96 | 835824 |
| 02bc0afb13f7a2d9efa86c28511261d85c0e:subagent:4:subagent_004_73285f26:2 | 4096 | 16576 | 12480 | 3136 | 40960 | 960 | 1019344 |
| 02bc0afb13f7a2d9efa86c28511261d85c0e:subagent:6:subagent_006_f45d4f13:0 | 11648 | 0 | -11648 | 21088 | 23296 | 656 | 1162896 |

### priority@45056

First divergence 7498029bdea4c18e5572e1e616fa9dff6068:subagent:2:subagent_002_2ac2737a:0

Completion order flipped False, active request delta 0

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 89629bb87e4c39185e192ade167a8ff4092b:subagent:3:subagent_003_e7a016b8:0 | 20672 | 0 | -20672 | 44000 | 0 | 1056 | 834352 |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:3:subagent_003_055eaec8:5 | 0 | 20480 | 20480 | 12560 | 30848 | 1648 | 1178448 |
| 02bc0afb13f7a2d9efa86c28511261d85c0e:subagent:5:subagent_005_fb7f13d2:2 | 17984 | 0 | -17984 | 23680 | 20480 | 896 | 1014416 |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:2:subagent_002_2ac2737a:0 | 0 | 15232 | 15232 | 0 | 34624 | 10432 | 0 |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:1:subagent_001_5067fe1d:0 | 15232 | 0 | -15232 | 0 | 18240 | 26816 | 0 |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:4:subagent_004_6319c8c9:1 | 17472 | 3136 | -14336 | 41280 | 3136 | 640 | 967072 |
| 02bc0afb13f7a2d9efa86c28511261d85c0e:subagent:5:subagent_005_fb7f13d2:1 | 17792 | 4096 | -13696 | 19840 | 24576 | 640 | 950368 |
| 61c4d4d16f2ff84b31dc5970560c55d07dc7:subagent:4:subagent_004_af2d452e:1 | 4608 | 17920 | 13312 | 8192 | 36352 | 448 | 243952 |
| 61c4d4d16f2ff84b31dc5970560c55d07dc7:subagent:6:subagent_006_e136051a:1 | 17920 | 4608 | -13312 | 22528 | 22016 | 448 | 229616 |
| 02bc0afb13f7a2d9efa86c28511261d85c0e:subagent:3:subagent_003_e7ee775f:7 | 16576 | 4096 | -12480 | 19328 | 24576 | 1152 | 747744 |

### lru@61440

First divergence 7498029bdea4c18e5572e1e616fa9dff6068:subagent:2:subagent_002_2ac2737a:0

Completion order flipped False, active request delta 0

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:2:subagent_002_2ac2737a:0 | 0 | 15232 | 15232 | 0 | 34624 | 26816 | 0 |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:1:subagent_001_5067fe1d:0 | 15232 | 0 | -15232 | 0 | 18240 | 43200 | 0 |
| 61c4d4d16f2ff84b31dc5970560c55d07dc7:subagent:4:subagent_004_af2d452e:1 | 4608 | 17920 | 13312 | 40416 | 20992 | 32 | 241312 |
| 61c4d4d16f2ff84b31dc5970560c55d07dc7:subagent:6:subagent_006_e136051a:1 | 17920 | 4608 | -13312 | 54272 | 6656 | 512 | 227456 |
| 20c87b0b00ac5895cc4528c971b71cce3960:main:7 | 0 | 9344 | 9344 | 24848 | 35968 | 624 | 656816 |
| 02bc0afb13f7a2d9efa86c28511261d85c0e:subagent:1:subagent_001_5b12db49:7 | 19264 | 16576 | -2688 | 20464 | 39104 | 1872 | 699824 |
| 61c4d4d16f2ff84b31dc5970560c55d07dc7:subagent:6:subagent_006_e136051a:2 | 4608 | 2048 | -2560 | 19792 | 40960 | 688 | 372224 |
| 02bc0afb13f7a2d9efa86c28511261d85c0e:subagent:2:subagent_002_5cfd1090:3 | 14656 | 16576 | 1920 | 5120 | 55488 | 832 | 222336 |
| 7498029bdea4c18e5572e1e616fa9dff6068:main:4 | 6528 | 5760 | -768 | 54672 | 5760 | 1008 | 755840 |
| 02bc0afb13f7a2d9efa86c28511261d85c0e:subagent:4:subagent_004_73285f26:3 | 16576 | 16704 | 128 | 22112 | 39232 | 96 | 895040 |

### slru@61440

First divergence 7498029bdea4c18e5572e1e616fa9dff6068:subagent:2:subagent_002_2ac2737a:0

Completion order flipped False, active request delta 0

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:2:subagent_002_2ac2737a:0 | 0 | 15232 | 15232 | 0 | 34624 | 26816 | 0 |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:1:subagent_001_5067fe1d:0 | 15232 | 0 | -15232 | 0 | 18240 | 43200 | 0 |
| 61c4d4d16f2ff84b31dc5970560c55d07dc7:subagent:4:subagent_004_af2d452e:1 | 5312 | 17920 | 12608 | 39632 | 21696 | 112 | 213168 |
| 61c4d4d16f2ff84b31dc5970560c55d07dc7:subagent:6:subagent_006_e136051a:1 | 17920 | 5312 | -12608 | 53296 | 7360 | 784 | 199504 |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:6:subagent_006_2bac5fcb:8 | 21760 | 23040 | 1280 | 16464 | 43136 | 1824 | 948272 |

### tlru@61440

First divergence 7498029bdea4c18e5572e1e616fa9dff6068:subagent:2:subagent_002_2ac2737a:0

Completion order flipped False, active request delta 0

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:2:subagent_002_2ac2737a:0 | 0 | 15232 | 15232 | 0 | 34624 | 26816 | 0 |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:1:subagent_001_5067fe1d:0 | 15232 | 0 | -15232 | 0 | 18240 | 43200 | 0 |
| 61c4d4d16f2ff84b31dc5970560c55d07dc7:subagent:4:subagent_004_af2d452e:1 | 4608 | 17920 | 13312 | 40000 | 20992 | 448 | 236096 |
| 61c4d4d16f2ff84b31dc5970560c55d07dc7:subagent:6:subagent_006_e136051a:1 | 17920 | 4608 | -13312 | 53616 | 6656 | 1168 | 222480 |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:6:subagent_006_2bac5fcb:8 | 21760 | 23040 | 1280 | 16784 | 43136 | 1504 | 1015344 |
| 02bc0afb13f7a2d9efa86c28511261d85c0e:main:5 | 6144 | 6528 | 384 | 32832 | 28352 | 256 | 1001136 |

### priority@61440

First divergence 7498029bdea4c18e5572e1e616fa9dff6068:subagent:2:subagent_002_2ac2737a:0

Completion order flipped False, active request delta 0

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:2:subagent_002_2ac2737a:0 | 0 | 15232 | 15232 | 0 | 34624 | 26816 | 0 |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:1:subagent_001_5067fe1d:0 | 15232 | 0 | -15232 | 0 | 18240 | 43200 | 0 |
| 61c4d4d16f2ff84b31dc5970560c55d07dc7:subagent:4:subagent_004_af2d452e:1 | 5312 | 17920 | 12608 | 39632 | 21696 | 112 | 217136 |
| 61c4d4d16f2ff84b31dc5970560c55d07dc7:subagent:6:subagent_006_e136051a:1 | 17920 | 5312 | -12608 | 53200 | 7360 | 880 | 203568 |
| 02bc0afb13f7a2d9efa86c28511261d85c0e:main:5 | 6144 | 6528 | 384 | 32640 | 28352 | 448 | 999344 |

### lru@77824

First divergence 7498029bdea4c18e5572e1e616fa9dff6068:subagent:2:subagent_002_2ac2737a:0

Completion order flipped False, active request delta 0

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:2:subagent_002_2ac2737a:0 | 0 | 15232 | 15232 | 0 | 34624 | 43200 | 0 |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:1:subagent_001_5067fe1d:0 | 15232 | 0 | -15232 | 0 | 18240 | 59584 | 0 |
| 61c4d4d16f2ff84b31dc5970560c55d07dc7:subagent:4:subagent_004_af2d452e:1 | 4608 | 17920 | 13312 | 3904 | 71872 | 2048 | 182720 |
| 61c4d4d16f2ff84b31dc5970560c55d07dc7:subagent:6:subagent_006_e136051a:1 | 17920 | 4608 | -13312 | 18240 | 57536 | 2048 | 168384 |
| 89629bb87e4c39185e192ade167a8ff4092b:subagent:1:subagent_001_64e09603:5 | 8192 | 0 | -8192 | 53776 | 23872 | 160 | 489712 |
| 61c4d4d16f2ff84b31dc5970560c55d07dc7:subagent:6:subagent_006_e136051a:2 | 4608 | 6400 | 1792 | 51360 | 24832 | 1632 | 257312 |

### slru@77824

First divergence 7498029bdea4c18e5572e1e616fa9dff6068:subagent:2:subagent_002_2ac2737a:0

Completion order flipped False, active request delta 0

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:2:subagent_002_2ac2737a:0 | 0 | 15232 | 15232 | 0 | 34624 | 43200 | 0 |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:1:subagent_001_5067fe1d:0 | 15232 | 0 | -15232 | 0 | 18240 | 59584 | 0 |
| 61c4d4d16f2ff84b31dc5970560c55d07dc7:subagent:4:subagent_004_af2d452e:1 | 7872 | 17920 | 10048 | 4992 | 71552 | 1280 | 157248 |
| 61c4d4d16f2ff84b31dc5970560c55d07dc7:subagent:6:subagent_006_e136051a:1 | 17920 | 7872 | -10048 | 16576 | 59264 | 1984 | 145664 |

### tlru@77824

First divergence 7498029bdea4c18e5572e1e616fa9dff6068:subagent:2:subagent_002_2ac2737a:0

Completion order flipped False, active request delta 0

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:2:subagent_002_2ac2737a:0 | 0 | 15232 | 15232 | 0 | 34624 | 43200 | 0 |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:1:subagent_001_5067fe1d:0 | 15232 | 0 | -15232 | 0 | 18240 | 59584 | 0 |
| 61c4d4d16f2ff84b31dc5970560c55d07dc7:subagent:4:subagent_004_af2d452e:1 | 4608 | 17920 | 13312 | 3712 | 72192 | 1920 | 167360 |
| 61c4d4d16f2ff84b31dc5970560c55d07dc7:subagent:6:subagent_006_e136051a:1 | 17920 | 4608 | -13312 | 20096 | 55808 | 1920 | 150976 |

### priority@77824

First divergence 7498029bdea4c18e5572e1e616fa9dff6068:subagent:2:subagent_002_2ac2737a:0

Completion order flipped False, active request delta 0

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:2:subagent_002_2ac2737a:0 | 0 | 15232 | 15232 | 0 | 34624 | 43200 | 0 |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:1:subagent_001_5067fe1d:0 | 15232 | 0 | -15232 | 0 | 18240 | 59584 | 0 |
| 61c4d4d16f2ff84b31dc5970560c55d07dc7:subagent:4:subagent_004_af2d452e:1 | 5824 | 17920 | 12096 | 5056 | 71552 | 1216 | 159232 |
| 61c4d4d16f2ff84b31dc5970560c55d07dc7:subagent:6:subagent_006_e136051a:1 | 17920 | 5824 | -12096 | 20160 | 57216 | 448 | 144128 |

### lru@94208

First divergence 7498029bdea4c18e5572e1e616fa9dff6068:subagent:2:subagent_002_2ac2737a:0

Completion order flipped False, active request delta 0

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:2:subagent_002_2ac2737a:0 | 0 | 15232 | 15232 | 0 | 34624 | 59584 | 0 |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:1:subagent_001_5067fe1d:0 | 15232 | 0 | -15232 | 0 | 18240 | 75968 | 0 |
| 61c4d4d16f2ff84b31dc5970560c55d07dc7:subagent:6:subagent_006_e136051a:1 | 17920 | 4608 | -13312 | 70320 | 23424 | 464 | 143552 |
| 61c4d4d16f2ff84b31dc5970560c55d07dc7:subagent:4:subagent_004_af2d452e:1 | 8448 | 17920 | 9472 | 55648 | 37760 | 800 | 158224 |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:2:subagent_002_2ac2737a:3 | 0 | 4480 | 4480 | 89152 | 4480 | 576 | 129328 |
| 61c4d4d16f2ff84b31dc5970560c55d07dc7:subagent:6:subagent_006_e136051a:2 | 8448 | 4608 | -3840 | 23088 | 70336 | 784 | 220448 |
| 02bc0afb13f7a2d9efa86c28511261d85c0e:subagent:2:subagent_002_5cfd1090:4 | 19200 | 16576 | -2624 | 6480 | 86720 | 1008 | 237056 |
| 89629bb87e4c39185e192ade167a8ff4092b:subagent:1:subagent_001_64e09603:4 | 12288 | 10240 | -2048 | 21856 | 71360 | 992 | 349600 |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:2:subagent_002_2ac2737a:2 | 896 | 0 | -896 | 47040 | 47104 | 64 | 40416 |

### slru@94208

First divergence 7498029bdea4c18e5572e1e616fa9dff6068:subagent:2:subagent_002_2ac2737a:0

Completion order flipped False, active request delta 0

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:2:subagent_002_2ac2737a:0 | 0 | 15232 | 15232 | 0 | 34624 | 59584 | 0 |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:1:subagent_001_5067fe1d:0 | 15232 | 0 | -15232 | 0 | 18240 | 75968 | 0 |
| 61c4d4d16f2ff84b31dc5970560c55d07dc7:subagent:4:subagent_004_af2d452e:1 | 4608 | 17920 | 13312 | 55840 | 38272 | 96 | 146000 |
| 61c4d4d16f2ff84b31dc5970560c55d07dc7:subagent:6:subagent_006_e136051a:1 | 17920 | 4608 | -13312 | 68464 | 23936 | 1808 | 133376 |
| 20c87b0b00ac5895cc4528c971b71cce3960:main:7 | 9664 | 7616 | -2048 | 21824 | 71488 | 896 | 428032 |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:6:subagent_006_2bac5fcb:2 | 17728 | 18560 | 832 | 50144 | 43328 | 720 | 639536 |
| 61c4d4d16f2ff84b31dc5970560c55d07dc7:subagent:6:subagent_006_e136051a:2 | 14848 | 14528 | -320 | 13248 | 80256 | 704 | 208336 |
| 61c4d4d16f2ff84b31dc5970560c55d07dc7:subagent:6:subagent_006_e136051a:5 | 6656 | 6336 | -320 | 86688 | 6336 | 1184 | 387360 |
| 7498029bdea4c18e5572e1e616fa9dff6068:main:6 | 3840 | 3520 | -320 | 90560 | 3520 | 128 | 620496 |
| 7498029bdea4c18e5572e1e616fa9dff6068:main:7 | 3840 | 3520 | -320 | 69600 | 24448 | 160 | 656080 |

### tlru@94208

First divergence 7498029bdea4c18e5572e1e616fa9dff6068:subagent:2:subagent_002_2ac2737a:0

Completion order flipped False, active request delta 0

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:2:subagent_002_2ac2737a:0 | 0 | 15232 | 15232 | 0 | 34624 | 59584 | 0 |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:1:subagent_001_5067fe1d:0 | 15232 | 0 | -15232 | 0 | 18240 | 75968 | 0 |
| 61c4d4d16f2ff84b31dc5970560c55d07dc7:subagent:4:subagent_004_af2d452e:1 | 4608 | 17920 | 13312 | 55680 | 37760 | 768 | 162672 |
| 61c4d4d16f2ff84b31dc5970560c55d07dc7:subagent:6:subagent_006_e136051a:1 | 17920 | 4608 | -13312 | 69360 | 23424 | 1424 | 148992 |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:3:subagent_003_055eaec8:1 | 15488 | 17600 | 2112 | 41776 | 52032 | 400 | 540304 |
| 5df1df5ca50cef4a3c01d7b3e281e2c852f1:main:4 | 3776 | 1728 | -2048 | 29248 | 63488 | 1472 | 294160 |
| 20c87b0b00ac5895cc4528c971b71cce3960:main:6 | 10816 | 8768 | -2048 | 18176 | 74496 | 1536 | 371040 |
| 02bc0afb13f7a2d9efa86c28511261d85c0e:subagent:4:subagent_004_73285f26:0 | 2048 | 4096 | 2048 | 37680 | 56128 | 400 | 540304 |
| 61c4d4d16f2ff84b31dc5970560c55d07dc7:subagent:6:subagent_006_e136051a:3 | 15296 | 16512 | 1216 | 36240 | 57664 | 304 | 288896 |
| 61c4d4d16f2ff84b31dc5970560c55d07dc7:subagent:6:subagent_006_e136051a:2 | 14848 | 14016 | -832 | 12992 | 79680 | 1536 | 228304 |

### priority@94208

First divergence 7498029bdea4c18e5572e1e616fa9dff6068:subagent:2:subagent_002_2ac2737a:0

Completion order flipped False, active request delta 0

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:2:subagent_002_2ac2737a:0 | 0 | 15232 | 15232 | 0 | 34624 | 59584 | 0 |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:1:subagent_001_5067fe1d:0 | 15232 | 0 | -15232 | 0 | 18240 | 75968 | 0 |
| 61c4d4d16f2ff84b31dc5970560c55d07dc7:subagent:4:subagent_004_af2d452e:1 | 4608 | 17920 | 13312 | 54592 | 38272 | 1344 | 144944 |
| 61c4d4d16f2ff84b31dc5970560c55d07dc7:subagent:6:subagent_006_e136051a:1 | 17920 | 4608 | -13312 | 69248 | 23936 | 1024 | 130288 |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:2:subagent_002_2ac2737a:3 | 896 | 2944 | 2048 | 89984 | 2944 | 1280 | 114160 |
| 02bc0afb13f7a2d9efa86c28511261d85c0e:subagent:2:subagent_002_5cfd1090:3 | 18688 | 17408 | -1280 | 35136 | 57728 | 1344 | 146992 |
| 02bc0afb13f7a2d9efa86c28511261d85c0e:subagent:1:subagent_001_5b12db49:3 | 17856 | 16576 | -1280 | 56096 | 37056 | 1056 | 176880 |
| 5df1df5ca50cef4a3c01d7b3e281e2c852f1:main:4 | 5120 | 5888 | 768 | 26432 | 67008 | 768 | 278864 |
| 61c4d4d16f2ff84b31dc5970560c55d07dc7:subagent:6:subagent_006_e136051a:5 | 6656 | 6336 | -320 | 86688 | 6336 | 1184 | 393184 |
