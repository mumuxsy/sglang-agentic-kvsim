# KV cache evaluation

MAE 0.7833 pp, MaxAE 2.8230 pp

Gate True, excellence True, stretch (0.3 pp) False

## Evaluation matrix

| Policy | KV slots | Server | Simulator | Error (pp) | Absolute (pp) | Server requests | Failed | Sim requests | Failed | Repeat SD (pp) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| lru | 36864 | 35.57% | 35.76% | 0.1910 | 0.1910 | 92 | 0 | 92 | 0 | N/A |
| slru | 36864 | 36.33% | 36.33% | 0.0000 | 0.0000 | 92 | 0 | 92 | 0 | N/A |
| tlru | 36864 | 36.33% | 36.33% | 0.0000 | 0.0000 | 92 | 0 | 92 | 0 | N/A |
| priority | 36864 | 36.69% | 36.69% | 0.0000 | 0.0000 | 92 | 0 | 92 | 0 | N/A |
| lru | 53248 | 44.11% | 44.18% | 0.0716 | 0.0716 | 92 | 0 | 92 | 0 | N/A |
| slru | 53248 | 44.04% | 43.66% | -0.3820 | 0.3820 | 92 | 0 | 92 | 0 | 0.0000 |
| tlru | 53248 | 44.45% | 44.45% | 0.0000 | 0.0000 | 92 | 0 | 92 | 0 | N/A |
| priority | 53248 | 48.05% | 47.67% | -0.3820 | 0.3820 | 92 | 0 | 92 | 0 | N/A |
| lru | 73728 | 51.08% | 52.25% | 1.1698 | 1.1698 | 92 | 0 | 92 | 0 | N/A |
| slru | 73728 | 50.73% | 53.18% | 2.4530 | 2.4530 | 92 | 0 | 92 | 0 | N/A |
| tlru | 73728 | 50.94% | 52.87% | 1.9278 | 1.9278 | 92 | 0 | 92 | 0 | N/A |
| priority | 73728 | 51.24% | 54.07% | 2.8230 | 2.8230 | 92 | 0 | 92 | 0 | N/A |

| Policy | MAE (pp) |
| --- | --- |
| lru | 0.4775 |
| slru | 0.9450 |
| tlru | 0.6426 |
| priority | 1.0683 |

| KV slots | MAE (pp) |
| --- | --- |
| 36864 | 0.0477 |
| 53248 | 0.2089 |
| 73728 | 2.0934 |

## Capacity plan

| KV slots | Server best | Hit rate | Sim best | Hit rate | Spearman | Kendall |
| --- | --- | --- | --- | --- | --- | --- |
| 36864 | priority | 36.69% | priority | 36.69% | 1.0000 | 1.0000 |
| 53248 | priority | 48.05% | priority | 47.67% | 1.0000 | 1.0000 |
| 73728 | priority | 51.24% | priority | 54.07% | 0.2000 | 0.0000 |

| Target | Server minimum | Policy | Sim minimum | Policy |
| --- | --- | --- | --- | --- |
| 50.00% | 73728 | priority | 73728 | priority |
| 70.00% | N/A | N/A | N/A | N/A |
| 85.00% | N/A | N/A | N/A | N/A |

## Repeat statistics

```json
{
  "slru@53248": {
    "runs": 3,
    "hit_rates_pct": [
      44.0406,
      44.0406,
      44.0406
    ],
    "mean_pct": 44.0406,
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
    "mae_pp": 19.4221,
    "max_abs_error_pp": 27.9857,
    "passes_gate": false,
    "passes_excellence": false
  },
  {
    "tier": "2_uncalibrated_linear_closed_loop_hisim",
    "mae_pp": 0.9634,
    "max_abs_error_pp": 2.7395,
    "passes_gate": true,
    "passes_excellence": true
  },
  {
    "tier": "3_calibrated_calibrated_ml_closed_loop_hisim",
    "mae_pp": 0.7833,
    "max_abs_error_pp": 2.823,
    "passes_gate": true,
    "passes_excellence": true,
    "passes_stretch_0_3pp": false
  }
]
```

## Divergences

### lru@36864

First divergence b4c638cc16e89d17c18da83951a87fbc44dd:subagent:7:subagent_007_4a0279fe:11 | Request-level abs diff 0.1910 pp (net +0.1910 pp, cancellation gap 0.0000 pp, divergent 1/92)

Completion order flipped False, active request delta -1

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| b4c638cc16e89d17c18da83951a87fbc44dd:subagent:7:subagent_007_4a0279fe:11 | 12288 | 14336 | 2048 | 22192 | 14336 | 336 | 572624 |

### slru@36864

First divergence N/A | Request-level abs diff 0.0000 pp (net +0.0000 pp, cancellation gap 0.0000 pp, divergent 0/92)

Completion order flipped False, active request delta 0

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |

### tlru@36864

First divergence N/A | Request-level abs diff 0.0000 pp (net +0.0000 pp, cancellation gap 0.0000 pp, divergent 0/92)

Completion order flipped False, active request delta 0

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |

### priority@36864

First divergence N/A | Request-level abs diff 0.0000 pp (net +0.0000 pp, cancellation gap 0.0000 pp, divergent 0/92)

Completion order flipped False, active request delta 0

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |

### lru@53248

First divergence b4c638cc16e89d17c18da83951a87fbc44dd:subagent:7:subagent_007_4a0279fe:1 | Request-level abs diff 3.8914 pp (net +0.0716 pp, cancellation gap 3.8198 pp, divergent 5/92)

Completion order flipped False, active request delta -4

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| b4c638cc16e89d17c18da83951a87fbc44dd:subagent:7:subagent_007_4a0279fe:3 | 22976 | 4544 | -18432 | 47824 | 4544 | 880 | 304352 |
| b4c638cc16e89d17c18da83951a87fbc44dd:subagent:7:subagent_007_4a0279fe:1 | 4544 | 22528 | 17984 | 30016 | 22528 | 704 | 142928 |
| b4c638cc16e89d17c18da83951a87fbc44dd:subagent:7:subagent_007_4a0279fe:4 | 18880 | 16832 | -2048 | 35008 | 16832 | 1408 | 370272 |
| b4c638cc16e89d17c18da83951a87fbc44dd:subagent:7:subagent_007_4a0279fe:11 | 29120 | 30784 | 1664 | 21648 | 30784 | 816 | 493008 |
| b4c638cc16e89d17c18da83951a87fbc44dd:subagent:7:subagent_007_4a0279fe:2 | 4544 | 6144 | 1600 | 45088 | 6144 | 2016 | 217008 |

### slru@53248

First divergence 162d6f4f741a1cf3ce98acb5e3718c3bc0c7:subagent:4:subagent_004_22a7b68d:0 | Request-level abs diff 0.3820 pp (net -0.3820 pp, cancellation gap 0.0000 pp, divergent 2/92)

Completion order flipped True, active request delta 1

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 162d6f4f741a1cf3ce98acb5e3718c3bc0c7:subagent:4:subagent_004_22a7b68d:0 | 2048 | 0 | -2048 | 52048 | 0 | 1200 | 329200 |
| b4c638cc16e89d17c18da83951a87fbc44dd:subagent:7:subagent_007_4a0279fe:4 | 6592 | 4544 | -2048 | 47296 | 4544 | 1408 | 359584 |

### tlru@53248

First divergence b4c638cc16e89d17c18da83951a87fbc44dd:subagent:7:subagent_007_4a0279fe:10 | Request-level abs diff 0.6923 pp (net +0.0000 pp, cancellation gap 0.6923 pp, divergent 2/92)

Completion order flipped True, active request delta -1

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| b4c638cc16e89d17c18da83951a87fbc44dd:subagent:7:subagent_007_4a0279fe:10 | 30784 | 27072 | -3712 | 24880 | 27072 | 1296 | 475616 |
| b4c638cc16e89d17c18da83951a87fbc44dd:subagent:7:subagent_007_4a0279fe:11 | 27072 | 30784 | 3712 | 21648 | 30784 | 816 | 486160 |

### priority@53248

First divergence 162d6f4f741a1cf3ce98acb5e3718c3bc0c7:subagent:4:subagent_004_22a7b68d:0 | Request-level abs diff 0.3820 pp (net -0.3820 pp, cancellation gap 0.0000 pp, divergent 2/92)

Completion order flipped True, active request delta 1

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 162d6f4f741a1cf3ce98acb5e3718c3bc0c7:subagent:4:subagent_004_22a7b68d:0 | 14336 | 12288 | -2048 | 39760 | 12288 | 1200 | 318960 |
| b4c638cc16e89d17c18da83951a87fbc44dd:subagent:7:subagent_007_4a0279fe:4 | 22976 | 20928 | -2048 | 30304 | 20928 | 2016 | 337664 |

### lru@73728

First divergence b4c638cc16e89d17c18da83951a87fbc44dd:subagent:9:subagent_009_6bcde199:0 | Request-level abs diff 2.4470 pp (net +1.1698 pp, cancellation gap 1.2772 pp, divergent 6/92)

Completion order flipped False, active request delta -2

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| b4c638cc16e89d17c18da83951a87fbc44dd:subagent:7:subagent_007_4a0279fe:1 | 12288 | 30784 | 18496 | 8128 | 64832 | 736 | 151664 |
| b4c638cc16e89d17c18da83951a87fbc44dd:subagent:8:subagent_008_edf539a4:2 | 8640 | 5440 | -3200 | 36160 | 35712 | 1856 | 232816 |
| 162d6f4f741a1cf3ce98acb5e3718c3bc0c7:subagent:4:subagent_004_22a7b68d:0 | 8192 | 6144 | -2048 | 66496 | 6144 | 1088 | 260352 |
| b4c638cc16e89d17c18da83951a87fbc44dd:subagent:9:subagent_009_6bcde199:1 | 10688 | 9536 | -1152 | 62048 | 9536 | 2144 | 154800 |
| b4c638cc16e89d17c18da83951a87fbc44dd:subagent:9:subagent_009_6bcde199:0 | 27072 | 27968 | 896 | 10240 | 61504 | 1904 | 116944 |
| 162d6f4f741a1cf3ce98acb5e3718c3bc0c7:subagent:2:subagent_002_0490d035:1 | 27712 | 27264 | -448 | 9792 | 62784 | 1152 | 198864 |

### slru@73728

First divergence b4c638cc16e89d17c18da83951a87fbc44dd:subagent:9:subagent_009_6bcde199:0 | Request-level abs diff 3.0498 pp (net +2.4530 pp, cancellation gap 0.5968 pp, divergent 6/92)

Completion order flipped False, active request delta -2

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 162d6f4f741a1cf3ce98acb5e3718c3bc0c7:subagent:1:subagent_001_0af6c4cb:1 | 8192 | 27712 | 19520 | 11456 | 61824 | 448 | 194128 |
| b4c638cc16e89d17c18da83951a87fbc44dd:subagent:8:subagent_008_edf539a4:2 | 8640 | 15680 | 7040 | 27712 | 45952 | 64 | 227952 |
| b4c638cc16e89d17c18da83951a87fbc44dd:subagent:7:subagent_007_4a0279fe:1 | 12288 | 14336 | 2048 | 25248 | 48384 | 64 | 150992 |
| b4c638cc16e89d17c18da83951a87fbc44dd:subagent:7:subagent_007_4a0279fe:2 | 10240 | 8192 | -2048 | 64864 | 8192 | 672 | 201936 |
| b4c638cc16e89d17c18da83951a87fbc44dd:subagent:9:subagent_009_6bcde199:1 | 10688 | 9536 | -1152 | 62048 | 9536 | 2144 | 171248 |
| b4c638cc16e89d17c18da83951a87fbc44dd:subagent:9:subagent_009_6bcde199:0 | 27072 | 27968 | 896 | 10240 | 61504 | 1904 | 116944 |

### tlru@73728

First divergence b4c638cc16e89d17c18da83951a87fbc44dd:subagent:9:subagent_009_6bcde199:0 | Request-level abs diff 2.9902 pp (net +1.9278 pp, cancellation gap 1.0624 pp, divergent 9/92)

Completion order flipped False, active request delta -2

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| b4c638cc16e89d17c18da83951a87fbc44dd:subagent:8:subagent_008_edf539a4:2 | 8640 | 17728 | 9088 | 25216 | 48000 | 512 | 239856 |
| 162d6f4f741a1cf3ce98acb5e3718c3bc0c7:subagent:1:subagent_001_0af6c4cb:1 | 8192 | 14336 | 6144 | 23744 | 48448 | 1536 | 193296 |
| b4c638cc16e89d17c18da83951a87fbc44dd:subagent:7:subagent_007_4a0279fe:3 | 16384 | 22528 | 6144 | 21568 | 51200 | 960 | 276800 |
| b4c638cc16e89d17c18da83951a87fbc44dd:subagent:7:subagent_007_4a0279fe:1 | 12288 | 16384 | 4096 | 21376 | 50432 | 1888 | 152944 |
| b4c638cc16e89d17c18da83951a87fbc44dd:subagent:7:subagent_007_4a0279fe:2 | 10240 | 8192 | -2048 | 64864 | 8192 | 672 | 213392 |
| 162d6f4f741a1cf3ce98acb5e3718c3bc0c7:subagent:4:subagent_004_22a7b68d:1 | 26624 | 24576 | -2048 | 11264 | 61504 | 960 | 301024 |
| b4c638cc16e89d17c18da83951a87fbc44dd:subagent:9:subagent_009_6bcde199:1 | 10688 | 9536 | -1152 | 62048 | 9536 | 2144 | 169328 |
| b4c638cc16e89d17c18da83951a87fbc44dd:subagent:9:subagent_009_6bcde199:0 | 27072 | 27968 | 896 | 10240 | 61504 | 1904 | 117072 |
| 162d6f4f741a1cf3ce98acb5e3718c3bc0c7:subagent:2:subagent_002_0490d035:1 | 27712 | 27264 | -448 | 9792 | 62784 | 1152 | 207248 |

### priority@73728

First divergence b4c638cc16e89d17c18da83951a87fbc44dd:subagent:9:subagent_009_6bcde199:0 | Request-level abs diff 4.6255 pp (net +2.8230 pp, cancellation gap 1.8024 pp, divergent 9/92)

Completion order flipped False, active request delta -2

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| b4c638cc16e89d17c18da83951a87fbc44dd:subagent:7:subagent_007_4a0279fe:1 | 12288 | 30784 | 18496 | 8128 | 64832 | 736 | 151664 |
| b4c638cc16e89d17c18da83951a87fbc44dd:subagent:7:subagent_007_4a0279fe:3 | 16384 | 30784 | 14400 | 12224 | 59456 | 2048 | 277440 |
| b4c638cc16e89d17c18da83951a87fbc44dd:subagent:9:subagent_009_6bcde199:1 | 10688 | 4544 | -6144 | 68064 | 4544 | 1120 | 153776 |
| b4c638cc16e89d17c18da83951a87fbc44dd:subagent:8:subagent_008_edf539a4:2 | 8640 | 12736 | 4096 | 30080 | 43008 | 640 | 234544 |
| 162d6f4f741a1cf3ce98acb5e3718c3bc0c7:subagent:1:subagent_001_0af6c4cb:1 | 8192 | 10240 | 2048 | 27328 | 45504 | 896 | 184272 |
| b4c638cc16e89d17c18da83951a87fbc44dd:subagent:7:subagent_007_4a0279fe:2 | 10240 | 8192 | -2048 | 64864 | 8192 | 672 | 207952 |
| 162d6f4f741a1cf3ce98acb5e3718c3bc0c7:subagent:5:subagent_005_3e92f3bd:1 | 29376 | 28288 | -1088 | 5168 | 67264 | 1296 | 294704 |
| b4c638cc16e89d17c18da83951a87fbc44dd:subagent:9:subagent_009_6bcde199:0 | 27072 | 27968 | 896 | 11520 | 61504 | 624 | 115664 |
| 162d6f4f741a1cf3ce98acb5e3718c3bc0c7:subagent:4:subagent_004_22a7b68d:1 | 28672 | 28288 | -384 | 7584 | 65216 | 928 | 292288 |
