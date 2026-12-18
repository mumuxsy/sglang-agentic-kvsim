# KV cache evaluation

MAE 0.3513 pp, MaxAE 1.7846 pp

Gate True, excellence True, stretch (0.3 pp) False

## Evaluation matrix

| Policy | KV slots | Server | Simulator | Error (pp) | Absolute (pp) | Server requests | Failed | Sim requests | Failed | Repeat SD (pp) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| lru | 28672 | 51.08% | 51.08% | 0.0000 | 0.0000 | 78 | 0 | 78 | 0 | N/A |
| slru | 28672 | 51.23% | 51.23% | 0.0000 | 0.0000 | 78 | 0 | 78 | 0 | N/A |
| tlru | 28672 | 51.39% | 51.39% | 0.0000 | 0.0000 | 78 | 0 | 78 | 0 | N/A |
| priority | 28672 | 52.76% | 52.70% | -0.0619 | 0.0619 | 78 | 0 | 78 | 0 | N/A |
| lru | 45056 | 57.18% | 57.02% | -0.1618 | 0.1618 | 78 | 0 | 78 | 0 | N/A |
| slru | 45056 | 57.03% | 57.03% | 0.0000 | 0.0000 | 78 | 0 | 78 | 0 | N/A |
| tlru | 45056 | 57.96% | 57.96% | 0.0000 | 0.0000 | 78 | 0 | 78 | 0 | N/A |
| priority | 45056 | 58.74% | 58.86% | 0.1125 | 0.1125 | 78 | 0 | 78 | 0 | N/A |
| lru | 65536 | 84.38% | 85.47% | 1.0907 | 1.0907 | 78 | 0 | 78 | 0 | N/A |
| slru | 65536 | 84.59% | 84.85% | 0.2641 | 0.2641 | 78 | 0 | 78 | 0 | N/A |
| tlru | 65536 | 83.53% | 85.31% | 1.7846 | 1.7846 | 78 | 0 | 78 | 0 | N/A |
| priority | 65536 | 84.91% | 85.65% | 0.7394 | 0.7394 | 78 | 0 | 78 | 0 | N/A |

| Policy | MAE (pp) |
| --- | --- |
| lru | 0.4175 |
| slru | 0.0880 |
| tlru | 0.5949 |
| priority | 0.3046 |

| KV slots | MAE (pp) |
| --- | --- |
| 28672 | 0.0155 |
| 45056 | 0.0686 |
| 65536 | 0.9697 |

## Capacity plan

| KV slots | Server best | Hit rate | Sim best | Hit rate | Spearman | Kendall |
| --- | --- | --- | --- | --- | --- | --- |
| 28672 | priority | 52.76% | priority | 52.70% | 1.0000 | 1.0000 |
| 45056 | priority | 58.74% | priority | 58.86% | 0.8000 | 0.6667 |
| 65536 | priority | 84.91% | priority | 85.65% | 0.4000 | 0.3333 |

| Target | Server minimum | Policy | Sim minimum | Policy |
| --- | --- | --- | --- | --- |
| 50.00% | 28672 | priority | 28672 | priority |
| 70.00% | 65536 | priority | 65536 | priority |
| 85.00% | N/A | N/A | 65536 | priority |

## Ablations

```json
[
  {
    "tier": "1_naive_serial_page_lru",
    "mae_pp": 28.9023,
    "max_abs_error_pp": 42.3839,
    "passes_gate": false,
    "passes_excellence": false
  },
  {
    "tier": "2_uncalibrated_linear_closed_loop_hisim",
    "mae_pp": 0.6791,
    "max_abs_error_pp": 1.4054,
    "passes_gate": true,
    "passes_excellence": true
  },
  {
    "tier": "3_calibrated_calibrated_ml_closed_loop_hisim",
    "mae_pp": 0.3513,
    "max_abs_error_pp": 1.7846,
    "passes_gate": true,
    "passes_excellence": true,
    "passes_stretch_0_3pp": false
  }
]
```

## Divergences

### lru@28672

First divergence N/A | Request-level abs diff 0.0000 pp (net +0.0000 pp, cancellation gap 0.0000 pp, divergent 0/78)

Completion order flipped False, active request delta 0

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |

### slru@28672

First divergence N/A | Request-level abs diff 0.0000 pp (net +0.0000 pp, cancellation gap 0.0000 pp, divergent 0/78)

Completion order flipped False, active request delta 0

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |

### tlru@28672

First divergence N/A | Request-level abs diff 0.0000 pp (net +0.0000 pp, cancellation gap 0.0000 pp, divergent 0/78)

Completion order flipped False, active request delta 0

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |

### priority@28672

First divergence swebench__astropy__astropy-12907__minimax:turn_3 | Request-level abs diff 0.3956 pp (net -0.0619 pp, cancellation gap 0.3337 pp, divergent 5/78)

Completion order flipped False, active request delta 1

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| swebench__astropy__astropy-13398__minimax:turn_4 | 9872 | 7824 | -2048 | 14912 | 11872 | 1792 | 55008 |
| swebench__astropy__astropy-12907__minimax:turn_5 | 7824 | 9616 | 1792 | 1824 | 25936 | 800 | 66304 |
| swebench__astropy__astropy-12907__minimax:turn_3 | 8672 | 7824 | -848 | 1888 | 25184 | 1472 | 23360 |
| swebench__astropy__astropy-12907__minimax:turn_6 | 7824 | 7984 | 160 | 5264 | 22592 | 752 | 102320 |
| swebench__astropy__astropy-12907__minimax:turn_7 | 7824 | 7984 | 160 | 6976 | 20272 | 1424 | 146592 |

### lru@45056

First divergence swebench__astropy__astropy-13453__minimax:turn_9 | Request-level abs diff 0.1618 pp (net -0.1618 pp, cancellation gap 0.0000 pp, divergent 1/78)

Completion order flipped True, active request delta 0

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| swebench__astropy__astropy-13453__minimax:turn_9 | 9872 | 7824 | -2048 | 14416 | 29376 | 1152 | 230880 |

### slru@45056

First divergence N/A | Request-level abs diff 0.0000 pp (net +0.0000 pp, cancellation gap 0.0000 pp, divergent 0/78)

Completion order flipped False, active request delta 0

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |

### tlru@45056

First divergence N/A | Request-level abs diff 0.0000 pp (net +0.0000 pp, cancellation gap 0.0000 pp, divergent 0/78)

Completion order flipped False, active request delta 0

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |

### priority@45056

First divergence swebench__astropy__astropy-13579__minimax:turn_4 | Request-level abs diff 0.1428 pp (net +0.1125 pp, cancellation gap 0.0303 pp, divergent 2/78)

Completion order flipped True, active request delta -1

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| swebench__astropy__astropy-13579__minimax:turn_4 | 11392 | 13008 | 1616 | 13072 | 31696 | 144 | 5760 |
| swebench__astropy__astropy-12907__minimax:turn_8 | 8016 | 7824 | -192 | 8288 | 36208 | 416 | 129584 |

### lru@65536

First divergence swebench__astropy__astropy-13236__minimax:turn_11 | Request-level abs diff 2.7489 pp (net +1.0907 pp, cancellation gap 1.6582 pp, divergent 6/78)

Completion order flipped True, active request delta -1

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| swebench__astropy__astropy-13398__minimax:turn_13 | 9712 | 23408 | 13696 | 25056 | 39824 | 624 | 124272 |
| swebench__astropy__astropy-13236__minimax:turn_12 | 10368 | 19872 | 9504 | 5280 | 59168 | 944 | 40960 |
| swebench__astropy__astropy-13236__minimax:turn_13 | 18560 | 10144 | -8416 | 15280 | 50032 | 64 | 74400 |
| swebench__astropy__astropy-13398__minimax:turn_12 | 11760 | 9712 | -2048 | 23872 | 39872 | 1664 | 87792 |
| swebench__astropy__astropy-13236__minimax:turn_11 | 12640 | 13744 | 1104 | 6976 | 57936 | 432 | 8976 |
| swebench__astropy__astropy-13453__minimax:turn_11 | 15680 | 15648 | -32 | 15248 | 50080 | 96 | 23488 |

### slru@65536

First divergence swebench__astropy__astropy-13236__minimax:turn_12 | Request-level abs diff 0.2692 pp (net +0.2641 pp, cancellation gap 0.0051 pp, divergent 2/78)

Completion order flipped True, active request delta -1

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| swebench__astropy__astropy-13236__minimax:turn_12 | 10368 | 13744 | 3376 | 11520 | 53040 | 832 | 42544 |
| swebench__astropy__astropy-13236__minimax:turn_13 | 10144 | 10112 | -32 | 15280 | 50000 | 80 | 82256 |

### tlru@65536

First divergence swebench__astropy__astropy-13579__minimax:turn_10 | Request-level abs diff 2.1081 pp (net +1.7846 pp, cancellation gap 0.3236 pp, divergent 5/78)

Completion order flipped True, active request delta 0

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| swebench__astropy__astropy-13398__minimax:turn_13 | 9712 | 23408 | 13696 | 25056 | 39824 | 624 | 126304 |
| swebench__astropy__astropy-13236__minimax:turn_12 | 10368 | 15792 | 5424 | 9280 | 55088 | 1024 | 41040 |
| swebench__astropy__astropy-13579__minimax:turn_10 | 17104 | 20400 | 3296 | 8432 | 56768 | 112 | 7424 |
| swebench__astropy__astropy-13236__minimax:turn_13 | 7920 | 10144 | 2224 | 15280 | 50032 | 64 | 76432 |
| swebench__astropy__astropy-13398__minimax:turn_12 | 11760 | 9712 | -2048 | 23872 | 39872 | 1664 | 89824 |

### priority@65536

First divergence swebench__astropy__astropy-13236__minimax:turn_12 | Request-level abs diff 0.7621 pp (net +0.7394 pp, cancellation gap 0.0227 pp, divergent 2/78)

Completion order flipped True, active request delta -1

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| swebench__astropy__astropy-13236__minimax:turn_12 | 10368 | 19872 | 9504 | 5184 | 59296 | 960 | 56176 |
| swebench__astropy__astropy-13236__minimax:turn_13 | 10112 | 9968 | -144 | 15280 | 49968 | 160 | 81056 |
