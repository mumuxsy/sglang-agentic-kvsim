# KV cache evaluation

MAE 0.2961 pp, MaxAE 0.7883 pp

Gate True, excellence True, stretch (0.3 pp) True

## Evaluation matrix

| Policy | KV slots | Server | Simulator | Error (pp) | Absolute (pp) | Server requests | Failed | Sim requests | Failed | Repeat SD (pp) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| lru | 28672 | 8.82% | 8.82% | 0.0000 | 0.0000 | 163 | 0 | 163 | 0 | N/A |
| slru | 28672 | 8.65% | 8.65% | 0.0000 | 0.0000 | 163 | 0 | 163 | 0 | N/A |
| tlru | 28672 | 9.42% | 9.42% | 0.0000 | 0.0000 | 163 | 0 | 163 | 0 | N/A |
| priority | 28672 | 8.65% | 8.65% | 0.0000 | 0.0000 | 163 | 0 | 163 | 0 | N/A |
| lru | 45056 | 22.30% | 23.08% | 0.7784 | 0.7784 | 163 | 0 | 163 | 0 | N/A |
| slru | 45056 | 28.23% | 28.23% | 0.0000 | 0.0000 | 163 | 0 | 163 | 0 | N/A |
| tlru | 45056 | 22.10% | 22.89% | 0.7883 | 0.7883 | 163 | 0 | 163 | 0 | N/A |
| priority | 45056 | 24.68% | 25.47% | 0.7883 | 0.7883 | 163 | 0 | 163 | 0 | N/A |
| lru | 60048 | 31.50% | 32.04% | 0.5412 | 0.5412 | 163 | 0 | 163 | 0 | N/A |
| slru | 60048 | 27.22% | 27.22% | 0.0000 | 0.0000 | 163 | 0 | 163 | 0 | N/A |
| tlru | 60048 | 31.90% | 31.24% | -0.6573 | 0.6573 | 163 | 0 | 163 | 0 | N/A |
| priority | 60048 | 32.16% | 32.16% | 0.0000 | 0.0000 | 163 | 0 | 163 | 0 | N/A |

| Policy | MAE (pp) |
| --- | --- |
| lru | 0.4399 |
| slru | 0.0000 |
| tlru | 0.4819 |
| priority | 0.2628 |

| KV slots | MAE (pp) |
| --- | --- |
| 28672 | 0.0000 |
| 45056 | 0.5887 |
| 60048 | 0.2996 |

## Capacity plan

| KV slots | Server best | Hit rate | Sim best | Hit rate | Spearman | Kendall |
| --- | --- | --- | --- | --- | --- | --- |
| 28672 | tlru | 9.42% | tlru | 9.42% | 1.0000 | 1.0000 |
| 45056 | slru | 28.23% | slru | 28.23% | 1.0000 | 1.0000 |
| 60048 | priority | 32.16% | priority | 32.16% | 0.8000 | 0.6667 |

| Target | Server minimum | Policy | Sim minimum | Policy |
| --- | --- | --- | --- | --- |
| 50.00% | N/A | N/A | N/A | N/A |
| 70.00% | N/A | N/A | N/A | N/A |
| 85.00% | N/A | N/A | N/A | N/A |

## Ablations

```json
[
  {
    "tier": "1_naive_serial_page_lru",
    "mae_pp": 62.6507,
    "max_abs_error_pp": 74.958,
    "passes_gate": false,
    "passes_excellence": false
  },
  {
    "tier": "2_uncalibrated_linear_closed_loop_hisim",
    "mae_pp": 1.6247,
    "max_abs_error_pp": 9.6941,
    "passes_gate": false,
    "passes_excellence": false
  },
  {
    "tier": "3_calibrated_calibrated_ml_closed_loop_hisim",
    "mae_pp": 0.2961,
    "max_abs_error_pp": 0.7883,
    "passes_gate": true,
    "passes_excellence": true,
    "passes_stretch_0_3pp": true
  }
]
```

## Divergences

### lru@28672

First divergence N/A | Request-level abs diff 0.0000 pp (net +0.0000 pp, cancellation gap 0.0000 pp, divergent 0/163)

Completion order flipped False, active request delta 0

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |

### slru@28672

First divergence N/A | Request-level abs diff 0.0000 pp (net +0.0000 pp, cancellation gap 0.0000 pp, divergent 0/163)

Completion order flipped False, active request delta 0

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |

### tlru@28672

First divergence N/A | Request-level abs diff 0.0000 pp (net +0.0000 pp, cancellation gap 0.0000 pp, divergent 0/163)

Completion order flipped False, active request delta 0

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |

### priority@28672

First divergence N/A | Request-level abs diff 0.0000 pp (net +0.0000 pp, cancellation gap 0.0000 pp, divergent 0/163)

Completion order flipped False, active request delta 0

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |

### lru@45056

First divergence 02bc0afb13f7a2d9efa86c28511261d85c0e:subagent:3:subagent_003_e7ee775f:8 | Request-level abs diff 2.6268 pp (net +0.7784 pp, cancellation gap 1.8484 pp, divergent 5/163)

Completion order flipped False, active request delta 0

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:3:subagent_003_055eaec8:5 | 0 | 22848 | 22848 | 960 | 29376 | 11008 | 1380672 |
| 02bc0afb13f7a2d9efa86c28511261d85c0e:subagent:7:subagent_007_533c0636:6 | 0 | 21248 | 21248 | 7680 | 21248 | 16128 | 1490432 |
| 02bc0afb13f7a2d9efa86c28511261d85c0e:subagent:3:subagent_003_e7ee775f:8 | 16576 | 0 | -16576 | 21440 | 0 | 13376 | 924736 |
| 02bc0afb13f7a2d9efa86c28511261d85c0e:main:6 | 6528 | 0 | -6528 | 7488 | 21696 | 15232 | 1454272 |
| 02bc0afb13f7a2d9efa86c28511261d85c0e:subagent:7:subagent_007_533c0636:5 | 20928 | 20096 | -832 | 24192 | 20096 | 768 | 1466240 |

### slru@45056

First divergence N/A | Request-level abs diff 0.0000 pp (net +0.0000 pp, cancellation gap 0.0000 pp, divergent 0/163)

Completion order flipped False, active request delta 0

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |

### tlru@45056

First divergence 02bc0afb13f7a2d9efa86c28511261d85c0e:subagent:7:subagent_007_533c0636:5 | Request-level abs diff 0.8525 pp (net +0.7883 pp, cancellation gap 0.0642 pp, divergent 2/163)

Completion order flipped False, active request delta 1

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 02bc0afb13f7a2d9efa86c28511261d85c0e:subagent:7:subagent_007_533c0636:6 | 0 | 21248 | 21248 | 7680 | 21248 | 16128 | 1513024 |
| 02bc0afb13f7a2d9efa86c28511261d85c0e:subagent:7:subagent_007_533c0636:5 | 20928 | 20096 | -832 | 24192 | 20096 | 768 | 1488832 |

### priority@45056

First divergence 02bc0afb13f7a2d9efa86c28511261d85c0e:subagent:7:subagent_007_533c0636:5 | Request-level abs diff 0.8525 pp (net +0.7883 pp, cancellation gap 0.0642 pp, divergent 2/163)

Completion order flipped False, active request delta 0

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 02bc0afb13f7a2d9efa86c28511261d85c0e:subagent:7:subagent_007_533c0636:6 | 0 | 21248 | 21248 | 7680 | 21248 | 16128 | 1569344 |
| 02bc0afb13f7a2d9efa86c28511261d85c0e:subagent:7:subagent_007_533c0636:5 | 20928 | 20096 | -832 | 24192 | 20096 | 768 | 1545152 |

### lru@60048

First divergence 7498029bdea4c18e5572e1e616fa9dff6068:main:5 | Request-level abs diff 0.5412 pp (net +0.5412 pp, cancellation gap 0.0000 pp, divergent 2/163)

Completion order flipped False, active request delta 0

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 02bc0afb13f7a2d9efa86c28511261d85c0e:subagent:4:subagent_004_73285f26:4 | 16576 | 24064 | 7488 | 0 | 24064 | 13456 | 1118656 |
| 7498029bdea4c18e5572e1e616fa9dff6068:main:5 | 0 | 6528 | 6528 | 0 | 27648 | 20112 | 835584 |

### slru@60048

First divergence N/A | Request-level abs diff 0.0000 pp (net +0.0000 pp, cancellation gap 0.0000 pp, divergent 0/163)

Completion order flipped False, active request delta 0

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |

### tlru@60048

First divergence 7498029bdea4c18e5572e1e616fa9dff6068:subagent:1:subagent_001_5067fe1d:1 | Request-level abs diff 1.9373 pp (net -0.6573 pp, cancellation gap 1.2800 pp, divergent 3/163)

Completion order flipped False, active request delta 1

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:1:subagent_001_5067fe1d:1 | 17024 | 0 | -17024 | 55872 | 0 | 4176 | 11904 |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:2:subagent_002_2ac2737a:2 | 0 | 16576 | 16576 | 0 | 16576 | 14992 | 51200 |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:1:subagent_001_5067fe1d:2 | 16576 | 0 | -16576 | 38208 | 0 | 5456 | 161856 |

### priority@60048

First divergence N/A | Request-level abs diff 0.0000 pp (net +0.0000 pp, cancellation gap 0.0000 pp, divergent 0/163)

Completion order flipped False, active request delta 0

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
