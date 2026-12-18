# KV cache evaluation

MAE 0.1239 pp, MaxAE 0.3078 pp

Gate True, excellence True, stretch (0.3 pp) True

## Evaluation matrix

| Policy | KV slots | Server | Simulator | Error (pp) | Absolute (pp) | Server requests | Failed | Sim requests | Failed | Repeat SD (pp) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| lru | 28672 | 0.84% | 0.94% | 0.1042 | 0.1042 | 156 | 0 | 156 | 0 | N/A |
| slru | 28672 | 0.85% | 0.94% | 0.0900 | 0.0900 | 156 | 0 | 156 | 0 | N/A |
| tlru | 28672 | 0.84% | 0.94% | 0.1042 | 0.1042 | 156 | 0 | 156 | 0 | N/A |
| priority | 28672 | 0.83% | 0.94% | 0.1089 | 0.1089 | 156 | 0 | 156 | 0 | N/A |
| lru | 45056 | 1.17% | 1.07% | -0.0947 | 0.0947 | 156 | 0 | 156 | 0 | N/A |
| slru | 45056 | 1.38% | 1.07% | -0.3078 | 0.3078 | 156 | 0 | 156 | 0 | N/A |
| tlru | 45056 | 1.25% | 1.16% | -0.0864 | 0.0864 | 156 | 0 | 156 | 0 | N/A |
| priority | 45056 | 1.19% | 1.09% | -0.0947 | 0.0947 | 156 | 0 | 156 | 0 | N/A |

| Policy | MAE (pp) |
| --- | --- |
| lru | 0.0994 |
| slru | 0.1989 |
| tlru | 0.0953 |
| priority | 0.1018 |

| KV slots | MAE (pp) |
| --- | --- |
| 28672 | 0.1018 |
| 45056 | 0.1459 |

## Capacity plan

| KV slots | Server best | Hit rate | Sim best | Hit rate | Spearman | Kendall |
| --- | --- | --- | --- | --- | --- | --- |
| 28672 | slru | 0.85% | lru | 0.94% | N/A | N/A |
| 45056 | slru | 1.38% | tlru | 1.16% | 0.1054 | 0.1826 |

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
    "mae_pp": 71.5295,
    "max_abs_error_pp": 71.7398,
    "passes_gate": false,
    "passes_excellence": false
  },
  {
    "tier": "2_uncalibrated_linear_closed_loop_hisim",
    "mae_pp": 0.5148,
    "max_abs_error_pp": 0.644,
    "passes_gate": true,
    "passes_excellence": true
  },
  {
    "tier": "3_calibrated_calibrated_ml_closed_loop_hisim",
    "mae_pp": 0.1239,
    "max_abs_error_pp": 0.3078,
    "passes_gate": true,
    "passes_excellence": true,
    "passes_stretch_0_3pp": true
  }
]
```

## Divergences

### lru@28672

First divergence deepseek-flash_audit_text_converter:turn_0 | Request-level abs diff 0.1515 pp (net +0.1042 pp, cancellation gap 0.0474 pp, divergent 3/156)

Completion order flipped False, active request delta 0

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| deepseek-flash_audit_async_collector:turn_2 | 64 | 1792 | 1728 | 128 | 2928 | 4560 | 0 |
| deepseek-flash_audit_closed_loop:turn_2 | 320 | 64 | -256 | 4720 | 4768 | 768 | 4144 |
| deepseek-flash_audit_text_converter:turn_0 | 64 | 0 | -64 | 0 | 0 | 26592 | 0 |

### slru@28672

First divergence deepseek-flash_audit_tests_coverage:turn_0 | Request-level abs diff 0.1847 pp (net +0.0900 pp, cancellation gap 0.0947 pp, divergent 5/156)

Completion order flipped False, active request delta 0

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| deepseek-flash_audit_cli_presets:turn_2 | 64 | 1920 | 1856 | 4144 | 4768 | 752 | 0 |
| deepseek-flash_audit_closed_loop:turn_2 | 320 | 64 | -256 | 4784 | 4768 | 704 | 4080 |
| deepseek-flash_audit_closed_loop:turn_3 | 320 | 64 | -256 | 9296 | 64 | 2752 | 84400 |
| deepseek-flash_audit_tests_coverage:turn_0 | 64 | 0 | -64 | 0 | 0 | 26800 | 0 |
| deepseek-flash_audit_text_converter:turn_0 | 64 | 0 | -64 | 0 | 0 | 26592 | 0 |

### tlru@28672

First divergence deepseek-flash_audit_replay_client:turn_0 | Request-level abs diff 0.1705 pp (net +0.1042 pp, cancellation gap 0.0663 pp, divergent 5/156)

Completion order flipped False, active request delta 1

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| deepseek-flash_audit_cli_presets:turn_2 | 64 | 1920 | 1856 | 4144 | 4768 | 752 | 0 |
| deepseek-flash_audit_closed_loop:turn_2 | 320 | 64 | -256 | 4720 | 4768 | 768 | 4144 |
| deepseek-flash_audit_replay_client:turn_0 | 64 | 0 | -64 | 0 | 0 | 26976 | 0 |
| deepseek-flash_audit_tests_coverage:turn_0 | 64 | 0 | -64 | 0 | 0 | 26800 | 0 |
| deepseek-flash_audit_text_converter:turn_0 | 64 | 0 | -64 | 0 | 0 | 26592 | 0 |

### priority@28672

First divergence deepseek-flash_audit_tests_coverage:turn_0 | Request-level abs diff 0.1657 pp (net +0.1089 pp, cancellation gap 0.0568 pp, divergent 4/156)

Completion order flipped False, active request delta 0

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| deepseek-flash_audit_cli_presets:turn_2 | 64 | 1920 | 1856 | 4144 | 4768 | 752 | 0 |
| deepseek-flash_audit_closed_loop:turn_2 | 320 | 64 | -256 | 4720 | 4768 | 768 | 4144 |
| deepseek-flash_audit_tests_coverage:turn_0 | 64 | 0 | -64 | 0 | 0 | 26800 | 0 |
| deepseek-flash_audit_text_converter:turn_0 | 64 | 0 | -64 | 0 | 0 | 26592 | 0 |

### lru@45056

First divergence deepseek-flash_audit_replay_client:turn_0 | Request-level abs diff 0.0947 pp (net -0.0947 pp, cancellation gap 0.0000 pp, divergent 4/156)

Completion order flipped False, active request delta 0

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| deepseek-flash_audit_metrics_integrity:turn_2 | 1152 | 64 | -1088 | 2992 | 7680 | 1488 | 1232 |
| deepseek-flash_audit_replay_client:turn_0 | 64 | 0 | -64 | 0 | 0 | 43360 | 0 |
| deepseek-flash_audit_tests_coverage:turn_0 | 64 | 0 | -64 | 0 | 0 | 43184 | 0 |
| deepseek-flash_audit_text_converter:turn_0 | 64 | 0 | -64 | 0 | 0 | 42976 | 0 |

### slru@45056

First divergence deepseek-flash_audit_replay_client:turn_0 | Request-level abs diff 0.3078 pp (net -0.3078 pp, cancellation gap 0.0000 pp, divergent 6/156)

Completion order flipped False, active request delta 0

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| deepseek-flash_audit_async_collector:turn_3 | 1792 | 64 | -1728 | 7936 | 64 | 320 | 42512 |
| deepseek-flash_audit_calibration:turn_3 | 1216 | 64 | -1152 | 10208 | 64 | 880 | 33712 |
| deepseek-flash_audit_metrics_integrity:turn_2 | 1152 | 64 | -1088 | 2992 | 7680 | 1488 | 1232 |
| deepseek-flash_audit_replay_client:turn_0 | 64 | 0 | -64 | 0 | 0 | 43360 | 0 |
| deepseek-flash_audit_tests_coverage:turn_0 | 64 | 0 | -64 | 0 | 0 | 43184 | 0 |
| deepseek-flash_audit_text_converter:turn_0 | 64 | 0 | -64 | 0 | 0 | 42976 | 0 |

### tlru@45056

First divergence deepseek-flash_audit_tests_coverage:turn_0 | Request-level abs diff 0.0935 pp (net -0.0864 pp, cancellation gap 0.0071 pp, divergent 4/156)

Completion order flipped False, active request delta 0

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| deepseek-flash_audit_metrics_integrity:turn_2 | 1152 | 64 | -1088 | 2992 | 7680 | 1488 | 1232 |
| deepseek-flash_audit_tests_coverage:turn_0 | 64 | 0 | -64 | 0 | 0 | 43184 | 0 |
| deepseek-flash_audit_text_converter:turn_0 | 64 | 0 | -64 | 0 | 0 | 42976 | 0 |
| deepseek-flash_audit_cli_presets:turn_2 | 1872 | 1920 | 48 | 336 | 4768 | 17168 | 0 |

### priority@45056

First divergence deepseek-flash_audit_replay_client:turn_0 | Request-level abs diff 0.0947 pp (net -0.0947 pp, cancellation gap 0.0000 pp, divergent 4/156)

Completion order flipped False, active request delta 1

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| deepseek-flash_audit_metrics_integrity:turn_2 | 1152 | 64 | -1088 | 2992 | 7680 | 1488 | 1232 |
| deepseek-flash_audit_replay_client:turn_0 | 64 | 0 | -64 | 0 | 0 | 43360 | 0 |
| deepseek-flash_audit_tests_coverage:turn_0 | 64 | 0 | -64 | 0 | 0 | 43184 | 0 |
| deepseek-flash_audit_text_converter:turn_0 | 64 | 0 | -64 | 0 | 0 | 42976 | 0 |
