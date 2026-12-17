# KV cache evaluation

MAE 0.4308 pp, MaxAE 1.1850 pp

Gate True, excellence True, stretch (0.3 pp) False

## Evaluation matrix

| Policy | KV slots | Server | Simulator | Error (pp) | Absolute (pp) | Server requests | Failed | Sim requests | Failed | Repeat SD (pp) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| lru | 36864 | 46.88% | 46.52% | -0.3577 | 0.3577 | 94 | 0 | 94 | 0 | N/A |
| slru | 36864 | 47.17% | 46.87% | -0.3074 | 0.3074 | 94 | 0 | 94 | 0 | N/A |
| tlru | 36864 | 47.11% | 46.15% | -0.9558 | 0.9558 | 94 | 0 | 94 | 0 | N/A |
| priority | 36864 | 47.29% | 46.15% | -1.1346 | 1.1346 | 94 | 0 | 94 | 0 | N/A |
| lru | 53248 | 52.68% | 52.68% | 0.0000 | 0.0000 | 94 | 0 | 94 | 0 | 0.7229 |
| slru | 53248 | 53.57% | 53.57% | 0.0000 | 0.0000 | 94 | 0 | 94 | 0 | N/A |
| tlru | 53248 | 54.11% | 54.11% | 0.0000 | 0.0000 | 94 | 0 | 94 | 0 | N/A |
| priority | 53248 | 53.93% | 53.93% | 0.0000 | 0.0000 | 94 | 0 | 94 | 0 | N/A |
| lru | 73728 | 58.74% | 58.74% | 0.0000 | 0.0000 | 94 | 0 | 94 | 0 | N/A |
| slru | 73728 | 59.62% | 59.26% | -0.3521 | 0.3521 | 94 | 0 | 94 | 0 | N/A |
| tlru | 73728 | 59.63% | 58.44% | -1.1850 | 1.1850 | 94 | 0 | 94 | 0 | N/A |
| priority | 73728 | 58.91% | 58.03% | -0.8775 | 0.8775 | 94 | 0 | 94 | 0 | N/A |

| Policy | MAE (pp) |
| --- | --- |
| lru | 0.1192 |
| slru | 0.2198 |
| tlru | 0.7136 |
| priority | 0.6707 |

| KV slots | MAE (pp) |
| --- | --- |
| 36864 | 0.6889 |
| 53248 | 0.0000 |
| 73728 | 0.6037 |

## Capacity plan

| KV slots | Server best | Hit rate | Sim best | Hit rate | Spearman | Kendall |
| --- | --- | --- | --- | --- | --- | --- |
| 36864 | priority | 47.29% | slru | 46.87% | -0.2108 | -0.1826 |
| 53248 | tlru | 54.11% | tlru | 54.11% | 1.0000 | 1.0000 |
| 73728 | tlru | 59.63% | slru | 59.26% | 0.0000 | 0.0000 |

| Target | Server minimum | Policy | Sim minimum | Policy |
| --- | --- | --- | --- | --- |
| 50.00% | 53248 | tlru | 53248 | tlru |
| 70.00% | N/A | N/A | N/A | N/A |
| 85.00% | N/A | N/A | N/A | N/A |

## Repeat statistics

```json
{
  "lru@53248": {
    "runs": 3,
    "hit_rates_pct": [
      52.6801,
      53.9321,
      52.6801
    ],
    "mean_pct": 53.0975,
    "std_pp": 0.7229,
    "range_pp": 1.252
  }
}
```

## Ablations

```json
[
  {
    "tier": "1_naive_serial_page_lru",
    "mae_pp": 13.8925,
    "max_abs_error_pp": 17.2657,
    "passes_gate": false,
    "passes_excellence": false
  },
  {
    "tier": "2_uncalibrated_linear_closed_loop_hisim",
    "mae_pp": 0.9665,
    "max_abs_error_pp": 1.8948,
    "passes_gate": true,
    "passes_excellence": true
  },
  {
    "tier": "3_calibrated_calibrated_ml_closed_loop_hisim",
    "mae_pp": 0.4308,
    "max_abs_error_pp": 1.185,
    "passes_gate": true,
    "passes_excellence": true,
    "passes_stretch_0_3pp": false
  }
]
```

## Divergences

### lru@36864

First divergence 6ec3296ff5a1f4f0ed4507093863aa53a4cc:subagent:9:subagent_009_c0938989:6 | Request-level abs diff 0.3577 pp (net -0.3577 pp, cancellation gap 0.0000 pp, divergent 1/94)

Completion order flipped False, active request delta 0

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 6ec3296ff5a1f4f0ed4507093863aa53a4cc:subagent:9:subagent_009_c0938989:6 | 4096 | 0 | -4096 | 36816 | 0 | 48 | 510640 |

### slru@36864

First divergence 6ec3296ff5a1f4f0ed4507093863aa53a4cc:subagent:9:subagent_009_c0938989:3 | Request-level abs diff 2.0960 pp (net -0.3074 pp, cancellation gap 1.7886 pp, divergent 4/94)

Completion order flipped True, active request delta 0

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 6ec3296ff5a1f4f0ed4507093863aa53a4cc:subagent:9:subagent_009_c0938989:7 | 30144 | 16384 | -13760 | 18832 | 16384 | 1648 | 553328 |
| 27de9ca964aa7905c2f5438db8bdd72d8b02:subagent:1:subagent_001_1cac56a8:1 | 2048 | 6144 | 4096 | 30320 | 6144 | 400 | 371056 |
| 27de9ca964aa7905c2f5438db8bdd72d8b02:subagent:5:subagent_005_9010faa2:2 | 2048 | 6144 | 4096 | 28992 | 6144 | 1728 | 481184 |
| 6ec3296ff5a1f4f0ed4507093863aa53a4cc:subagent:9:subagent_009_c0938989:3 | 10240 | 12288 | 2048 | 23632 | 12288 | 944 | 234592 |

### tlru@36864

First divergence f5a33d22f368182860a2a60fa9fb6ab0831c:subagent:10:subagent_010_f260f034:0 | Request-level abs diff 1.3135 pp (net -0.9558 pp, cancellation gap 0.3577 pp, divergent 3/94)

Completion order flipped False, active request delta -6

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 6ec3296ff5a1f4f0ed4507093863aa53a4cc:subagent:9:subagent_009_c0938989:7 | 30144 | 18432 | -11712 | 16784 | 18432 | 1648 | 563568 |
| 6ec3296ff5a1f4f0ed4507093863aa53a4cc:subagent:9:subagent_009_c0938989:3 | 10240 | 12288 | 2048 | 23632 | 12288 | 944 | 232544 |
| f5a33d22f368182860a2a60fa9fb6ab0831c:subagent:10:subagent_010_f260f034:0 | 24576 | 23296 | -1280 | 10736 | 25344 | 784 | 136400 |

### priority@36864

First divergence f5a33d22f368182860a2a60fa9fb6ab0831c:subagent:10:subagent_010_f260f034:0 | Request-level abs diff 1.4924 pp (net -1.1346 pp, cancellation gap 0.3577 pp, divergent 3/94)

Completion order flipped False, active request delta -6

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 6ec3296ff5a1f4f0ed4507093863aa53a4cc:subagent:9:subagent_009_c0938989:7 | 30144 | 18432 | -11712 | 16784 | 18432 | 1648 | 563568 |
| f5a33d22f368182860a2a60fa9fb6ab0831c:subagent:10:subagent_010_f260f034:0 | 26624 | 23296 | -3328 | 10736 | 25344 | 784 | 138448 |
| 6ec3296ff5a1f4f0ed4507093863aa53a4cc:subagent:9:subagent_009_c0938989:3 | 10240 | 12288 | 2048 | 23632 | 12288 | 944 | 234592 |

### lru@53248

First divergence N/A | Request-level abs diff 0.0000 pp (net +0.0000 pp, cancellation gap 0.0000 pp, divergent 0/94)

Completion order flipped False, active request delta 0

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |

### slru@53248

First divergence N/A | Request-level abs diff 0.0000 pp (net +0.0000 pp, cancellation gap 0.0000 pp, divergent 0/94)

Completion order flipped False, active request delta 0

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |

### tlru@53248

First divergence N/A | Request-level abs diff 0.0000 pp (net +0.0000 pp, cancellation gap 0.0000 pp, divergent 0/94)

Completion order flipped False, active request delta 0

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |

### priority@53248

First divergence N/A | Request-level abs diff 0.0000 pp (net +0.0000 pp, cancellation gap 0.0000 pp, divergent 0/94)

Completion order flipped False, active request delta 0

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |

### lru@73728

First divergence N/A | Request-level abs diff 0.0000 pp (net +0.0000 pp, cancellation gap 0.0000 pp, divergent 0/94)

Completion order flipped False, active request delta 0

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |

### slru@73728

First divergence a26302776b9ed6524bac18bdf9a9430f4170:subagent:3:subagent_003_c8bb7af9:5 | Request-level abs diff 3.1692 pp (net -0.3521 pp, cancellation gap 2.8171 pp, divergent 7/94)

Completion order flipped True, active request delta 0

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| a26302776b9ed6524bac18bdf9a9430f4170:subagent:3:subagent_003_c8bb7af9:5 | 0 | 8064 | 8064 | 18976 | 53120 | 1072 | 198832 |
| 27de9ca964aa7905c2f5438db8bdd72d8b02:subagent:1:subagent_001_1cac56a8:1 | 28544 | 20480 | -8064 | 22704 | 50432 | 512 | 273456 |
| 27de9ca964aa7905c2f5438db8bdd72d8b02:subagent:3:subagent_003_ffed64bf:1 | 28544 | 20544 | -8000 | 36208 | 37312 | 80 | 300160 |
| 27de9ca964aa7905c2f5438db8bdd72d8b02:subagent:5:subagent_005_9010faa2:0 | 22528 | 28544 | 6016 | 22528 | 48960 | 1824 | 241040 |
| 6ec3296ff5a1f4f0ed4507093863aa53a4cc:subagent:9:subagent_009_c0938989:5 | 8192 | 10240 | 2048 | 22112 | 50560 | 416 | 253328 |
| 27de9ca964aa7905c2f5438db8bdd72d8b02:subagent:5:subagent_005_9010faa2:1 | 22528 | 20480 | -2048 | 22528 | 49536 | 1536 | 311856 |
| 27de9ca964aa7905c2f5438db8bdd72d8b02:subagent:5:subagent_005_9010faa2:2 | 22528 | 20480 | -2048 | 12656 | 60864 | 192 | 369968 |

### tlru@73728

First divergence a26302776b9ed6524bac18bdf9a9430f4170:subagent:3:subagent_003_c8bb7af9:5 | Request-level abs diff 2.7276 pp (net -1.1850 pp, cancellation gap 1.5427 pp, divergent 6/94)

Completion order flipped True, active request delta 0

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 27de9ca964aa7905c2f5438db8bdd72d8b02:subagent:3:subagent_003_ffed64bf:1 | 26688 | 18496 | -8192 | 38256 | 35264 | 80 | 303552 |
| 27de9ca964aa7905c2f5438db8bdd72d8b02:subagent:1:subagent_001_1cac56a8:1 | 28544 | 20480 | -8064 | 22704 | 50432 | 512 | 276848 |
| 27de9ca964aa7905c2f5438db8bdd72d8b02:subagent:5:subagent_005_9010faa2:2 | 24640 | 18496 | -6144 | 14704 | 58880 | 128 | 377328 |
| 27de9ca964aa7905c2f5438db8bdd72d8b02:subagent:5:subagent_005_9010faa2:0 | 22528 | 28544 | 6016 | 22528 | 48960 | 1824 | 244432 |
| 6ec3296ff5a1f4f0ed4507093863aa53a4cc:subagent:9:subagent_009_c0938989:5 | 8192 | 10240 | 2048 | 22112 | 50560 | 416 | 256720 |
| a26302776b9ed6524bac18bdf9a9430f4170:subagent:3:subagent_003_c8bb7af9:5 | 3904 | 4672 | 768 | 23104 | 49728 | 336 | 198096 |

### priority@73728

First divergence 27de9ca964aa7905c2f5438db8bdd72d8b02:subagent:5:subagent_005_9010faa2:0 | Request-level abs diff 2.2861 pp (net -0.8775 pp, cancellation gap 1.4085 pp, divergent 4/94)

Completion order flipped True, active request delta -4

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 27de9ca964aa7905c2f5438db8bdd72d8b02:subagent:3:subagent_003_ffed64bf:1 | 28544 | 18496 | -10048 | 38256 | 35264 | 80 | 308224 |
| 27de9ca964aa7905c2f5438db8bdd72d8b02:subagent:1:subagent_001_1cac56a8:1 | 28544 | 20480 | -8064 | 22704 | 50432 | 512 | 281520 |
| 27de9ca964aa7905c2f5438db8bdd72d8b02:subagent:5:subagent_005_9010faa2:0 | 22528 | 28544 | 6016 | 22528 | 48960 | 1824 | 249104 |
| 6ec3296ff5a1f4f0ed4507093863aa53a4cc:subagent:9:subagent_009_c0938989:5 | 8192 | 10240 | 2048 | 22112 | 50560 | 416 | 261392 |
