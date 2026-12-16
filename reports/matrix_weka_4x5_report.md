# KV cache evaluation

MAE 0.4475 pp, MaxAE 1.3813 pp

Gate True, excellence True, stretch (0.3 pp) False

## Evaluation matrix

| Policy | KV slots | Server | Simulator | Error (pp) | Absolute (pp) | Server requests | Failed | Sim requests | Failed | Repeat SD (pp) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| lru | 28672 | 32.73% | 32.64% | -0.0914 | 0.0914 | 163 | 0 | 163 | 0 | N/A |
| slru | 28672 | 33.30% | 33.15% | -0.1507 | 0.1507 | 163 | 0 | 163 | 0 | N/A |
| tlru | 28672 | 32.99% | 32.82% | -0.1705 | 0.1705 | 163 | 0 | 163 | 0 | N/A |
| priority | 28672 | 32.98% | 33.07% | 0.0865 | 0.0865 | 163 | 0 | 163 | 0 | N/A |
| lru | 45056 | 51.29% | 49.92% | -1.3715 | 1.3715 | 163 | 0 | 163 | 0 | 0.9473 |
| slru | 45056 | 51.13% | 51.45% | 0.3163 | 0.3163 | 163 | 0 | 163 | 0 | 0.0000 |
| tlru | 45056 | 51.11% | 50.26% | -0.8501 | 0.8501 | 163 | 0 | 163 | 0 | N/A |
| priority | 45056 | 50.38% | 49.37% | -1.0082 | 1.0082 | 163 | 0 | 163 | 0 | N/A |
| lru | 61440 | 58.78% | 58.20% | -0.5758 | 0.5758 | 163 | 0 | 163 | 0 | N/A |
| slru | 61440 | 61.00% | 61.09% | 0.0890 | 0.0890 | 163 | 0 | 163 | 0 | N/A |
| tlru | 61440 | 58.00% | 59.38% | 1.3813 | 1.3813 | 163 | 0 | 163 | 0 | N/A |
| priority | 61440 | 58.72% | 59.47% | 0.7537 | 0.7537 | 163 | 0 | 163 | 0 | 0.0000 |
| lru | 77824 | 64.78% | 64.56% | -0.2199 | 0.2199 | 163 | 0 | 163 | 0 | N/A |
| slru | 77824 | 65.01% | 64.95% | -0.0568 | 0.0568 | 163 | 0 | 163 | 0 | N/A |
| tlru | 77824 | 64.07% | 64.08% | 0.0148 | 0.0148 | 163 | 0 | 163 | 0 | N/A |
| priority | 77824 | 63.77% | 63.90% | 0.1285 | 0.1285 | 163 | 0 | 163 | 0 | N/A |
| lru | 94208 | 70.85% | 70.22% | -0.6252 | 0.6252 | 163 | 0 | 163 | 0 | N/A |
| slru | 94208 | 70.51% | 70.80% | 0.2866 | 0.2866 | 163 | 0 | 163 | 0 | N/A |
| tlru | 94208 | 70.27% | 70.66% | 0.3929 | 0.3929 | 163 | 0 | 163 | 0 | N/A |
| priority | 94208 | 69.59% | 69.97% | 0.3805 | 0.3805 | 163 | 0 | 163 | 0 | N/A |

| Policy | MAE (pp) |
| --- | --- |
| lru | 0.5768 |
| slru | 0.1799 |
| tlru | 0.5619 |
| priority | 0.4715 |

| KV slots | MAE (pp) |
| --- | --- |
| 28672 | 0.1248 |
| 45056 | 0.8865 |
| 61440 | 0.6999 |
| 77824 | 0.1050 |
| 94208 | 0.4213 |

## Capacity plan

| KV slots | Server best | Hit rate | Sim best | Hit rate | Spearman | Kendall |
| --- | --- | --- | --- | --- | --- | --- |
| 28672 | slru | 33.30% | slru | 33.15% | 0.8000 | 0.6667 |
| 45056 | lru | 51.29% | slru | 51.45% | 0.4000 | 0.3333 |
| 61440 | slru | 61.00% | slru | 61.09% | 0.4000 | 0.3333 |
| 77824 | slru | 65.01% | slru | 64.95% | 1.0000 | 1.0000 |
| 94208 | lru | 70.85% | slru | 70.80% | 0.4000 | 0.3333 |

| Target | Server minimum | Policy | Sim minimum | Policy |
| --- | --- | --- | --- | --- |
| 50.00% | 45056 | lru | 45056 | slru |
| 70.00% | 94208 | lru | 94208 | slru |
| 85.00% | N/A | N/A | N/A | N/A |

## Repeat statistics

```json
{
  "lru@45056": {
    "runs": 3,
    "hit_rates_pct": [
      51.2924,
      49.6516,
      49.6516
    ],
    "mean_pct": 50.1985,
    "std_pp": 0.9473,
    "range_pp": 1.6408
  },
  "slru@45056": {
    "runs": 3,
    "hit_rates_pct": [
      51.1318,
      51.1318,
      51.1318
    ],
    "mean_pct": 51.1318,
    "std_pp": 0.0,
    "range_pp": 0.0
  },
  "priority@61440": {
    "runs": 3,
    "hit_rates_pct": [
      58.7199,
      58.7199,
      58.7199
    ],
    "mean_pct": 58.7199,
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
    "mae_pp": 28.599,
    "max_abs_error_pp": 50.8748,
    "passes_gate": false,
    "passes_excellence": false
  },
  {
    "tier": "2_uncalibrated_linear_closed_loop_hisim",
    "mae_pp": 1.8861,
    "max_abs_error_pp": 5.1226,
    "passes_gate": false,
    "passes_excellence": false
  },
  {
    "tier": "3_calibrated_calibrated_ml_closed_loop_hisim",
    "mae_pp": 0.4475,
    "max_abs_error_pp": 1.3813,
    "passes_gate": true,
    "passes_excellence": true,
    "passes_stretch_0_3pp": false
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
| 02bc0afb13f7a2d9efa86c28511261d85c0e:subagent:5:subagent_005_fb7f13d2:4 | 6144 | 0 | -6144 | 28320 | 0 | 352 | 1306848 |
| 02bc0afb13f7a2d9efa86c28511261d85c0e:subagent:5:subagent_005_fb7f13d2:1 | 0 | 4096 | 4096 | 22640 | 4096 | 1936 | 1099760 |
| 02bc0afb13f7a2d9efa86c28511261d85c0e:subagent:4:subagent_004_73285f26:4 | 14336 | 16576 | 2240 | 8192 | 18432 | 2048 | 1326976 |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:2:subagent_002_2ac2737a:1 | 6144 | 4096 | -2048 | 23552 | 4096 | 1024 | 37520 |
| 02bc0afb13f7a2d9efa86c28511261d85c0e:main:2 | 2304 | 2048 | -256 | 25952 | 2048 | 672 | 1400544 |
| 02bc0afb13f7a2d9efa86c28511261d85c0e:main:3 | 4352 | 4096 | -256 | 23184 | 4096 | 1392 | 1411472 |

### slru@28672

First divergence 7498029bdea4c18e5572e1e616fa9dff6068:subagent:2:subagent_002_2ac2737a:0

Completion order flipped False, active request delta 0

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:2:subagent_002_2ac2737a:0 | 0 | 16384 | 16384 | 10240 | 16384 | 2048 | 9200 |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:1:subagent_001_5067fe1d:0 | 16384 | 0 | -16384 | 19440 | 0 | 9232 | 0 |
| 61c4d4d16f2ff84b31dc5970560c55d07dc7:subagent:4:subagent_004_af2d452e:1 | 4608 | 17920 | 13312 | 7680 | 18944 | 2048 | 308688 |
| 61c4d4d16f2ff84b31dc5970560c55d07dc7:subagent:6:subagent_006_e136051a:1 | 17920 | 4608 | -13312 | 23152 | 4608 | 912 | 293216 |
| 02bc0afb13f7a2d9efa86c28511261d85c0e:subagent:5:subagent_005_fb7f13d2:4 | 6144 | 0 | -6144 | 28320 | 0 | 352 | 1279200 |
| 02bc0afb13f7a2d9efa86c28511261d85c0e:subagent:5:subagent_005_fb7f13d2:1 | 0 | 4096 | 4096 | 22640 | 4096 | 1936 | 1072112 |
| 02bc0afb13f7a2d9efa86c28511261d85c0e:subagent:5:subagent_005_fb7f13d2:3 | 4096 | 0 | -4096 | 26960 | 0 | 1712 | 1204320 |
| 02bc0afb13f7a2d9efa86c28511261d85c0e:subagent:4:subagent_004_73285f26:4 | 14336 | 16576 | 2240 | 8192 | 18432 | 2048 | 1299328 |

### tlru@28672

First divergence 7498029bdea4c18e5572e1e616fa9dff6068:subagent:2:subagent_002_2ac2737a:0

Completion order flipped False, active request delta 0

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:2:subagent_002_2ac2737a:0 | 0 | 16384 | 16384 | 10240 | 16384 | 2048 | 9200 |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:1:subagent_001_5067fe1d:0 | 16384 | 0 | -16384 | 19440 | 0 | 9232 | 0 |
| 02bc0afb13f7a2d9efa86c28511261d85c0e:subagent:5:subagent_005_fb7f13d2:4 | 6144 | 0 | -6144 | 28560 | 0 | 112 | 1295856 |
| 02bc0afb13f7a2d9efa86c28511261d85c0e:subagent:5:subagent_005_fb7f13d2:1 | 0 | 4096 | 4096 | 22640 | 4096 | 1936 | 1089008 |
| 02bc0afb13f7a2d9efa86c28511261d85c0e:main:2 | 2304 | 0 | -2304 | 26656 | 0 | 2016 | 1391136 |
| 02bc0afb13f7a2d9efa86c28511261d85c0e:subagent:4:subagent_004_73285f26:4 | 14336 | 16576 | 2240 | 8192 | 18432 | 2048 | 1316224 |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:3:subagent_003_055eaec8:7 | 20480 | 18432 | -2048 | 8208 | 18432 | 2032 | 1406816 |
| 02bc0afb13f7a2d9efa86c28511261d85c0e:main:3 | 4352 | 4096 | -256 | 23888 | 4096 | 688 | 1402064 |

### priority@28672

First divergence 7498029bdea4c18e5572e1e616fa9dff6068:subagent:2:subagent_002_2ac2737a:0

Completion order flipped False, active request delta 0

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:2:subagent_002_2ac2737a:0 | 0 | 16384 | 16384 | 10240 | 16384 | 2048 | 9200 |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:1:subagent_001_5067fe1d:0 | 16384 | 0 | -16384 | 19440 | 0 | 9232 | 0 |
| 02bc0afb13f7a2d9efa86c28511261d85c0e:subagent:5:subagent_005_fb7f13d2:4 | 6144 | 0 | -6144 | 28320 | 0 | 352 | 1265824 |
| 02bc0afb13f7a2d9efa86c28511261d85c0e:subagent:5:subagent_005_fb7f13d2:1 | 0 | 4096 | 4096 | 23984 | 4096 | 592 | 1059440 |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:3:subagent_003_055eaec8:2 | 4096 | 0 | -4096 | 28464 | 0 | 208 | 1172720 |
| 02bc0afb13f7a2d9efa86c28511261d85c0e:subagent:4:subagent_004_73285f26:4 | 14336 | 16576 | 2240 | 9984 | 18432 | 256 | 1284160 |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:4:subagent_004_6319c8c9:1 | 2048 | 0 | -2048 | 27808 | 0 | 864 | 1096896 |
| 02bc0afb13f7a2d9efa86c28511261d85c0e:subagent:5:subagent_005_fb7f13d2:3 | 0 | 2048 | 2048 | 25312 | 2048 | 1312 | 1192592 |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:3:subagent_003_055eaec8:6 | 14336 | 16384 | 2048 | 11088 | 16384 | 1200 | 1371648 |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:3:subagent_003_055eaec8:7 | 14336 | 16384 | 2048 | 11088 | 16384 | 1200 | 1385952 |

### lru@45056

First divergence 7498029bdea4c18e5572e1e616fa9dff6068:subagent:2:subagent_002_2ac2737a:0

Completion order flipped False, active request delta 0

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 61c4d4d16f2ff84b31dc5970560c55d07dc7:subagent:4:subagent_004_af2d452e:2 | 0 | 17920 | 17920 | 6144 | 38464 | 416 | 371104 |
| 02bc0afb13f7a2d9efa86c28511261d85c0e:subagent:5:subagent_005_fb7f13d2:1 | 17792 | 0 | -17792 | 22640 | 20480 | 1936 | 937328 |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:3:subagent_003_055eaec8:5 | 5760 | 22848 | 17088 | 11504 | 32256 | 1296 | 1167088 |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:2:subagent_002_2ac2737a:2 | 16576 | 0 | -16576 | 23376 | 20352 | 1280 | 100848 |
| 02bc0afb13f7a2d9efa86c28511261d85c0e:subagent:2:subagent_002_5cfd1090:2 | 16576 | 0 | -16576 | 24496 | 18944 | 1584 | 120128 |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:1:subagent_001_5067fe1d:2 | 0 | 16576 | 16576 | 2384 | 41408 | 1248 | 144624 |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:2:subagent_002_2ac2737a:3 | 16576 | 0 | -16576 | 19488 | 24256 | 1264 | 243760 |
| 02bc0afb13f7a2d9efa86c28511261d85c0e:subagent:1:subagent_001_5b12db49:4 | 0 | 16576 | 16576 | 17936 | 25920 | 1168 | 439536 |
| 02bc0afb13f7a2d9efa86c28511261d85c0e:subagent:5:subagent_005_fb7f13d2:2 | 16576 | 0 | -16576 | 23696 | 20480 | 880 | 1004160 |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:2:subagent_002_2ac2737a:0 | 0 | 15232 | 15232 | 0 | 34624 | 10432 | 0 |

### slru@45056

First divergence 7498029bdea4c18e5572e1e616fa9dff6068:subagent:2:subagent_002_2ac2737a:0

Completion order flipped False, active request delta 0

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:2:subagent_002_2ac2737a:0 | 0 | 15232 | 15232 | 0 | 34624 | 10432 | 0 |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:1:subagent_001_5067fe1d:0 | 15232 | 0 | -15232 | 0 | 18240 | 26816 | 0 |
| 02bc0afb13f7a2d9efa86c28511261d85c0e:subagent:6:subagent_006_f45d4f13:2 | 16384 | 18752 | 2368 | 25984 | 18752 | 320 | 1151152 |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:3:subagent_003_055eaec8:5 | 18432 | 20480 | 2048 | 15072 | 29888 | 96 | 1132800 |
| 02bc0afb13f7a2d9efa86c28511261d85c0e:subagent:6:subagent_006_f45d4f13:1 | 16384 | 17728 | 1344 | 2016 | 41664 | 1376 | 1151152 |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:6:subagent_006_2bac5fcb:8 | 21760 | 23040 | 1280 | 208 | 43136 | 1696 | 1193136 |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:6:subagent_006_2bac5fcb:1 | 16640 | 17728 | 1088 | 25584 | 17728 | 1744 | 1168272 |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:5:subagent_005_5ad27e24:1 | 16640 | 17536 | 896 | 24688 | 19456 | 912 | 1168272 |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:6:subagent_006_2bac5fcb:2 | 18560 | 17728 | -832 | 23904 | 20864 | 288 | 1177424 |

### tlru@45056

First divergence 7498029bdea4c18e5572e1e616fa9dff6068:subagent:2:subagent_002_2ac2737a:0

Completion order flipped False, active request delta 0

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 02bc0afb13f7a2d9efa86c28511261d85c0e:subagent:2:subagent_002_5cfd1090:2 | 16576 | 0 | -16576 | 24496 | 18944 | 1584 | 120128 |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:2:subagent_002_2ac2737a:3 | 16576 | 0 | -16576 | 19488 | 24256 | 1264 | 246000 |
| 02bc0afb13f7a2d9efa86c28511261d85c0e:subagent:1:subagent_001_5b12db49:4 | 0 | 16576 | 16576 | 18432 | 25920 | 672 | 441280 |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:2:subagent_002_2ac2737a:0 | 0 | 15232 | 15232 | 0 | 34624 | 10432 | 0 |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:1:subagent_001_5067fe1d:0 | 15232 | 0 | -15232 | 0 | 18240 | 26816 | 0 |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:3:subagent_003_055eaec8:5 | 5760 | 20480 | 14720 | 13856 | 29888 | 1312 | 1158720 |
| 02bc0afb13f7a2d9efa86c28511261d85c0e:subagent:1:subagent_001_5b12db49:2 | 16576 | 2048 | -14528 | 25504 | 19072 | 464 | 165904 |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:1:subagent_001_5067fe1d:2 | 0 | 14336 | 14336 | 4608 | 39168 | 1264 | 144640 |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:2:subagent_002_2ac2737a:2 | 13184 | 0 | -13184 | 23376 | 20352 | 1280 | 100848 |
| 89629bb87e4c39185e192ade167a8ff4092b:subagent:4:subagent_004_af66fcc8:1 | 4096 | 16384 | 12288 | 21520 | 22528 | 1008 | 878976 |

### priority@45056

First divergence 7498029bdea4c18e5572e1e616fa9dff6068:subagent:2:subagent_002_2ac2737a:0

Completion order flipped False, active request delta 0

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:3:subagent_003_055eaec8:5 | 0 | 22848 | 22848 | 12560 | 31808 | 688 | 1176528 |
| 89629bb87e4c39185e192ade167a8ff4092b:subagent:3:subagent_003_e7a016b8:0 | 20672 | 0 | -20672 | 44000 | 0 | 1056 | 834352 |
| 02bc0afb13f7a2d9efa86c28511261d85c0e:subagent:5:subagent_005_fb7f13d2:2 | 17984 | 0 | -17984 | 23680 | 20480 | 896 | 1014416 |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:2:subagent_002_2ac2737a:2 | 16576 | 0 | -16576 | 23376 | 20352 | 1280 | 100848 |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:2:subagent_002_2ac2737a:3 | 16576 | 0 | -16576 | 19488 | 24256 | 1264 | 248048 |
| 02bc0afb13f7a2d9efa86c28511261d85c0e:subagent:2:subagent_002_5cfd1090:3 | 16576 | 0 | -16576 | 24304 | 19648 | 1072 | 267536 |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:2:subagent_002_2ac2737a:0 | 0 | 15232 | 15232 | 0 | 34624 | 10432 | 0 |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:1:subagent_001_5067fe1d:0 | 15232 | 0 | -15232 | 0 | 18240 | 26816 | 0 |
| 02bc0afb13f7a2d9efa86c28511261d85c0e:subagent:3:subagent_003_e7ee775f:6 | 2048 | 16576 | 14528 | 4096 | 38912 | 2048 | 636800 |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:4:subagent_004_6319c8c9:1 | 17472 | 3136 | -14336 | 41280 | 3136 | 640 | 967072 |

### lru@61440

First divergence 7498029bdea4c18e5572e1e616fa9dff6068:subagent:2:subagent_002_2ac2737a:0

Completion order flipped False, active request delta 0

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 02bc0afb13f7a2d9efa86c28511261d85c0e:subagent:2:subagent_002_5cfd1090:2 | 16576 | 0 | -16576 | 22864 | 38400 | 176 | 120720 |
| 02bc0afb13f7a2d9efa86c28511261d85c0e:subagent:1:subagent_001_5b12db49:2 | 0 | 16576 | 16576 | 4176 | 55488 | 1776 | 180000 |
| 02bc0afb13f7a2d9efa86c28511261d85c0e:subagent:1:subagent_001_5b12db49:3 | 0 | 16576 | 16576 | 24176 | 37056 | 208 | 288192 |
| 02bc0afb13f7a2d9efa86c28511261d85c0e:subagent:2:subagent_002_5cfd1090:4 | 16576 | 0 | -16576 | 42160 | 18944 | 336 | 377968 |
| 02bc0afb13f7a2d9efa86c28511261d85c0e:subagent:1:subagent_001_5b12db49:4 | 0 | 16576 | 16576 | 43072 | 16576 | 1792 | 420064 |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:2:subagent_002_2ac2737a:0 | 0 | 15232 | 15232 | 0 | 34624 | 26816 | 0 |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:1:subagent_001_5067fe1d:0 | 15232 | 0 | -15232 | 0 | 18240 | 43200 | 0 |
| 02bc0afb13f7a2d9efa86c28511261d85c0e:subagent:2:subagent_002_5cfd1090:3 | 14656 | 0 | -14656 | 40064 | 20992 | 384 | 248320 |
| 61c4d4d16f2ff84b31dc5970560c55d07dc7:subagent:4:subagent_004_af2d452e:1 | 4608 | 17920 | 13312 | 42112 | 18944 | 384 | 246272 |
| 61c4d4d16f2ff84b31dc5970560c55d07dc7:subagent:6:subagent_006_e136051a:1 | 17920 | 4608 | -13312 | 55760 | 4608 | 1072 | 232624 |

### slru@61440

First divergence 7498029bdea4c18e5572e1e616fa9dff6068:subagent:2:subagent_002_2ac2737a:0

Completion order flipped False, active request delta 0

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:2:subagent_002_2ac2737a:0 | 0 | 15232 | 15232 | 0 | 34624 | 26816 | 0 |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:1:subagent_001_5067fe1d:0 | 15232 | 0 | -15232 | 0 | 18240 | 43200 | 0 |
| 02bc0afb13f7a2d9efa86c28511261d85c0e:subagent:2:subagent_002_5cfd1090:3 | 0 | 9920 | 9920 | 28560 | 30912 | 1968 | 222640 |
| 02bc0afb13f7a2d9efa86c28511261d85c0e:subagent:2:subagent_002_5cfd1090:4 | 0 | 8192 | 8192 | 32624 | 27136 | 1680 | 348080 |
| 02bc0afb13f7a2d9efa86c28511261d85c0e:subagent:1:subagent_001_5b12db49:3 | 16576 | 9920 | -6656 | 30016 | 30400 | 1024 | 251824 |
| 7498029bdea4c18e5572e1e616fa9dff6068:main:5 | 6528 | 0 | -6528 | 18560 | 41152 | 1728 | 731136 |
| 61c4d4d16f2ff84b31dc5970560c55d07dc7:subagent:2:subagent_002_6c2dca75:1 | 4608 | 0 | -4608 | 54832 | 6144 | 464 | 161664 |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:3:subagent_003_055eaec8:2 | 10240 | 14848 | 4608 | 45952 | 14848 | 640 | 826608 |
| 89629bb87e4c39185e192ade167a8ff4092b:subagent:3:subagent_003_e7a016b8:0 | 16384 | 20672 | 4288 | 9776 | 51264 | 400 | 707584 |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:4:subagent_004_6319c8c9:1 | 14848 | 10816 | -4032 | 49552 | 10816 | 1072 | 805856 |

### tlru@61440

First divergence 7498029bdea4c18e5572e1e616fa9dff6068:subagent:2:subagent_002_2ac2737a:0

Completion order flipped False, active request delta 0

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:2:subagent_002_2ac2737a:0 | 0 | 15232 | 15232 | 0 | 34624 | 26816 | 0 |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:1:subagent_001_5067fe1d:0 | 15232 | 0 | -15232 | 0 | 18240 | 43200 | 0 |
| 02bc0afb13f7a2d9efa86c28511261d85c0e:subagent:2:subagent_002_5cfd1090:3 | 0 | 11136 | 11136 | 28032 | 32128 | 1280 | 236480 |
| 02bc0afb13f7a2d9efa86c28511261d85c0e:subagent:4:subagent_004_73285f26:0 | 0 | 9088 | 9088 | 49408 | 11456 | 560 | 770512 |
| 02bc0afb13f7a2d9efa86c28511261d85c0e:subagent:2:subagent_002_5cfd1090:4 | 0 | 7040 | 7040 | 33984 | 25984 | 1472 | 356192 |
| 61c4d4d16f2ff84b31dc5970560c55d07dc7:subagent:6:subagent_006_e136051a:4 | 0 | 5760 | 5760 | 53568 | 5760 | 2112 | 526832 |
| 61c4d4d16f2ff84b31dc5970560c55d07dc7:subagent:8:subagent_008_972a72fa:1 | 16384 | 21056 | 4672 | 17024 | 43456 | 960 | 853744 |
| 61c4d4d16f2ff84b31dc5970560c55d07dc7:subagent:7:subagent_007_24375cd2:1 | 21056 | 16384 | -4672 | 23456 | 37312 | 672 | 847312 |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:3:subagent_003_055eaec8:2 | 10240 | 14784 | 4544 | 45952 | 14784 | 704 | 866224 |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:3:subagent_003_055eaec8:5 | 18432 | 22848 | 4416 | 38320 | 22848 | 272 | 929424 |

### priority@61440

First divergence 7498029bdea4c18e5572e1e616fa9dff6068:subagent:2:subagent_002_2ac2737a:0

Completion order flipped False, active request delta 0

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:2:subagent_002_2ac2737a:0 | 0 | 15232 | 15232 | 0 | 34624 | 26816 | 0 |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:1:subagent_001_5067fe1d:0 | 15232 | 0 | -15232 | 0 | 18240 | 43200 | 0 |
| 02bc0afb13f7a2d9efa86c28511261d85c0e:subagent:2:subagent_002_5cfd1090:3 | 0 | 11136 | 11136 | 29008 | 32128 | 304 | 213488 |
| 61c4d4d16f2ff84b31dc5970560c55d07dc7:subagent:7:subagent_007_24375cd2:1 | 21056 | 12288 | -8768 | 27872 | 33344 | 224 | 818192 |
| 89629bb87e4c39185e192ade167a8ff4092b:subagent:3:subagent_003_e7a016b8:0 | 11968 | 20672 | 8704 | 9680 | 51584 | 176 | 707552 |
| 02bc0afb13f7a2d9efa86c28511261d85c0e:subagent:2:subagent_002_5cfd1090:4 | 0 | 8192 | 8192 | 33552 | 27136 | 752 | 332496 |
| 61c4d4d16f2ff84b31dc5970560c55d07dc7:subagent:8:subagent_008_972a72fa:1 | 14336 | 21056 | 6720 | 17088 | 43584 | 768 | 828976 |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:4:subagent_004_6319c8c9:1 | 17472 | 10816 | -6656 | 49552 | 10816 | 1072 | 808800 |
| 7498029bdea4c18e5572e1e616fa9dff6068:main:3 | 6528 | 0 | -6528 | 34256 | 25600 | 1584 | 642960 |
| 7498029bdea4c18e5572e1e616fa9dff6068:main:5 | 6528 | 0 | -6528 | 18704 | 41344 | 1392 | 730672 |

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
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:6:subagent_006_2bac5fcb:0 | 16192 | 16640 | 448 | 42480 | 35136 | 208 | 811696 |
| 61c4d4d16f2ff84b31dc5970560c55d07dc7:subagent:8:subagent_008_972a72fa:0 | 20480 | 20736 | 256 | 12832 | 64576 | 384 | 690960 |

### slru@77824

First divergence 7498029bdea4c18e5572e1e616fa9dff6068:subagent:2:subagent_002_2ac2737a:0

Completion order flipped False, active request delta 0

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:2:subagent_002_2ac2737a:0 | 0 | 15232 | 15232 | 0 | 34624 | 43200 | 0 |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:1:subagent_001_5067fe1d:0 | 15232 | 0 | -15232 | 0 | 18240 | 59584 | 0 |
| 02bc0afb13f7a2d9efa86c28511261d85c0e:subagent:4:subagent_004_73285f26:4 | 22784 | 20736 | -2048 | 49696 | 26112 | 2016 | 768096 |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:6:subagent_006_2bac5fcb:0 | 16192 | 16640 | 448 | 40896 | 35136 | 1792 | 796320 |
| 61c4d4d16f2ff84b31dc5970560c55d07dc7:subagent:8:subagent_008_972a72fa:0 | 20480 | 20736 | 256 | 12544 | 64576 | 672 | 666096 |
| 02bc0afb13f7a2d9efa86c28511261d85c0e:subagent:7:subagent_007_533c0636:2 | 18048 | 17792 | -256 | 35584 | 41984 | 256 | 817152 |
| 02bc0afb13f7a2d9efa86c28511261d85c0e:subagent:7:subagent_007_533c0636:3 | 18048 | 18176 | 128 | 57760 | 18176 | 1888 | 819200 |

### tlru@77824

First divergence 7498029bdea4c18e5572e1e616fa9dff6068:subagent:2:subagent_002_2ac2737a:0

Completion order flipped False, active request delta 0

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:2:subagent_002_2ac2737a:0 | 0 | 15232 | 15232 | 0 | 34624 | 43200 | 0 |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:1:subagent_001_5067fe1d:0 | 15232 | 0 | -15232 | 0 | 18240 | 59584 | 0 |
| 61c4d4d16f2ff84b31dc5970560c55d07dc7:subagent:4:subagent_004_af2d452e:1 | 4608 | 17920 | 13312 | 3712 | 72192 | 1920 | 167360 |
| 61c4d4d16f2ff84b31dc5970560c55d07dc7:subagent:6:subagent_006_e136051a:1 | 17920 | 4608 | -13312 | 20096 | 55808 | 1920 | 150976 |
| 02bc0afb13f7a2d9efa86c28511261d85c0e:main:3 | 4096 | 6528 | 2432 | 70224 | 6528 | 1072 | 801456 |
| 02bc0afb13f7a2d9efa86c28511261d85c0e:subagent:4:subagent_004_73285f26:4 | 22784 | 20736 | -2048 | 49696 | 26112 | 2016 | 788576 |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:6:subagent_006_2bac5fcb:0 | 16192 | 16640 | 448 | 42304 | 35136 | 384 | 815392 |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:3:subagent_003_055eaec8:2 | 14656 | 14336 | -320 | 18688 | 58176 | 944 | 730544 |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:3:subagent_003_055eaec8:4 | 18112 | 17792 | -320 | 29184 | 48256 | 384 | 755840 |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:3:subagent_003_055eaec8:5 | 18112 | 17792 | -320 | 24832 | 51456 | 1536 | 779072 |

### priority@77824

First divergence 7498029bdea4c18e5572e1e616fa9dff6068:subagent:2:subagent_002_2ac2737a:0

Completion order flipped False, active request delta 0

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:2:subagent_002_2ac2737a:0 | 0 | 15232 | 15232 | 0 | 34624 | 43200 | 0 |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:1:subagent_001_5067fe1d:0 | 15232 | 0 | -15232 | 0 | 18240 | 59584 | 0 |
| 61c4d4d16f2ff84b31dc5970560c55d07dc7:subagent:4:subagent_004_af2d452e:1 | 5824 | 17920 | 12096 | 5056 | 71552 | 1216 | 159232 |
| 61c4d4d16f2ff84b31dc5970560c55d07dc7:subagent:6:subagent_006_e136051a:1 | 17920 | 5824 | -12096 | 20160 | 57216 | 448 | 144128 |
| 02bc0afb13f7a2d9efa86c28511261d85c0e:main:3 | 2048 | 6528 | 4480 | 69408 | 6528 | 1888 | 796448 |
| 02bc0afb13f7a2d9efa86c28511261d85c0e:subagent:4:subagent_004_73285f26:0 | 2048 | 0 | -2048 | 51536 | 25600 | 672 | 710240 |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:6:subagent_006_2bac5fcb:0 | 16192 | 16640 | 448 | 40912 | 35136 | 1776 | 810960 |
| 61c4d4d16f2ff84b31dc5970560c55d07dc7:subagent:8:subagent_008_972a72fa:0 | 20480 | 20736 | 256 | 11456 | 64576 | 1760 | 672880 |
| 02bc0afb13f7a2d9efa86c28511261d85c0e:subagent:5:subagent_005_fb7f13d2:0 | 16192 | 16384 | 192 | 35136 | 41984 | 688 | 726640 |

### lru@94208

First divergence 7498029bdea4c18e5572e1e616fa9dff6068:subagent:2:subagent_002_2ac2737a:0

Completion order flipped False, active request delta 0

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:2:subagent_002_2ac2737a:0 | 0 | 15232 | 15232 | 0 | 34624 | 59584 | 0 |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:1:subagent_001_5067fe1d:0 | 15232 | 0 | -15232 | 0 | 18240 | 75968 | 0 |
| 7498029bdea4c18e5572e1e616fa9dff6068:main:2 | 6528 | 0 | -6528 | 37392 | 55552 | 1264 | 446896 |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:2:subagent_002_2ac2737a:3 | 0 | 4480 | 4480 | 89152 | 4480 | 576 | 129328 |
| 89629bb87e4c39185e192ade167a8ff4092b:subagent:1:subagent_001_64e09603:4 | 14336 | 10240 | -4096 | 21856 | 71360 | 992 | 349600 |
| 61c4d4d16f2ff84b31dc5970560c55d07dc7:subagent:6:subagent_006_e136051a:1 | 8448 | 4608 | -3840 | 70320 | 23424 | 464 | 143552 |
| 5df1df5ca50cef4a3c01d7b3e281e2c852f1:main:5 | 2880 | 0 | -2880 | 86224 | 6144 | 1840 | 372560 |
| 02bc0afb13f7a2d9efa86c28511261d85c0e:subagent:2:subagent_002_5cfd1090:4 | 19200 | 16576 | -2624 | 6480 | 86720 | 1008 | 237056 |
| 02bc0afb13f7a2d9efa86c28511261d85c0e:subagent:3:subagent_003_e7ee775f:6 | 16576 | 18688 | 2112 | 51696 | 41216 | 1296 | 432592 |
| 61c4d4d16f2ff84b31dc5970560c55d07dc7:subagent:7:subagent_007_24375cd2:0 | 2048 | 0 | -2048 | 42032 | 50816 | 1360 | 485136 |

### slru@94208

First divergence 7498029bdea4c18e5572e1e616fa9dff6068:subagent:2:subagent_002_2ac2737a:0

Completion order flipped False, active request delta 0

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:2:subagent_002_2ac2737a:0 | 0 | 15232 | 15232 | 0 | 34624 | 59584 | 0 |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:1:subagent_001_5067fe1d:0 | 15232 | 0 | -15232 | 0 | 18240 | 75968 | 0 |
| 61c4d4d16f2ff84b31dc5970560c55d07dc7:subagent:6:subagent_006_e136051a:2 | 10752 | 14528 | 3776 | 13248 | 80256 | 704 | 208336 |
| 20c87b0b00ac5895cc4528c971b71cce3960:main:7 | 9664 | 7616 | -2048 | 21824 | 71488 | 896 | 428032 |
| 02bc0afb13f7a2d9efa86c28511261d85c0e:subagent:7:subagent_007_533c0636:4 | 18048 | 20096 | 2048 | 73120 | 20096 | 992 | 656080 |
| 02bc0afb13f7a2d9efa86c28511261d85c0e:subagent:7:subagent_007_533c0636:1 | 16192 | 17792 | 1600 | 53024 | 40832 | 352 | 651632 |
| 02bc0afb13f7a2d9efa86c28511261d85c0e:subagent:6:subagent_006_f45d4f13:3 | 18752 | 20032 | 1280 | 52176 | 40960 | 1008 | 637472 |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:5:subagent_005_5ad27e24:1 | 16640 | 17536 | 896 | 54112 | 39488 | 592 | 635520 |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:6:subagent_006_2bac5fcb:2 | 17728 | 18560 | 832 | 50144 | 43328 | 720 | 639536 |
| 61c4d4d16f2ff84b31dc5970560c55d07dc7:subagent:6:subagent_006_e136051a:5 | 6656 | 6336 | -320 | 86688 | 6336 | 1184 | 387360 |

### tlru@94208

First divergence 7498029bdea4c18e5572e1e616fa9dff6068:subagent:2:subagent_002_2ac2737a:0

Completion order flipped False, active request delta 0

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:2:subagent_002_2ac2737a:0 | 0 | 15232 | 15232 | 0 | 34624 | 59584 | 0 |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:1:subagent_001_5067fe1d:0 | 15232 | 0 | -15232 | 0 | 18240 | 75968 | 0 |
| 61c4d4d16f2ff84b31dc5970560c55d07dc7:subagent:6:subagent_006_e136051a:2 | 4608 | 14016 | 9408 | 12992 | 79680 | 1536 | 228304 |
| 7498029bdea4c18e5572e1e616fa9dff6068:main:5 | 4288 | 6528 | 2240 | 44032 | 49600 | 576 | 463488 |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:3:subagent_003_055eaec8:1 | 15360 | 17600 | 2240 | 41776 | 52032 | 400 | 540304 |
| 5df1df5ca50cef4a3c01d7b3e281e2c852f1:main:4 | 3776 | 1728 | -2048 | 29248 | 63488 | 1472 | 294160 |
| 20c87b0b00ac5895cc4528c971b71cce3960:main:6 | 10816 | 8768 | -2048 | 18176 | 74496 | 1536 | 371040 |
| 02bc0afb13f7a2d9efa86c28511261d85c0e:subagent:4:subagent_004_73285f26:0 | 2048 | 4096 | 2048 | 37680 | 56128 | 400 | 540304 |
| 61c4d4d16f2ff84b31dc5970560c55d07dc7:subagent:6:subagent_006_e136051a:5 | 7104 | 5824 | -1280 | 86688 | 5824 | 1696 | 383392 |
| 7498029bdea4c18e5572e1e616fa9dff6068:main:3 | 4288 | 3008 | -1280 | 66624 | 26880 | 672 | 450080 |

### priority@94208

First divergence 7498029bdea4c18e5572e1e616fa9dff6068:subagent:2:subagent_002_2ac2737a:0

Completion order flipped False, active request delta 0

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:2:subagent_002_2ac2737a:0 | 0 | 15232 | 15232 | 0 | 34624 | 59584 | 0 |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:1:subagent_001_5067fe1d:0 | 15232 | 0 | -15232 | 0 | 18240 | 75968 | 0 |
| 61c4d4d16f2ff84b31dc5970560c55d07dc7:subagent:8:subagent_008_972a72fa:1 | 8896 | 16960 | 8064 | 58112 | 35392 | 704 | 506272 |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:2:subagent_002_2ac2737a:3 | 896 | 2944 | 2048 | 89984 | 2944 | 1280 | 114160 |
| 7498029bdea4c18e5572e1e616fa9dff6068:subagent:3:subagent_003_055eaec8:6 | 19712 | 21760 | 2048 | 62784 | 30784 | 640 | 616224 |
| 7498029bdea4c18e5572e1e616fa9dff6068:main:7 | 2048 | 0 | -2048 | 71808 | 20928 | 1472 | 668848 |
| 02bc0afb13f7a2d9efa86c28511261d85c0e:subagent:3:subagent_003_e7ee775f:9 | 19328 | 20800 | 1472 | 51616 | 42560 | 32 | 468576 |
| 02bc0afb13f7a2d9efa86c28511261d85c0e:subagent:2:subagent_002_5cfd1090:3 | 18688 | 17408 | -1280 | 35136 | 57728 | 1344 | 146992 |
| 02bc0afb13f7a2d9efa86c28511261d85c0e:subagent:1:subagent_001_5b12db49:3 | 17856 | 16576 | -1280 | 56096 | 37056 | 1056 | 176880 |
| 5df1df5ca50cef4a3c01d7b3e281e2c852f1:main:4 | 5120 | 5888 | 768 | 26432 | 67008 | 768 | 278864 |
