# KV cache evaluation

MAE 2.6995 pp, MaxAE 5.6593 pp

Gate False, excellence False, stretch (0.3 pp) False

## Evaluation matrix

| Policy | KV slots | Server | Simulator | Error (pp) | Absolute (pp) | Server requests | Failed | Sim requests | Failed | Repeat SD (pp) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| lru | 28672 | 33.34% | 32.64% | -0.6974 | 0.6974 | 59 | 0 | 59 | 0 | N/A |
| slru | 28672 | 34.63% | 33.57% | -1.0607 | 1.0607 | 59 | 0 | 59 | 0 | N/A |
| tlru | 28672 | 33.57% | 32.64% | -0.9299 | 0.9299 | 59 | 0 | 59 | 0 | N/A |
| priority | 28672 | 34.76% | 34.27% | -0.4940 | 0.4940 | 59 | 0 | 59 | 0 | N/A |
| lru | 45056 | 45.47% | 39.81% | -5.6593 | 5.6593 | 59 | 0 | 59 | 0 | 3.0748 |
| slru | 45056 | 44.35% | 39.35% | -5.0054 | 5.0054 | 59 | 0 | 59 | 0 | 0.8179 |
| tlru | 45056 | 43.06% | 39.40% | -3.6615 | 3.6615 | 59 | 0 | 59 | 0 | N/A |
| priority | 45056 | 38.15% | 43.25% | 5.0999 | 5.0999 | 59 | 0 | 59 | 0 | N/A |
| lru | 65536 | 60.17% | 62.68% | 2.5136 | 2.5136 | 59 | 0 | 59 | 0 | N/A |
| slru | 65536 | 61.97% | 63.90% | 1.9324 | 1.9324 | 59 | 0 | 59 | 0 | N/A |
| tlru | 65536 | 60.48% | 62.72% | 2.2448 | 2.2448 | 59 | 0 | 59 | 0 | N/A |
| priority | 65536 | 59.50% | 62.59% | 3.0948 | 3.0948 | 59 | 0 | 59 | 0 | N/A |

| Policy | MAE (pp) |
| --- | --- |
| lru | 2.9568 |
| slru | 2.6662 |
| tlru | 2.2787 |
| priority | 2.8962 |

| KV slots | MAE (pp) |
| --- | --- |
| 28672 | 0.7955 |
| 45056 | 4.8565 |
| 65536 | 2.4464 |

## Capacity plan

| KV slots | Server best | Hit rate | Sim best | Hit rate | Spearman | Kendall |
| --- | --- | --- | --- | --- | --- | --- |
| 28672 | priority | 34.76% | priority | 34.27% | 0.9487 | 0.9129 |
| 45056 | lru | 45.47% | priority | 43.25% | -0.4000 | -0.3333 |
| 65536 | slru | 61.97% | slru | 63.90% | 1.0000 | 1.0000 |

| Target | Server minimum | Policy | Sim minimum | Policy |
| --- | --- | --- | --- | --- |
| 50.00% | 65536 | slru | 65536 | slru |
| 70.00% | N/A | N/A | N/A | N/A |
| 85.00% | N/A | N/A | N/A | N/A |

## Repeat statistics

```json
{
  "lru@45056": {
    "runs": 3,
    "hit_rates_pct": [
      45.4704,
      39.3462,
      42.8914
    ],
    "mean_pct": 42.5693,
    "std_pp": 3.0748,
    "range_pp": 6.1242
  },
  "slru@45056": {
    "runs": 3,
    "hit_rates_pct": [
      44.3516,
      44.3516,
      42.935
    ],
    "mean_pct": 43.8794,
    "std_pp": 0.8179,
    "range_pp": 1.4166
  }
}
```

## Ablations

```json
[
  {
    "tier": "1_naive_serial_page_lru",
    "mae_pp": 29.8928,
    "max_abs_error_pp": 41.373,
    "passes_gate": false,
    "passes_excellence": false
  },
  {
    "tier": "2_uncalibrated_linear_closed_loop_hisim",
    "mae_pp": 2.375,
    "max_abs_error_pp": 5.376,
    "passes_gate": false,
    "passes_excellence": false
  },
  {
    "tier": "3_calibrated_calibrated_ml_closed_loop_hisim",
    "mae_pp": 2.6995,
    "max_abs_error_pp": 5.6593,
    "passes_gate": false,
    "passes_excellence": false,
    "passes_stretch_0_3pp": false
  }
]
```

## Divergences

### lru@28672

First divergence 748b75ff61b2e460c3a0da7db15be271afa0:subagent:1:subagent_001_1e35a06d:1 | Request-level abs diff 1.8888 pp (net -0.6974 pp, cancellation gap 1.1914 pp, divergent 5/59)

Completion order flipped False, active request delta 1

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| e4651429d2af8cb77124d4315de492809f70:subagent:3:subagent_003_2f542886:1 | 17472 | 8192 | -9280 | 19504 | 8192 | 976 | 545008 |
| e4651429d2af8cb77124d4315de492809f70:subagent:1:subagent_001_d9fc8945:3 | 15488 | 20288 | 4800 | 7744 | 20288 | 640 | 108432 |
| 748b75ff61b2e460c3a0da7db15be271afa0:subagent:1:subagent_001_1e35a06d:1 | 6144 | 4096 | -2048 | 23472 | 4096 | 1104 | 50736 |
| e4651429d2af8cb77124d4315de492809f70:subagent:3:subagent_003_2f542886:0 | 15936 | 16384 | 448 | 10240 | 16384 | 2048 | 524688 |
| 748b75ff61b2e460c3a0da7db15be271afa0:main:4 | 64 | 0 | -64 | 10240 | 16384 | 2048 | 554272 |

### slru@28672

First divergence 748b75ff61b2e460c3a0da7db15be271afa0:subagent:1:subagent_001_1e35a06d:1 | Request-level abs diff 3.6469 pp (net -1.0607 pp, cancellation gap 2.5863 pp, divergent 9/59)

Completion order flipped False, active request delta 1

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| e4651429d2af8cb77124d4315de492809f70:subagent:3:subagent_003_2f542886:1 | 17472 | 8192 | -9280 | 19504 | 8192 | 976 | 536816 |
| e4651429d2af8cb77124d4315de492809f70:subagent:1:subagent_001_d9fc8945:3 | 11392 | 20288 | 8896 | 7744 | 20288 | 640 | 108432 |
| 748b75ff61b2e460c3a0da7db15be271afa0:subagent:3:subagent_003_ce3b4898:2 | 4096 | 0 | -4096 | 27216 | 0 | 1456 | 298432 |
| e4651429d2af8cb77124d4315de492809f70:subagent:1:subagent_001_d9fc8945:4 | 3200 | 0 | -3200 | 27856 | 0 | 816 | 176960 |
| 748b75ff61b2e460c3a0da7db15be271afa0:subagent:1:subagent_001_1e35a06d:1 | 6144 | 4096 | -2048 | 23472 | 4096 | 1104 | 50736 |
| 748b75ff61b2e460c3a0da7db15be271afa0:subagent:4:subagent_004_7e1136bc:3 | 4096 | 2048 | -2048 | 25936 | 2048 | 688 | 387312 |
| 61e3eb63c3a5bb497d6857c036d11e1d225d:subagent:2:subagent_002_f0036ffc:3 | 0 | 2048 | 2048 | 26192 | 2048 | 432 | 433168 |
| e4651429d2af8cb77124d4315de492809f70:subagent:3:subagent_003_2f542886:0 | 15936 | 16384 | 448 | 10240 | 16384 | 2048 | 516496 |
| 748b75ff61b2e460c3a0da7db15be271afa0:main:4 | 64 | 0 | -64 | 10240 | 16384 | 2048 | 546080 |

### tlru@28672

First divergence 748b75ff61b2e460c3a0da7db15be271afa0:subagent:1:subagent_001_1e35a06d:1 | Request-level abs diff 2.1213 pp (net -0.9299 pp, cancellation gap 1.1914 pp, divergent 6/59)

Completion order flipped False, active request delta 1

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| e4651429d2af8cb77124d4315de492809f70:subagent:3:subagent_003_2f542886:1 | 17472 | 8192 | -9280 | 19504 | 8192 | 976 | 545008 |
| e4651429d2af8cb77124d4315de492809f70:subagent:1:subagent_001_d9fc8945:3 | 15488 | 20288 | 4800 | 7744 | 20288 | 640 | 108432 |
| 748b75ff61b2e460c3a0da7db15be271afa0:subagent:1:subagent_001_1e35a06d:1 | 6144 | 4096 | -2048 | 23472 | 4096 | 1104 | 50736 |
| e4651429d2af8cb77124d4315de492809f70:subagent:1:subagent_001_d9fc8945:2 | 2048 | 0 | -2048 | 27792 | 0 | 880 | 84736 |
| e4651429d2af8cb77124d4315de492809f70:subagent:3:subagent_003_2f542886:0 | 15936 | 16384 | 448 | 10240 | 16384 | 2048 | 524688 |
| 748b75ff61b2e460c3a0da7db15be271afa0:main:4 | 64 | 0 | -64 | 10240 | 16384 | 2048 | 554272 |

### priority@28672

First divergence 748b75ff61b2e460c3a0da7db15be271afa0:subagent:1:subagent_001_1e35a06d:1 | Request-level abs diff 4.0102 pp (net -0.4940 pp, cancellation gap 3.5162 pp, divergent 10/59)

Completion order flipped False, active request delta 1

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| e4651429d2af8cb77124d4315de492809f70:subagent:3:subagent_003_2f542886:1 | 17472 | 8192 | -9280 | 19504 | 8192 | 976 | 530672 |
| 748b75ff61b2e460c3a0da7db15be271afa0:subagent:3:subagent_003_ce3b4898:1 | 0 | 6144 | 6144 | 20944 | 6144 | 1584 | 202768 |
| e4651429d2af8cb77124d4315de492809f70:subagent:1:subagent_001_d9fc8945:3 | 15488 | 20288 | 4800 | 7744 | 20288 | 640 | 108432 |
| 748b75ff61b2e460c3a0da7db15be271afa0:subagent:3:subagent_003_ce3b4898:2 | 0 | 4096 | 4096 | 23120 | 4096 | 1456 | 296384 |
| e4651429d2af8cb77124d4315de492809f70:subagent:1:subagent_001_d9fc8945:4 | 3200 | 0 | -3200 | 27856 | 0 | 816 | 181056 |
| e4651429d2af8cb77124d4315de492809f70:subagent:1:subagent_001_d9fc8945:5 | 3200 | 0 | -3200 | 26720 | 0 | 1952 | 275808 |
| 748b75ff61b2e460c3a0da7db15be271afa0:subagent:1:subagent_001_1e35a06d:1 | 6144 | 4096 | -2048 | 23472 | 4096 | 1104 | 50736 |
| e4651429d2af8cb77124d4315de492809f70:subagent:1:subagent_001_d9fc8945:2 | 2048 | 0 | -2048 | 27216 | 0 | 1456 | 85312 |
| e4651429d2af8cb77124d4315de492809f70:subagent:3:subagent_003_2f542886:0 | 15936 | 16384 | 448 | 10240 | 16384 | 2048 | 510352 |
| 748b75ff61b2e460c3a0da7db15be271afa0:main:4 | 64 | 0 | -64 | 10240 | 16384 | 2048 | 539936 |

### lru@45056

First divergence 748b75ff61b2e460c3a0da7db15be271afa0:subagent:1:subagent_001_1e35a06d:1 | Request-level abs diff 24.7657 pp (net -5.6593 pp, cancellation gap 19.1064 pp, divergent 22/59)

Completion order flipped False, active request delta 0

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 748b75ff61b2e460c3a0da7db15be271afa0:subagent:4:subagent_004_7e1136bc:3 | 22336 | 0 | -22336 | 43424 | 0 | 1632 | 323168 |
| 61e3eb63c3a5bb497d6857c036d11e1d225d:subagent:2:subagent_002_f0036ffc:1 | 0 | 19264 | 19264 | 23952 | 20480 | 624 | 202112 |
| 61e3eb63c3a5bb497d6857c036d11e1d225d:subagent:1:subagent_001_05f44560:1 | 19264 | 0 | -19264 | 44128 | 0 | 928 | 181936 |
| 61e3eb63c3a5bb497d6857c036d11e1d225d:subagent:2:subagent_002_f0036ffc:3 | 19264 | 0 | -19264 | 43808 | 0 | 1248 | 346800 |
| 0470d446a4514dfe0c6ad0be92853bd13287:subagent:1:subagent_001_28e3add7:2 | 16384 | 0 | -16384 | 44768 | 0 | 288 | 374224 |
| 748b75ff61b2e460c3a0da7db15be271afa0:subagent:3:subagent_003_ce3b4898:2 | 0 | 15936 | 15936 | 27216 | 15936 | 1904 | 228656 |
| 748b75ff61b2e460c3a0da7db15be271afa0:subagent:4:subagent_004_7e1136bc:0 | 2048 | 15936 | 13888 | 27872 | 15936 | 1248 | 83344 |
| e4651429d2af8cb77124d4315de492809f70:subagent:1:subagent_001_d9fc8945:4 | 12288 | 0 | -12288 | 22480 | 22528 | 48 | 149568 |
| e4651429d2af8cb77124d4315de492809f70:subagent:1:subagent_001_d9fc8945:2 | 12288 | 2048 | -10240 | 41024 | 2048 | 1984 | 44880 |
| 748b75ff61b2e460c3a0da7db15be271afa0:subagent:3:subagent_003_ce3b4898:0 | 15936 | 6144 | -9792 | 18016 | 26880 | 160 | 65392 |

### slru@45056

First divergence 748b75ff61b2e460c3a0da7db15be271afa0:subagent:1:subagent_001_1e35a06d:1 | Request-level abs diff 20.2034 pp (net -5.0054 pp, cancellation gap 15.1980 pp, divergent 21/59)

Completion order flipped False, active request delta 0

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 748b75ff61b2e460c3a0da7db15be271afa0:subagent:4:subagent_004_7e1136bc:3 | 22336 | 0 | -22336 | 43424 | 0 | 1632 | 339552 |
| 61e3eb63c3a5bb497d6857c036d11e1d225d:subagent:2:subagent_002_f0036ffc:1 | 0 | 19264 | 19264 | 23952 | 20480 | 624 | 192768 |
| 61e3eb63c3a5bb497d6857c036d11e1d225d:subagent:1:subagent_001_05f44560:1 | 19264 | 0 | -19264 | 44128 | 0 | 928 | 172592 |
| 748b75ff61b2e460c3a0da7db15be271afa0:subagent:4:subagent_004_7e1136bc:2 | 22080 | 4096 | -17984 | 19264 | 24576 | 1216 | 261328 |
| e4651429d2af8cb77124d4315de492809f70:subagent:1:subagent_001_d9fc8945:4 | 12288 | 0 | -12288 | 21264 | 22528 | 1264 | 141440 |
| 61e3eb63c3a5bb497d6857c036d11e1d225d:subagent:2:subagent_002_f0036ffc:2 | 9664 | 0 | -9664 | 44128 | 0 | 928 | 283232 |
| 61e3eb63c3a5bb497d6857c036d11e1d225d:subagent:1:subagent_001_05f44560:2 | 9664 | 19264 | 9600 | 24464 | 20480 | 112 | 302896 |
| 0470d446a4514dfe0c6ad0be92853bd13287:subagent:1:subagent_001_28e3add7:2 | 8192 | 0 | -8192 | 44768 | 0 | 288 | 378320 |
| 748b75ff61b2e460c3a0da7db15be271afa0:subagent:4:subagent_004_7e1136bc:0 | 8192 | 15936 | 7744 | 27872 | 15936 | 1248 | 74000 |
| 61e3eb63c3a5bb497d6857c036d11e1d225d:subagent:1:subagent_001_05f44560:3 | 11712 | 19264 | 7552 | 20480 | 22528 | 2048 | 374224 |

### tlru@45056

First divergence e4651429d2af8cb77124d4315de492809f70:subagent:1:subagent_001_d9fc8945:2 | Request-level abs diff 20.9081 pp (net -3.6615 pp, cancellation gap 17.2466 pp, divergent 18/59)

Completion order flipped False, active request delta 0

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 748b75ff61b2e460c3a0da7db15be271afa0:subagent:5:subagent_005_931fa04b:2 | 0 | 22336 | 22336 | 22304 | 22336 | 416 | 267856 |
| 61e3eb63c3a5bb497d6857c036d11e1d225d:subagent:2:subagent_002_f0036ffc:1 | 0 | 19264 | 19264 | 22720 | 20480 | 1856 | 195152 |
| 61e3eb63c3a5bb497d6857c036d11e1d225d:subagent:1:subagent_001_05f44560:1 | 17856 | 0 | -17856 | 44576 | 0 | 480 | 173296 |
| 61e3eb63c3a5bb497d6857c036d11e1d225d:subagent:2:subagent_002_f0036ffc:2 | 17856 | 0 | -17856 | 44128 | 0 | 928 | 270496 |
| 61e3eb63c3a5bb497d6857c036d11e1d225d:subagent:2:subagent_002_f0036ffc:3 | 17856 | 0 | -17856 | 43408 | 0 | 1648 | 350848 |
| 748b75ff61b2e460c3a0da7db15be271afa0:subagent:4:subagent_004_7e1136bc:1 | 0 | 15936 | 15936 | 28960 | 15936 | 160 | 163856 |
| 748b75ff61b2e460c3a0da7db15be271afa0:subagent:3:subagent_003_ce3b4898:1 | 18432 | 4096 | -14336 | 40304 | 4096 | 656 | 123552 |
| e4651429d2af8cb77124d4315de492809f70:subagent:1:subagent_001_d9fc8945:4 | 12288 | 0 | -12288 | 21824 | 22528 | 704 | 142032 |
| 748b75ff61b2e460c3a0da7db15be271afa0:subagent:3:subagent_003_ce3b4898:2 | 15936 | 4096 | -11840 | 39504 | 4096 | 1456 | 220016 |
| e4651429d2af8cb77124d4315de492809f70:subagent:1:subagent_001_d9fc8945:2 | 14336 | 6144 | -8192 | 38320 | 6144 | 592 | 45536 |

### priority@45056

First divergence e4651429d2af8cb77124d4315de492809f70:subagent:1:subagent_001_d9fc8945:2 | Request-level abs diff 19.9637 pp (net +5.0999 pp, cancellation gap 14.8638 pp, divergent 17/59)

Completion order flipped False, active request delta 0

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 748b75ff61b2e460c3a0da7db15be271afa0:subagent:5:subagent_005_931fa04b:2 | 0 | 22336 | 22336 | 22304 | 22336 | 416 | 258512 |
| 61e3eb63c3a5bb497d6857c036d11e1d225d:subagent:2:subagent_002_f0036ffc:1 | 0 | 19264 | 19264 | 23936 | 20480 | 640 | 200528 |
| 61e3eb63c3a5bb497d6857c036d11e1d225d:subagent:1:subagent_001_05f44560:1 | 19264 | 0 | -19264 | 44128 | 0 | 928 | 180336 |
| 61e3eb63c3a5bb497d6857c036d11e1d225d:subagent:1:subagent_001_05f44560:2 | 0 | 19264 | 19264 | 24448 | 20480 | 128 | 280832 |
| 61e3eb63c3a5bb497d6857c036d11e1d225d:subagent:1:subagent_001_05f44560:3 | 0 | 19264 | 19264 | 20480 | 22528 | 2048 | 352144 |
| 748b75ff61b2e460c3a0da7db15be271afa0:subagent:4:subagent_004_7e1136bc:1 | 2048 | 15936 | 13888 | 28960 | 15936 | 160 | 170448 |
| e4651429d2af8cb77124d4315de492809f70:subagent:1:subagent_001_d9fc8945:4 | 12288 | 0 | -12288 | 21952 | 22528 | 576 | 148496 |
| 748b75ff61b2e460c3a0da7db15be271afa0:subagent:6:subagent_006_6ba1c2bb:0 | 0 | 12288 | 12288 | 32112 | 12928 | 0 | 388720 |
| 748b75ff61b2e460c3a0da7db15be271afa0:subagent:3:subagent_003_ce3b4898:1 | 15936 | 4096 | -11840 | 40304 | 4096 | 656 | 130144 |
| 61e3eb63c3a5bb497d6857c036d11e1d225d:subagent:2:subagent_002_f0036ffc:3 | 10240 | 0 | -10240 | 43792 | 0 | 1264 | 328832 |

### lru@65536

First divergence 748b75ff61b2e460c3a0da7db15be271afa0:subagent:6:subagent_006_6ba1c2bb:0 | Request-level abs diff 3.0222 pp (net +2.5136 pp, cancellation gap 0.5085 pp, divergent 4/59)

Completion order flipped False, active request delta -2

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0470d446a4514dfe0c6ad0be92853bd13287:subagent:1:subagent_001_28e3add7:2 | 0 | 23616 | 23616 | 16880 | 47872 | 784 | 189200 |
| 748b75ff61b2e460c3a0da7db15be271afa0:subagent:6:subagent_006_6ba1c2bb:0 | 5824 | 3776 | -2048 | 61520 | 3776 | 240 | 189200 |
| 0470d446a4514dfe0c6ad0be92853bd13287:subagent:7:subagent_007_c36dc180:0 | 16896 | 17664 | 768 | 28800 | 36544 | 176 | 253744 |
| e4651429d2af8cb77124d4315de492809f70:subagent:3:subagent_003_2f542886:0 | 16640 | 16448 | -192 | 18368 | 46784 | 384 | 232352 |

### slru@65536

First divergence 61e3eb63c3a5bb497d6857c036d11e1d225d:subagent:1:subagent_001_05f44560:3 | Request-level abs diff 1.9906 pp (net +1.9324 pp, cancellation gap 0.0581 pp, divergent 5/59)

Completion order flipped False, active request delta -2

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0470d446a4514dfe0c6ad0be92853bd13287:subagent:1:subagent_001_28e3add7:2 | 10176 | 23616 | 13440 | 17472 | 47872 | 192 | 179840 |
| 61e3eb63c3a5bb497d6857c036d11e1d225d:subagent:1:subagent_001_05f44560:3 | 19264 | 22336 | 3072 | 41552 | 22336 | 1648 | 179376 |
| 0470d446a4514dfe0c6ad0be92853bd13287:subagent:7:subagent_007_c36dc180:0 | 16896 | 17664 | 768 | 28160 | 36544 | 816 | 243568 |
| e4651429d2af8cb77124d4315de492809f70:subagent:3:subagent_003_2f542886:0 | 16640 | 16448 | -192 | 18368 | 46784 | 384 | 221536 |
| 748b75ff61b2e460c3a0da7db15be271afa0:main:4 | 64 | 0 | -64 | 59200 | 6144 | 192 | 250160 |

### tlru@65536

First divergence 61e3eb63c3a5bb497d6857c036d11e1d225d:subagent:1:subagent_001_05f44560:3 | Request-level abs diff 2.2884 pp (net +2.2448 pp, cancellation gap 0.0436 pp, divergent 4/59)

Completion order flipped False, active request delta -2

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0470d446a4514dfe0c6ad0be92853bd13287:subagent:1:subagent_001_28e3add7:2 | 8128 | 23616 | 15488 | 17472 | 47872 | 192 | 190208 |
| 61e3eb63c3a5bb497d6857c036d11e1d225d:subagent:1:subagent_001_05f44560:3 | 18624 | 22336 | 3712 | 41552 | 22336 | 1648 | 189744 |
| 0470d446a4514dfe0c6ad0be92853bd13287:subagent:7:subagent_007_c36dc180:0 | 16896 | 17664 | 768 | 27328 | 36544 | 1648 | 254768 |
| e4651429d2af8cb77124d4315de492809f70:subagent:3:subagent_003_2f542886:0 | 16640 | 16448 | -192 | 18368 | 46784 | 384 | 231904 |

### priority@65536

First divergence 61e3eb63c3a5bb497d6857c036d11e1d225d:subagent:1:subagent_001_05f44560:3 | Request-level abs diff 3.1384 pp (net +3.0948 pp, cancellation gap 0.0436 pp, divergent 4/59)

Completion order flipped False, active request delta -2

| Turn | Server cached | Sim cached | Delta | Evictable | Protected | Free | Evicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0470d446a4514dfe0c6ad0be92853bd13287:subagent:1:subagent_001_28e3add7:2 | 0 | 23616 | 23616 | 17456 | 47872 | 208 | 191376 |
| 61e3eb63c3a5bb497d6857c036d11e1d225d:subagent:1:subagent_001_05f44560:3 | 19264 | 22336 | 3072 | 41552 | 22336 | 1648 | 190896 |
| 0470d446a4514dfe0c6ad0be92853bd13287:subagent:7:subagent_007_c36dc180:0 | 16896 | 17664 | 768 | 27136 | 36544 | 1840 | 256112 |
| e4651429d2af8cb77124d4315de492809f70:subagent:3:subagent_003_2f542886:0 | 16640 | 16448 | -192 | 18368 | 46784 | 384 | 233056 |
