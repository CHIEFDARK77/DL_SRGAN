## (a) lap_ratio, geometric mean [95% CI]

| Dataset | Condition | SRResNet | SRGAN | Bicubic |
|---|---|---|---|---|
| Urban100 | clean | 0.16 [0.14, 0.19] | 0.42 [0.39, 0.46] | 0.01 [0.01, 0.01] |
| Urban100 | noise5 | 0.13 [0.11, 0.15] | 0.72 [0.63, 0.82] | 0.01 [0.01, 0.01] |
| Urban100 | noise10 | 0.11 [0.09, 0.13] | 1.30 [1.11, 1.53] | 0.01 [0.01, 0.01] |
| Urban100 | noise20 | 0.14 [0.12, 0.17] | 2.45 [2.05, 2.92] | 0.02 [0.02, 0.02] |
| Urban100 | jpeg90 | 0.12 [0.11, 0.14] | 0.54 [0.49, 0.61] | 0.01 [0.01, 0.01] |
| Urban100 | jpeg50 | 0.07 [0.06, 0.08] | 0.32 [0.27, 0.37] | 0.01 [0.01, 0.01] |
| Urban100 | jpeg20 | 0.04 [0.03, 0.05] | 0.15 [0.12, 0.17] | 0.01 [0.01, 0.01] |
| Manga109 | clean | 0.58 [0.54, 0.64] | 1.13 [1.06, 1.19] | 0.03 [0.03, 0.03] |
| Manga109 | noise5 | 0.53 [0.48, 0.58] | 2.20 [1.98, 2.44] | 0.03 [0.03, 0.04] |
| Manga109 | noise10 | 0.45 [0.41, 0.50] | 3.62 [3.18, 4.13] | 0.04 [0.03, 0.04] |
| Manga109 | noise20 | 0.50 [0.44, 0.56] | 5.52 [4.77, 6.38] | 0.05 [0.05, 0.06] |
| Manga109 | jpeg90 | 0.41 [0.37, 0.45] | 1.33 [1.24, 1.43] | 0.03 [0.03, 0.04] |
| Manga109 | jpeg50 | 0.23 [0.20, 0.25] | 0.75 [0.67, 0.84] | 0.03 [0.03, 0.03] |
| Manga109 | jpeg20 | 0.14 [0.12, 0.16] | 0.39 [0.34, 0.45] | 0.02 [0.02, 0.02] |

## (b) Mechanism check: extra high-frequency energy vs LPIPS loss (SRGAN vs SRResNet)

Per image: x = log(lap_ratio SRGAN / lap_ratio SRResNet), y = LPIPS(SRGAN) − LPIPS(SRResNet). Spearman rank correlation over images. Positive rho: images where SRGAN adds more high-frequency energy are the ones where it loses more on LPIPS.

| Dataset | Condition | n | median lap SRGAN/SRResNet | rho | p |
|---|---|---|---|---|---|
| Urban100 | clean | 100 | 2.45 | -0.74 | 7.8e-19 |
| Urban100 | noise5 | 100 | 5.65 | -0.42 | 1.2e-05 |
| Urban100 | noise10 | 100 | 13.06 | -0.28 | 0.0046 |
| Urban100 | noise20 | 100 | 17.95 | +0.09 | 0.37 |
| Urban100 | jpeg90 | 100 | 4.40 | -0.63 | 1.4e-12 |
| Urban100 | jpeg50 | 100 | 4.77 | +0.01 | 0.93 |
| Urban100 | jpeg20 | 100 | 3.60 | +0.30 | 0.0021 |
| Manga109 | clean | 109 | 1.86 | -0.43 | 3.3e-06 |
| Manga109 | noise5 | 109 | 3.87 | +0.08 | 0.43 |
| Manga109 | noise10 | 109 | 7.28 | +0.23 | 0.014 |
| Manga109 | noise20 | 109 | 11.06 | +0.40 | 1.7e-05 |
| Manga109 | jpeg90 | 109 | 3.17 | -0.47 | 2.1e-07 |
| Manga109 | jpeg50 | 109 | 3.34 | -0.19 | 0.047 |
| Manga109 | jpeg20 | 109 | 2.82 | +0.08 | 0.43 |
