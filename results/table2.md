## Table 2: E1 domain shift, clean inputs (4x; PSNR/SSIM on Y with 4-px crop, LPIPS alex on full RGB)

Best per dataset in bold. lap_ratio = Laplacian variance SR / HR (>1: more high-frequency energy than the original).

| Dataset | Model | PSNR ↑ | SSIM ↑ | LPIPS ↓ | lap_ratio | n |
|---|---|---|---|---|---|---|
| BSD100 (ref.) | Bicubic | 25.96 | 0.6681 | 0.5243 | 0.012 | 100 |
| BSD100 (ref.) | SRResNet | **27.56** | **0.7350** | 0.3836 | 0.114 | 100 |
| BSD100 (ref.) | SRGAN | 26.22 | 0.6849 | **0.1997** | 0.481 | 100 |
| Urban100 | Bicubic | 23.14 | 0.6580 | 0.4728 | 0.012 | 100 |
| Urban100 | SRResNet | **26.09** | **0.7843** | 0.2402 | 0.203 | 100 |
| Urban100 | SRGAN | 24.86 | 0.7462 | **0.1543** | 0.465 | 100 |
| Manga109 | Bicubic | 24.90 | 0.7876 | 0.3210 | 0.036 | 109 |
| Manga109 | SRResNet | **30.35** | **0.9065** | 0.1109 | 0.635 | 109 |
| Manga109 | SRGAN | 28.39 | 0.8686 | **0.0737** | 1.175 | 109 |

### H1 check (SRGAN lower PSNR/SSIM but lower LPIPS than SRResNet)

| Dataset | SRGAN − SRResNet PSNR | SSIM | LPIPS | H1 holds? |
|---|---|---|---|---|
| BSD100 (ref.) | -1.34 dB | -0.0501 | -0.1839 | yes |
| Urban100 | -1.23 dB | -0.0381 | -0.0859 | yes |
| Manga109 | -1.96 dB | -0.0380 | -0.0372 | yes |
