# SETUP_LOG

Everything that goes into the report's setup section, recorded as we do it.

## Models (Person A)

| Item | Value |
|---|---|
| Reimplementation | Lornatang/SRGAN-PyTorch (https://github.com/Lornatang/SRGAN-PyTorch), our fork: github.com/CHIEFDARK77/DL_SRGAN |
| Upstream commit | `0e15a6106ccf956c96fb0329cec096cd75aefe34` ("deps: remove obsolete backport packages from requirements.txt") |
| Architecture | `model.srresnet_x4`: 16 residual blocks, 64 channels, 2× PixelShuffle ×2; output clamped to [0,1]. SRGAN generator = same architecture |
| SRResNet weights | `results/pretrained_models/SRResNet_x4-ImageNet.pth.tar` (6,284,882 bytes) from https://huggingface.co/ChangyuLiu/SRGAN-PyTorch |
| SRGAN weights | `results/pretrained_models/SRGAN_x4-ImageNet.pth.tar` (6,284,137 bytes), same source |
| Downloaded | 2026-11-24 |
| Training data of weights | Images randomly selected from the ImageNet2012 validation split (upstream README; train config `TRAIN_GT_IMAGES_DIR: ./data/ImageNet_train_GT_sub`, 96×96 GT crops). **Not trained on Urban100 or Manga109** ✔ |
| Caveat | Upstream training validates on **Set5** each epoch and keeps `g_best` by Set5 PSNR/SSIM (`train_net.py:141`, `train_gan.py:171`). If the released weights are the "best" checkpoint, Set5 was used for model selection, so Set5 numbers may be slightly optimistic. Mention in E0. |
| Input convention | RGB, float in [0,1], NCHW, no mean/std normalisation (`imgproc.preprocess_one_image`) |
| Weight loading | `run_sr.py` loads with `strict=True` (upstream `utils.load_state_dict` silently drops mismatched keys) |
| Output conversion | `round(x·255)` then clip to uint8 (upstream truncates; rounding is ≤0.5 grey level different) |
| Inference | fp32, `torch.no_grad()`, cuDNN deterministic, whole image (no tiling); falls back to CPU per image on CUDA OOM |

## Data (Person B)

| Item | Value |
|---|---|
| Download script | `download_data.py` → `raw/<dataset>/` (not committed) |
| HR source: Set5, Set14, BSD100, Urban100 | Hugging Face `eugenesiow/Set5`, `eugenesiow/Set14`, `eugenesiow/BSD100`, `eugenesiow/Urban100`, file `data/<Name>_HR.tar.gz` (HR only; the packaged LR files were not used) |
| HR source: Manga109 | figshare "Image super resolution test dataset", doi:10.6084/m9.figshare.28741085, file `Manga109.zip`; used `Manga109/image_SRF_4/HR/` (109 images). The HF copy `goodfellowliu/Manga109` was no longer available (401). |
| Downloaded | 2026-11-30 |
| Image counts | set5 5, set14 14, bsd100 100, urban100 100, manga109 109 (total 328) ✔ |
| HR preprocessing | `prepare_data.py`: convert to RGB, crop right/bottom so W,H divisible by 4, save PNG to `data/hr/<dataset>/`. File-name suffixes like `_SRF_4_HR` stripped |
| Effect of preprocessing | Cropped to /4: set14 4 images, bsd100 all 100 (481×321 → 480×320); others 0. Grayscale → RGB (3 identical channels): 1 image in set14. Per-image sizes in `data/manifest.csv` |
| Resize function | `sr_common.bicubic_resize` = `PIL.Image.resize(..., Image.Resampling.BICUBIC)`, Pillow 13.0.0, used for HR→LR **and** the bicubic baseline (×4 up). Note: the paper used MATLAB `imresize`; PIL bicubic differs slightly, so small PSNR gaps in E0 are expected |
| Clean LR | `data/lr/<dataset>/clean/`, exactly HR/4 in each dimension (checked by `prepare_data.py` verify step and by `run_sr.py --model bicubic` size check on set5) |
| Noise seeding rule | `degrade.py`: seed = zlib.crc32(f"{dataset}/{image}/sigma{σ}") → numpy.random.default_rng(seed) (numpy 2.4.6); i.i.d. N(0, σ²) per pixel and per RGB channel, σ ∈ {5,10,20} on 0–255; clip to [0,255], round. Deterministic across machines and runs |
| JPEG encoder | Pillow 13.0.0 (libjpeg-turbo 3.2.0, libjpeg API 6.2), quality ∈ {90,50,20}, 4:2:0 chroma subsampling, optimize=False, progressive=False; encoded and decoded in memory (byte-identical to a saved .jpg), stored as PNG |
| Degraded LR check | Mean PSNR vs clean LR, Urban100 / Manga109: noise5 34.27 / 34.60, noise10 28.31 / 28.70, noise20 22.44 / 22.89, jpeg90 33.94 / 29.33, jpeg50 28.10 / 25.20, jpeg20 25.24 / 22.88 dB. Monotonic ✔. Noise slightly above theory (34.15/28.13/22.11) due to clipping. Manga109 JPEG is much harsher than Urban100 (4:2:0 chroma on saturated line art): jpeg90 on Manga109 ≈ noise10 in PSNR. Previews: figures/degradation_preview_*.png |

## Metrics (Person B)

| Item | Value |
|---|---|
| Script | `eval.py --model --dataset --condition` → `results/metrics.csv` (columns: model, dataset, condition, image, psnr, ssim, lpips, lap_ratio). Re-running a (model, dataset, condition) replaces its rows |
| PSNR | Y = 16 + 65.481R + 128.553G + 24.966B (R,G,B in [0,1]; Y kept as float, not rounded), 4-px border crop on both images, data range 255 |
| SSIM | Same Y and crop; skimage `structural_similarity(data_range=255, gaussian_weights=True, sigma=1.5, use_sample_covariance=False)`, i.e. the original Wang et al. 2004 settings (skimage defaults differ) |
| LPIPS | `lpips.LPIPS(net='alex')` (lpips 0.1.4), RGB in [0,1] with `normalize=True`, full image **uncropped** (plan Appendix B says crop; we follow B2/this log: uncropped). AlexNet backbone from torchvision `alexnet-owt-7be5be79.pth` |
| lap_ratio (B6) | var(`cv2.Laplacian(gray, CV_64F)`) of SR / same for HR, full image, gray = `cv2.COLOR_RGB2GRAY`. Computed for every row |
| Sanity: HR vs HR | `eval.py --sanity --dataset set5`: PSNR inf, SSIM 1, LPIPS 0 ✔ |
| Sanity: bicubic | Set5 28.429 dB / 0.8111 (paper 28.43 / 0.8211); BSD100 25.961 / 0.6681 (paper 25.94 / 0.6935). PSNR matches the paper; our SSIM is 0.01–0.025 lower, consistent with the standard SSIM values reported in later SR papers (e.g. EDSR/RCAN: Set5 ≈0.810, B100 ≈0.668) → the SRGAN paper's SSIM implementation likely differs. Mention in E0 |

## Environment

| Item | Value |
|---|---|
| Machine (Person A) | Since 2026-12-01: Ubuntu 24.04.4 LTS, AMD Ryzen 7 9700X, NVIDIA GeForce RTX 5070 (12227 MiB), driver 595.99.02. (Before: Windows 10, RTX 2070 8 GB, driver 581.57; no reported results come from that machine) |
| Machine (Person B) | Ubuntu 22.04.5 LTS, Lenovo Legion Pro 7 16IAX10H, NVIDIA GeForce RTX 5070 Ti Laptop GPU (12227 MiB), driver 595.99.02 |
| Python (Person A) | 3.11, conda env `srgan`; torch 2.11.0+cu128 (Blackwell, same reason as Person B). Package versions identical to Person B's (pillow 13.0.0, numpy 2.4.6, scikit-image 0.26.0, lpips 0.1.4, opencv 5.1.0.95). Old Windows env: torch 2.6.0+cu124 (see git history of `env.txt`) |
| Python (Person B) | 3.11, conda env `srgan`; torch 2.11.0+cu128. The RTX 5070 Ti is Blackwell (sm_120), which cu124 builds do not support ("no kernel image is available"), so Person B uses a cu128 build. Packages: `env_personB.txt` |
| Note | (Old Windows machine only) Norton Antivirus intercepted HTTPS; conda needed `CONDA_SSL_VERIFY=<certifi + Norton wscert.pem bundle>` and pip `--use-feature=truststore` |
| Which runs where | E0 (Table 1), E1 (Table 2): Person A's RTX 5070 machine, 2026-12-01. E3 (metrics.csv rows for noise*/jpeg*): Person B's machine, 2026-12-02 (`run_e3.py`, log in `results/e3_runlog.txt`). Record the machine for each table/figure |
| E3 cross-check | Person A independently re-ran all 36 E3 runs on the RTX 5070 (2026-12-03): per-image max |Δ| vs B's rows = 0.0016 dB PSNR, 0.00007 SSIM, 0.0003 LPIPS (GPU non-determinism); B's rows kept. Failure strips (A4) are made from Person A's local SR outputs |
| CPU vs GPU check | E0/E1 were also run once on CPU (torch 2.15.0+cpu) on the same machine: per-image max |Δ| over all 984 rows = 0.006 dB PSNR, 0.0001 SSIM, 0.0004 LPIPS; bicubic identical. Means unchanged at reported precision |
| Packages | `env.txt` (Person A, `pip freeze`), `env_personB.txt` (Person B) |
| Seeds | inference is deterministic; noise seeds per image: see Data |
