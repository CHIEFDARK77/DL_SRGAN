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
| Noise seeding rule | _TODO (B3)_ |
| JPEG encoder | _TODO (B3)_ |

## Metrics (Person B)

| Item | Value |
|---|---|
| PSNR/SSIM | Y = 16 + 65.481R + 128.553G + 24.966B, 4-px border crop, data range 255, SSIM via skimage |
| LPIPS | `lpips.LPIPS(net='alex')`, `normalize=True`, full RGB uncropped; lpips version: see env.txt |

## Environment

| Item | Value |
|---|---|
| Machine (Person A) | Windows 10, NVIDIA GeForce RTX 2070 (8 GB), driver 581.57 |
| Machine (Person B) | Ubuntu 22.04.5 LTS, Lenovo Legion Pro 7 16IAX10H, NVIDIA GeForce RTX 5070 Ti Laptop GPU, 12227 MiB, driver   595.99.02 |
| Python | 3.11.18, conda env `srgan`; torch 2.6.0+cu124 installed with pip (Person B: Python 3.11.16, torch 2.6.0+cu124) |
| Note | Norton Antivirus intercepts HTTPS on Person A's machine; conda needed `CONDA_SSL_VERIFY=<certifi + Norton wscert.pem bundle>` and pip `--use-feature=truststore` |
| Which runs where | E0, E1: Person A's machine. E3: Person B's machine. Record the machine for each table/figure |
| Packages | `env.txt` (`pip freeze`) |
| Seeds | inference is deterministic; noise seeds per image: see Data |
