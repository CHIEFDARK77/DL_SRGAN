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
| HR source | _TODO (B)_ |
| HR preprocessing | RGB, crop right/bottom so W,H divisible by 4 |
| Resize function | `sr_common.bicubic_resize` = `PIL.Image.resize(..., Image.Resampling.BICUBIC)`, used for HR→LR **and** the bicubic baseline (×4 up) |
| Noise seeding rule | _TODO (B)_ |
| JPEG encoder | _TODO (B)_ |

## Metrics (Person B)

| Item | Value |
|---|---|
| PSNR/SSIM | Y = 16 + 65.481R + 128.553G + 24.966B, 4-px border crop, data range 255, SSIM via skimage |
| LPIPS | `lpips.LPIPS(net='alex')`, `normalize=True`, full RGB uncropped; lpips version: see env.txt |

## Environment

| Item | Value |
|---|---|
| Machine | Windows 10, NVIDIA GeForce RTX 2070 (8 GB), driver 581.57 |
| Python | 3.11.18, conda env `srgan`; torch 2.6.0+cu124 installed with pip |
| Note | Norton Antivirus intercepts HTTPS on Person A's machine; conda needed `CONDA_SSL_VERIFY=<certifi + Norton wscert.pem bundle>` and pip `--use-feature=truststore` |
| Packages | `env.txt` (`pip freeze`) |
| Seeds | inference is deterministic; noise seeds per image: see Data |
