# SRGAN Under Domain Shift and Realistic Degradation

Final project for JHU Deep Learning, based on Ledig et al., *Photo-Realistic Single Image Super-Resolution Using a Generative Adversarial Network* (CVPR 2017).

SRGAN was trained and evaluated on clean, bicubic-downsampled natural photos. This repo tests two things with pretrained 4× models:

- **H1, the tradeoff transfers:** on structured images (Urban100) and line art (Manga109), SRGAN has lower PSNR/SSIM than SRResNet but better (lower) LPIPS, as on BSD100.
- **H2, degradation breaks the models differently:** when the low-res input has noise or JPEG compression, SRGAN gets worse perceptually faster than SRResNet, because it sharpens artifacts into false texture.

We compare **Bicubic**, **SRResNet** and **SRGAN**, using the pretrained weights from [Lornatang/SRGAN-PyTorch](https://github.com/Lornatang/SRGAN-PyTorch), which were trained on an ImageNet subset. We report PSNR and SSIM (Y channel, 4-px border crop) and LPIPS (AlexNet).

## Experiments

| | What | Data | Output |
|---|---|---|---|
| **E0** | Baseline check against the paper | Set5, Set14, BSD100 (clean) | Table 1 |
| **E1** | Domain shift on clean inputs (H1) | Urban100, Manga109 (+ BSD100) | Table 2 |
| **E3** | Degradation robustness (H2): Gaussian noise σ = 5/10/20 and JPEG quality 90/50/20 | Urban100, Manga109 | Figures 1–2 |
| | Failure cases, selected by metric and tagged by category | E1 + E3 conditions | Figure 3, Table 3 |

## Setup

```cmd
conda create -n srgan python=3.11
conda activate srgan
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

The exact versions are in `env.txt`. Download the pretrained weights to `results/pretrained_models/`:

```cmd
curl -L -o results/pretrained_models/SRResNet_x4-ImageNet.pth.tar https://huggingface.co/ChangyuLiu/SRGAN-PyTorch/resolve/main/SRResNet_x4-ImageNet.pth.tar
curl -L -o results/pretrained_models/SRGAN_x4-ImageNet.pth.tar https://huggingface.co/ChangyuLiu/SRGAN-PyTorch/resolve/main/SRGAN_x4-ImageNet.pth.tar
```

Where the datasets come from, the resize function, seeds and the hardware are all recorded in [SETUP_LOG.md](SETUP_LOG.md).

## Pipeline

Run the steps in this order:

```cmd
python prepare_data.py                     :: HR -> data/hr/, clean 4x bicubic LR -> data/lr/<dataset>/clean/
python degrade.py                          :: noise / JPEG LR conditions for urban100, manga109
python run_sr.py --model srgan --dataset set5 --condition clean
python eval.py   --model srgan --dataset set5 --condition clean
python make_table1.py                      :: E0 table -> results/table1.md
```

Names used everywhere:

- models: `bicubic`, `srresnet`, `srgan`
- datasets: `set5`, `set14`, `bsd100`, `urban100`, `manga109`
- conditions: `clean`, `noise5`, `noise10`, `noise20`, `jpeg90`, `jpeg50`, `jpeg20`

## Layout

```
data/hr/<dataset>/<image>.png                      HR images (not committed)
data/lr/<dataset>/<condition>/<image>.png          LR inputs (not committed)
outputs/sr/<model>/<dataset>/<condition>/*.png     SR outputs (not committed)
results/metrics.csv                                one row per image: model, dataset, condition, image, psnr, ssim, lpips
results/table*.md, figures/                        tables and figures for the report
sr_common.py                                       shared names, paths and the one bicubic resize function
run_sr.py                                          inference for all three models
make_table1.py                                     E0 table vs. the paper
model.py, imgproc.py, utils.py                     from the upstream reimplementation
```

The upstream training and test scripts (`train_*.py`, `test.py`, `configs/`) are kept for reference but are not used. We only run inference with the pretrained weights.

## Credit

Model code and weights: [Lornatang/SRGAN-PyTorch](https://github.com/Lornatang/SRGAN-PyTorch) (Apache-2.0, see `LICENSE`). Paper: Ledig et al., [arXiv:1609.04802](https://arxiv.org/abs/1609.04802).
