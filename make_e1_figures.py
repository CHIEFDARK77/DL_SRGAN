"""make_e1_figures.py  (Person A, task A3) - E1 figures: where LPIPS and PSNR/SSIM disagree.

    python make_e1_figures.py                 # both figures + crop candidates
    python make_e1_figures.py --n 6           # more crop candidates per dataset

Writes
  figures/e1_pd_plane.png          perception-distortion plane: mean PSNR (x) vs mean LPIPS (y)
                                   per model, one panel per dataset (BSD100 ref., Urban100, Manga109)
  figures/e1_disagreement.png      per image: dPSNR (x) vs dLPIPS (y), SRGAN - SRResNet; the shaded
                                   quadrant = PSNR prefers SRResNet while LPIPS prefers SRGAN
  figures/e1_examples/candidates/<dataset>_<rank>_<image>.png
                                   crop strips HR | Bicubic | SRResNet | SRGAN, each tile labelled
                                   with that model's image-level PSNR / SSIM / LPIPS. Candidates
                                   are the images where the metrics disagree most (largest LPIPS
                                   gain for SRGAN among images where SRGAN loses PSNR); the crop is
                                   the 128x128 window where SRGAN and SRResNet differ most.
                                   Pick 3-5 by eye for figures/e1_examples/ (plan A3).
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from sr_common import ROOT, SCALE, hr_dir, sr_dir

DATASETS = [("bsd100", "BSD100 (reference)"), ("urban100", "Urban100"), ("manga109", "Manga109")]
MODELS = [("bicubic", "Bicubic"), ("srresnet", "SRResNet"), ("srgan", "SRGAN")]
# Reference categorical palette, slots 1-3 in fixed order (dataviz skill, references/palette.md)
# Same colours and markers as plot_e3.py (B5), so every figure in the talk/report matches
COLOR = {"srresnet": "#257de0", "srgan": "#f47230", "bicubic": "#00b894"}
MARKER = {"srresnet": "o", "srgan": "s", "bicubic": "^"}
INK, INK2, GRID, SHADE = "#191919", "#666666", "#e6e6e6", "#f2f2f2"


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9, length=0)
    ax.grid(True, color=GRID, linewidth=1)
    ax.set_axisbelow(True)


def load_metrics(csv):
    df = pd.read_csv(ROOT / csv)
    df = df[df.condition == "clean"].drop_duplicates(["model", "dataset", "condition", "image"], keep="last")
    return df


def pd_plane(df, out):
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), constrained_layout=True)
    for ax, (d, name) in zip(axes, DATASETS):
        m = df[df.dataset == d].groupby("model")[["psnr", "lpips"]].mean()
        g, s = m.loc["srgan"], m.loc["srresnet"]
        ax.annotate("", xy=(g.psnr, g.lpips), xytext=(s.psnr, s.lpips),
                    arrowprops=dict(arrowstyle="->", color=INK2, lw=1.2, shrinkA=7, shrinkB=7))
        for key, label in MODELS:
            r = m.loc[key]
            ax.scatter(r.psnr, r.lpips, s=90, color=COLOR[key], marker=MARKER[key], edgecolor="white", linewidth=2, zorder=3,
                       label=label)
            ax.annotate(f"{label}\n{r.psnr:.2f} dB · {r.lpips:.3f}", (r.psnr, r.lpips),
                        textcoords="offset points", xytext=(0, 10), ha="center", fontsize=8.5, color=INK)
        style(ax)
        ax.set_title(name, fontsize=11, color=INK, loc="left")
        ax.set_xlabel("PSNR (dB)  →  better", fontsize=9, color=INK2)
        ax.set_ylabel("LPIPS  ↓  better", fontsize=9, color=INK2)
        ax.margins(x=0.25, y=0.3)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=9, loc="upper right", ncol=3)
    fig.suptitle("SRGAN trades PSNR for perceptual quality on every dataset (4×, clean inputs)",
                 fontsize=12, color=INK, x=0.01, ha="left")
    fig.savefig(out, dpi=200, facecolor="white")
    plt.close(fig)


def disagreement(df, out):
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), constrained_layout=True)
    w = df.pivot_table(index=["dataset", "image"], columns="model", values=["psnr", "ssim", "lpips"])
    lim_x = lim_y = 0
    data = {}
    for d, _ in DATASETS:
        x = w.loc[d]
        dp = (x.psnr.srgan - x.psnr.srresnet).values
        dl = (x.lpips.srgan - x.lpips.srresnet).values
        ds = (x.ssim.srgan - x.ssim.srresnet).values
        data[d] = (dp, dl, ds)
        lim_x, lim_y = max(lim_x, np.abs(dp).max()), max(lim_y, np.abs(dl).max())
    lim_x, lim_y = lim_x * 1.1, lim_y * 1.1
    for ax, (d, name) in zip(axes, DATASETS):
        dp, dl, ds = data[d]
        ax.add_patch(plt.Rectangle((-lim_x, -lim_y), lim_x, lim_y, color=SHADE, zorder=0))
        ax.axhline(0, color=INK2, lw=1)
        ax.axvline(0, color=INK2, lw=1)
        ax.scatter(dp, dl, s=28, color=COLOR["srgan"], marker=MARKER["srgan"], edgecolor="white", linewidth=1, zorder=3)
        frac = np.mean((dp < 0) & (dl < 0))
        ax.text(lim_x * 0.95, lim_y * 0.93,
                f"Shaded quadrant: {frac:.0%} of {len(dp)} images\nPSNR prefers SRResNet,\nLPIPS prefers SRGAN"
                f"\n(SSIM prefers SRResNet on {np.mean(ds < 0):.0%})",
                fontsize=8.5, color=INK, va="top", ha="right")
        style(ax)
        ax.set_xlim(-lim_x, lim_x)
        ax.set_ylim(-lim_y, lim_y)
        ax.set_title(name, fontsize=11, color=INK, loc="left")
        ax.set_xlabel("ΔPSNR, SRGAN − SRResNet (dB)", fontsize=9, color=INK2)
        ax.set_ylabel("ΔLPIPS, SRGAN − SRResNet", fontsize=9, color=INK2)
    fig.suptitle("Per image, the metrics disagree: SRGAN loses on PSNR but wins on LPIPS "
                 "(each dot = one image, clean inputs)", fontsize=12, color=INK, x=0.01, ha="left")
    fig.savefig(out, dpi=200, facecolor="white")
    plt.close(fig)


def pil_font(size):
    """DejaVu Sans (ships with matplotlib) - PIL's default font has no Δ or − glyphs."""
    from matplotlib import font_manager
    return ImageFont.truetype(font_manager.findfont("DejaVu Sans"), size)


def load(p):
    with Image.open(p) as im:
        return np.asarray(im.convert("RGB"))


def window_most_different(a, b, size):
    diff = np.abs(a.astype(np.float64) - b.astype(np.float64)).mean(axis=2)
    h, w = diff.shape
    inner = diff[SCALE:h - SCALE, SCALE:w - SCALE]
    ii = np.pad(inner.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    sums = ii[size:, size:] - ii[:-size, size:] - ii[size:, :-size] + ii[:-size, :-size]
    y, x = np.unravel_index(np.argmax(sums), sums.shape)
    return int(x) + SCALE, int(y) + SCALE


def crop_candidates(df, n, crop, zoom, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    font, small = pil_font(14), pil_font(12)
    w = df.pivot_table(index=["dataset", "image"], columns="model", values=["psnr", "ssim", "lpips"])
    for d, name in DATASETS:
        x = w.loc[d]
        dp = x.psnr.srgan - x.psnr.srresnet
        dl = x.lpips.srgan - x.lpips.srresnet
        cand = dl[(dp < 0) & (dl < 0)].sort_values().head(n)   # biggest LPIPS win despite PSNR loss
        for rank, img in enumerate(cand.index, 1):
            ims = {"hr": load(hr_dir(d) / f"{img}.png")}
            for m, _ in MODELS:
                ims[m] = load(sr_dir(m, d, "clean") / f"{img}.png")
            cx, cy = window_most_different(ims["srgan"], ims["srresnet"], crop)
            t = crop * zoom
            head, lab = 24, 40
            tiles = [("hr", "HR", "")] + [
                (m, label, f"PSNR {x.psnr[m][img]:.2f}  SSIM {x.ssim[m][img]:.3f}\nLPIPS {x.lpips[m][img]:.3f}")
                for m, label in MODELS]
            sheet = Image.new("RGB", (t * len(tiles), head + lab + t), "white")
            dr = ImageDraw.Draw(sheet)
            dr.text((4, 4), f"{name} {img}   ΔPSNR {dp[img]:+.2f} dB   ΔLPIPS {dl[img]:+.3f}   "
                            f"(SRGAN − SRResNet, whole image)   crop x={cx} y={cy}", fill=INK, font=font)
            for i, (m, label, metrics) in enumerate(tiles):
                tile = Image.fromarray(ims[m][cy:cy + crop, cx:cx + crop]).resize((t, t), Image.NEAREST)
                sheet.paste(tile, (i * t, head + lab))
                dr.text((i * t + 4, head), label, fill=INK, font=font)
                dr.text((i * t + 90, head), metrics, fill=INK2, font=small)
            sheet.save(out_dir / f"{d}_{rank:02d}_{img}.png")
        print(f"[e1] {d}: {len(cand)} candidates -> {out_dir}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", default="results/metrics.csv")
    ap.add_argument("--n", type=int, default=4, help="crop candidates per dataset")
    ap.add_argument("--crop", type=int, default=128)
    ap.add_argument("--zoom", type=int, default=2)
    args = ap.parse_args()

    df = load_metrics(args.csv)
    figs = ROOT / "figures"
    figs.mkdir(exist_ok=True)
    pd_plane(df, figs / "e1_pd_plane.png")
    disagreement(df, figs / "e1_disagreement.png")
    print(f"[e1] figures/e1_pd_plane.png, figures/e1_disagreement.png")
    crop_candidates(df, args.n, args.crop, args.zoom, figs / "e1_examples" / "candidates")


if __name__ == "__main__":
    main()
