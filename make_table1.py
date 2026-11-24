"""E0 / Table 1: our mean PSNR/SSIM on Set5, Set14, BSD100 (clean) next to the paper's.

    python make_table1.py            # reads results/metrics.csv, writes results/table1.md

Expects eval.py's CSV columns: model, dataset, condition, image, psnr, ssim, lpips.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

# Ledig et al. 2017, Table 2 (4x, PSNR / SSIM).
PAPER = {
    ("bicubic", "set5"): (28.43, 0.8211), ("bicubic", "set14"): (25.99, 0.7486), ("bicubic", "bsd100"): (25.94, 0.6935),
    ("srresnet", "set5"): (32.05, 0.9019), ("srresnet", "set14"): (28.49, 0.8184), ("srresnet", "bsd100"): (27.58, 0.7620),
    ("srgan", "set5"): (29.40, 0.8472), ("srgan", "set14"): (26.02, 0.7397), ("srgan", "bsd100"): (25.16, 0.6688),
}
MODELS = ["bicubic", "srresnet", "srgan"]
DATASETS = ["set5", "set14", "bsd100"]
EXPECTED_N = {"set5": 5, "set14": 14, "bsd100": 100}
NICE = {"bicubic": "Bicubic", "srresnet": "SRResNet", "srgan": "SRGAN",
        "set5": "Set5", "set14": "Set14", "bsd100": "BSD100"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="results/metrics.csv")
    ap.add_argument("--out", default="results/table1.md")
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    df = df[(df.condition == "clean") & df.dataset.isin(DATASETS) & df.model.isin(MODELS)]
    # If eval.py was re-run, keep the last row per image.
    df = df.drop_duplicates(["model", "dataset", "condition", "image"], keep="last")
    agg = df.groupby(["model", "dataset"]).agg(psnr=("psnr", "mean"), ssim=("ssim", "mean"),
                                                lpips=("lpips", "mean"), n=("image", "count"))

    lines = ["| Model | " + " | ".join(f"{NICE[d]} PSNR ours / paper (Δ)" for d in DATASETS) + " |",
             "|---|" + "---|" * len(DATASETS)]
    ssim_lines = ["| Model | " + " | ".join(f"{NICE[d]} SSIM ours / paper" for d in DATASETS) + " |",
                  "|---|" + "---|" * len(DATASETS)]
    warnings = []
    for m in MODELS:
        row, srow = [NICE[m]], [NICE[m]]
        for d in DATASETS:
            pp, ps = PAPER[(m, d)]
            if (m, d) not in agg.index:
                row.append(f"– / {pp:.2f}"); srow.append(f"– / {ps:.4f}")
                warnings.append(f"missing: {m}/{d}")
                continue
            r = agg.loc[(m, d)]
            row.append(f"{r.psnr:.2f} / {pp:.2f} ({r.psnr - pp:+.2f})")
            srow.append(f"{r.ssim:.4f} / {ps:.4f}")
            if r.n != EXPECTED_N[d]:
                warnings.append(f"{m}/{d}: {int(r.n)} images, expected {EXPECTED_N[d]}")
            if m == "bicubic" and abs(r.psnr - pp) > 0.5:
                warnings.append(f"bicubic/{d} is {r.psnr - pp:+.2f} dB off the paper: check resize "
                                f"function / Y-channel / border crop in eval.py")
        lines.append("| " + " | ".join(row) + " |")
        ssim_lines.append("| " + " | ".join(srow) + " |")

    md = ("## Table 1: E0 baseline check (4x, clean, Y channel, 4-px border crop)\n\n"
          + "\n".join(lines) + "\n\n" + "\n".join(ssim_lines) + "\n")
    if warnings:
        md += "\n**Warnings**\n\n" + "\n".join(f"- {w}" for w in warnings) + "\n"
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(md, encoding="utf-8")
    print(md)
    print(f"written to {args.out}")
    if any("dB off the paper" in w for w in warnings):
        sys.exit(1)


if __name__ == "__main__":
    main()
