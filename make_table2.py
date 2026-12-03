"""E1 / Table 2: mean PSNR/SSIM/LPIPS per model on Urban100 and Manga109 (clean),
with BSD100 (from E0) as the reference, plus an H1 check per dataset.

    python make_table2.py            # reads results/metrics.csv, writes results/table2.md

H1 (the tradeoff transfers): on each dataset SRGAN has lower PSNR and SSIM than
SRResNet but lower (better) LPIPS.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

MODELS = ["bicubic", "srresnet", "srgan"]
DATASETS = ["bsd100", "urban100", "manga109"]  # bsd100 = reference from E0
EXPECTED_N = {"bsd100": 100, "urban100": 100, "manga109": 109}
NICE = {"bicubic": "Bicubic", "srresnet": "SRResNet", "srgan": "SRGAN",
        "bsd100": "BSD100 (ref.)", "urban100": "Urban100", "manga109": "Manga109"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="results/metrics.csv")
    ap.add_argument("--out", default="results/table2.md")
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    df = df[(df.condition == "clean") & df.dataset.isin(DATASETS) & df.model.isin(MODELS)]
    df = df.drop_duplicates(["model", "dataset", "condition", "image"], keep="last")
    agg = df.groupby(["dataset", "model"]).agg(psnr=("psnr", "mean"), ssim=("ssim", "mean"),
                                                lpips=("lpips", "mean"), lap=("lap_ratio", "mean"),
                                                n=("image", "count"))

    lines = ["| Dataset | Model | PSNR ↑ | SSIM ↑ | LPIPS ↓ | lap_ratio | n |",
             "|---|---|---|---|---|---|---|"]
    h1_lines = ["| Dataset | SRGAN − SRResNet PSNR | SSIM | LPIPS | H1 holds? |",
                "|---|---|---|---|---|"]
    warnings = []
    for d in DATASETS:
        best = {k: (agg.loc[d][k].idxmin() if k == "lpips" else agg.loc[d][k].idxmax())
                for k in ("psnr", "ssim", "lpips")} if d in agg.index.get_level_values(0) else {}
        for m in MODELS:
            if (d, m) not in agg.index:
                lines.append(f"| {NICE[d]} | {NICE[m]} | – | – | – | – | 0 |")
                warnings.append(f"missing: {m}/{d}")
                continue
            r = agg.loc[(d, m)]
            cell = lambda k, fmt: f"**{r[k]:{fmt}}**" if best.get(k) == m else f"{r[k]:{fmt}}"
            lines.append(f"| {NICE[d]} | {NICE[m]} | {cell('psnr', '.2f')} | {cell('ssim', '.4f')} | "
                         f"{cell('lpips', '.4f')} | {r.lap:.3f} | {int(r.n)} |")
            if r.n != EXPECTED_N[d]:
                warnings.append(f"{m}/{d}: {int(r.n)} images, expected {EXPECTED_N[d]}")
        if (d, "srgan") in agg.index and (d, "srresnet") in agg.index:
            g, s = agg.loc[(d, "srgan")], agg.loc[(d, "srresnet")]
            dp, ds, dl = g.psnr - s.psnr, g.ssim - s.ssim, g.lpips - s.lpips
            holds = dp < 0 and ds < 0 and dl < 0
            h1_lines.append(f"| {NICE[d]} | {dp:+.2f} dB | {ds:+.4f} | {dl:+.4f} | {'yes' if holds else 'NO'} |")

    md = ("## Table 2: E1 domain shift, clean inputs (4x; PSNR/SSIM on Y with 4-px crop, "
          "LPIPS alex on full RGB)\n\nBest per dataset in bold. lap_ratio = Laplacian variance "
          "SR / HR (>1: more high-frequency energy than the original).\n\n"
          + "\n".join(lines) + "\n\n### H1 check (SRGAN lower PSNR/SSIM but lower LPIPS than SRResNet)\n\n"
          + "\n".join(h1_lines) + "\n")
    if warnings:
        md += "\n**Warnings**\n\n" + "\n".join(f"- {w}" for w in warnings) + "\n"
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(md, encoding="utf-8")
    print(md)
    print(f"written to {args.out}")
    if warnings:
        sys.exit(1)


if __name__ == "__main__":
    main()
