"""make_failure_figure.py  (Person A, A4) - paper figure of representative failure cases.

    python make_failure_figure.py
    python make_failure_figure.py --tags results/failure_tags_A.csv results/failure_tags_B.csv

One row per artifact category, columns  HR | Bicubic | SRResNet | SRGAN | SRGAN error map,
using the same crops and error-map scale as the tagging strips (select_failures.py).

Which strip represents a category (no picking by eye):
  * only rows tagged 1 for that category; with several tag sheets that contain tags,
    every sheet must agree (sheets that are still blank are ignored)
  * the condition must be the one the artifact belongs to: amplified_noise -> noise20,
    jpeg_blocking_as_texture -> jpeg20, the other categories -> clean
  * images shown in fig2_e3_examples.png (plot_e3.py) are skipped at any condition, and no
    image is used twice
  * among the rest: prefer a dataset not used yet, then the best failure rank (largest dLPIPS)
text_in_image is a content flag, not an artifact, and "other" has no fixed meaning, so
neither gets a row.

Writes figures/failure_cases.png and .pdf, and prints the chosen strips.
"""
import argparse
import csv
import sys
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import colormaps

from select_failures import load
from sr_common import ROOT, hr_dir, sr_dir

ROWS = [  # (tag column, condition, row label)
    ("distorted_regular_patterns", "clean", "Distorted regular\npattern"),
    ("broken_straight_lines", "clean", "Broken straight\nlines"),
    ("invented_texture_flat_regions", "clean", "Invented texture\nin flat region"),
    ("amplified_noise", "noise20", "Amplified noise"),
    ("jpeg_blocking_as_texture", "jpeg20", "JPEG blocking\ndrawn as texture"),
]
# images already shown in fig2_e3_examples.png (worst dLPIPS per dataset at noise20 / jpeg20)
# (skipped at every condition, so no picture appears in both figures)
FIG2_IMAGES = {("urban100", "img_044"), ("manga109", "MAD_STONE"),
               ("urban100", "img_045"), ("manga109", "WarewareHaOniDearu")}
COLS = [("hr", "HR"), ("bicubic", "Bicubic"), ("srresnet", "SRResNet"), ("srgan", "SRGAN")]
DS_NAME = {"urban100": "Urban100", "manga109": "Manga109"}
COND_NAME = {"clean": "clean", "noise20": "noise σ=20", "jpeg20": "JPEG q=20"}


def read_tags(paths):
    """Merge tag sheets: a tag counts only if every sheet that has any tags marks it."""
    sheets = []
    for p in paths:
        with open(ROOT / p, newline="") as f:
            rows = list(csv.DictReader(f))
        if any(r[c].strip() for r in rows for c, _, _ in ROWS):
            sheets.append({(r["dataset"], r["condition"], r["image"]): r for r in rows})
        else:
            print(f"[failfig] {p}: no tags yet, ignored")
    if not sheets:
        sys.exit("[failfig] no tagged sheet found")
    keys = set.intersection(*(set(s) for s in sheets))
    return {k: {c: all(s[k][c].strip() == "1" for s in sheets) for c, _, _ in ROWS} for k in keys}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tags", nargs="+", default=["results/failure_tags_A.csv", "results/failure_tags_B.csv"])
    ap.add_argument("--err-max", type=float, default=64.0, help="same scale as the strips")
    ap.add_argument("--out", default="figures/failure_cases")
    args = ap.parse_args()

    tags = read_tags(args.tags)
    fail = pd.read_csv(ROOT / "results" / "failures.csv")
    used, ds_count, chosen = set(), Counter(), []
    for col, cond, label in ROWS:
        cand = fail[fail.condition == cond].copy()
        cand["key"] = list(zip(cand.dataset, cand.condition, cand.image))
        cand = cand[cand.key.map(lambda k: tags.get(k, {}).get(col, False))]
        cand = cand[~cand.key.isin(used)]
        cand = cand[~pd.Series(list(zip(cand.dataset, cand.image)), index=cand.index).isin(FIG2_IMAGES)]
        if cand.empty:
            print(f"[failfig] WARNING: no tagged {cond} strip for {col}; row skipped")
            continue
        cand["ds_used"] = cand.dataset.map(ds_count)
        r = cand.sort_values(["ds_used", "rank"]).iloc[0]
        used.add(r.key)
        ds_count[r.dataset] += 1
        chosen.append((label, r))
        print(f"[failfig] {col:30s} {r.dataset}/{r.condition} #{r['rank']} {r.image}  "
              f"LPIPS SRResNet {r.lpips_srresnet:.3f} -> SRGAN {r.lpips_srgan:.3f}")

    n = len(chosen)
    fig, axes = plt.subplots(n, 5, figsize=(10, 2.05 * n + 0.3), squeeze=False,
                             gridspec_kw={"wspace": 0.04, "hspace": 0.12})
    for i, (label, r) in enumerate(chosen):
        name = f"{r.image}.png"
        imgs = {"hr": load(hr_dir(r.dataset) / name)}
        for m in ("bicubic", "srresnet", "srgan"):
            imgs[m] = load(sr_dir(m, r.dataset, r.condition) / name)
        x, y, s = int(r.crop_x), int(r.crop_y), int(r.crop_size)
        crop = {m: a[y:y + s, x:x + s] for m, a in imgs.items()}
        err = np.abs(crop["srgan"].astype(float) - crop["hr"].astype(float)).mean(axis=2)
        tiles = [crop[m] for m, _ in COLS] + [colormaps["inferno"](np.clip(err / args.err_max, 0, 1))]
        for j, t in enumerate(tiles):
            ax = axes[i, j]
            ax.imshow(t, interpolation="nearest")
            ax.set_xticks([]); ax.set_yticks([])
            if i == 0:
                ax.set_title(COLS[j][1] if j < 4 else "SRGAN error", fontsize=11)
        axes[i, 0].set_ylabel(f"{label}\n{DS_NAME[r.dataset]} · {COND_NAME[r.condition]}\n{r.image}",
                              fontsize=9, rotation=0, ha="right", va="center", labelpad=8)
        for j, m in ((2, "srresnet"), (3, "srgan")):
            axes[i, j].set_xlabel(f"LPIPS {r[f'lpips_{m}']:.3f}", fontsize=8.5, labelpad=2)

    out = ROOT / args.out
    for ext in ("png", "pdf"):
        fig.savefig(f"{out}.{ext}", dpi=200, bbox_inches="tight")
    print(f"[failfig] {n} rows -> {args.out}.png/.pdf "
          f"(error map: mean |SRGAN - HR| over RGB, 0..{args.err_max:g} grey levels)")


if __name__ == "__main__":
    main()
