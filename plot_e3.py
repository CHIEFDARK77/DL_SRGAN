"""plot_e3.py  (Person B, task B5) - E3 figures and numbers from results/metrics.csv.

    python plot_e3.py                    # everything below
    python plot_e3.py --no-fig2          # skip the image grid (only needs metrics.csv)

Writes
  figures/fig1_e3_curves.{png,pdf}  Figure 1: mean LPIPS (top row) and PSNR (bottom row) vs
                                    degradation level, one column per dataset x degradation
                                    family, one line per model, error bars = 95% CI of the mean
                                    over images (t-interval). "clean" is the E1 point (level 0).
  figures/fig2_e3_examples.png      Figure 2: crops at noise20 and jpeg20, one image per dataset:
                                    LR (nearest x4) | Bicubic | SRResNet | SRGAN | HR.
                                    Image rule: largest LPIPS(SRGAN) - LPIPS(SRResNet) at that
                                    condition; crop rule: 96x96 window where SRGAN's error exceeds
                                    SRResNet's the most (mean |SRGAN-HR| - |SRResNet-HR|). Both
                                    rules are deterministic,
                                    state them in the caption.
  results/table_e3.md               mean PSNR / SSIM / LPIPS per (dataset, condition, model), and
                                    the H2 test: per image, dLPIPS = LPIPS(cond) - LPIPS(clean);
                                    H2 predicts dLPIPS(SRGAN) > dLPIPS(SRResNet). Reported as the
                                    mean paired difference with a bootstrap 95% CI (seed 0) and a
                                    Wilcoxon signed-rank p-value.
  results/e3_summary.csv            the plotted means and CIs (the figure's table view)
"""
import argparse
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from scipy import stats

from sr_common import ROOT, hr_dir, lr_dir, sr_dir

DATASETS = ["urban100", "manga109"]
FAMILIES = {
    "noise": [("clean", "clean"), ("noise5", "σ=5"), ("noise10", "σ=10"), ("noise20", "σ=20")],
    "jpeg": [("clean", "clean"), ("jpeg90", "q=90"), ("jpeg50", "q=50"), ("jpeg20", "q=20")],
}
FAMILY_TITLE = {"noise": "Gaussian noise", "jpeg": "JPEG"}
NICE = {"bicubic": "Bicubic", "srresnet": "SRResNet", "srgan": "SRGAN",
        "urban100": "Urban100", "manga109": "Manga109"}
MODELS = ["srresnet", "srgan", "bicubic"]
# Fixed categorical order (validated: CVD / normal-vision separation pass; orange & aqua are
# below 3:1 on white, so every line also has its own marker and a direct end label).
COLOR = {"srresnet": "#257de0", "srgan": "#f47230", "bicubic": "#00b894"}
MARKER = {"srresnet": "o", "srgan": "s", "bicubic": "^"}
INK, INK2, GRID = "#1f1f1f", "#5c5c5c", "#e6e6e6"

METRICS_CSV = ROOT / "results" / "metrics.csv"
FIG_DIR = ROOT / "figures"


def load():
    df = pd.read_csv(METRICS_CSV)
    df = df[df.dataset.isin(DATASETS) & df.model.isin(MODELS)]
    return df.drop_duplicates(["model", "dataset", "condition", "image"], keep="last")


def mean_ci(x):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 2:
        return (x.mean() if n else np.nan), np.nan, n
    half = stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n)
    return x.mean(), half, n


# --------------------------------------------------------------------------- Figure 1
def place_end_labels(ax, labs, min_gap=0.075):
    """Direct labels at line ends, pushed apart so they never overlap (min_gap = fraction of
    the axis height), each joined to its line end by a thin leader. Works on linear and log
    y-axes (spacing is done in the axis' own scale)."""
    lo, hi = ax.get_ylim()
    log = ax.get_yscale() == "log"
    fwd = (lambda v: np.log10(v)) if log else (lambda v: v)
    inv = (lambda v: 10 ** v) if log else (lambda v: v)
    flo, fhi = fwd(lo), fwd(hi)
    gap = min_gap * (fhi - flo)
    labs = sorted(labs)  # by y
    ys = [fwd(y) for y, _, _ in labs]
    for k in range(1, len(ys)):            # push up
        ys[k] = max(ys[k], ys[k - 1] + gap)
    over = ys[-1] - (fhi - gap / 2)
    if over > 0:                           # shift the stack down if it ran off the top
        ys = [y - over for y in ys]
    for k in range(len(ys) - 2, -1, -1):   # and keep the order after shifting
        ys[k] = min(ys[k], ys[k + 1] - gap)
    for (y0, x0, name), y in zip(labs, ys):
        ax.annotate(name, xy=(x0, y0), xytext=(x0 + 0.28, inv(y)), textcoords="data", va="center",
                    fontsize=9, color=INK,
                    arrowprops=dict(arrowstyle="-", color="#9e9e9e", lw=0.7, shrinkA=0, shrinkB=4))
    ax.set_ylim(lo, hi)


def figure1(df):
    rows, missing, end_labels = [], set(), {}
    fig, axes = plt.subplots(2, 4, figsize=(13, 6.2), sharey="row")
    cols = [(d, f) for d in DATASETS for f in FAMILIES]
    for j, (ds, fam) in enumerate(cols):
        levels = FAMILIES[fam]
        for i, metric in enumerate(["lpips", "psnr"]):
            ax = axes[i, j]
            for m in MODELS:
                xs, ys, es = [], [], []
                for k, (cond, _) in enumerate(levels):
                    sub = df[(df.model == m) & (df.dataset == ds) & (df.condition == cond)]
                    if sub.empty:
                        missing.add(f"{m}/{ds}/{cond}")
                        continue
                    mu, half, n = mean_ci(sub[metric])
                    xs.append(k); ys.append(mu); es.append(half)
                    if i == 0:  # record each cell once, with all three metrics
                        for met in ["psnr", "ssim", "lpips"]:
                            mu2, h2, _ = mean_ci(sub[met])
                            rows.append({"model": m, "dataset": ds, "condition": cond, "metric": met,
                                         "mean": mu2, "ci95_half": h2, "n": n})
                if not xs:
                    continue
                ax.errorbar(xs, ys, yerr=es, color=COLOR[m], marker=MARKER[m], markersize=6,
                            linewidth=2, capsize=0, elinewidth=1.2, label=NICE[m],
                            markeredgecolor="white", markeredgewidth=1.2, zorder=3)
                if j == len(cols) - 1:  # direct end labels on the last column only
                    end_labels.setdefault(i, []).append((ys[-1], xs[-1], NICE[m]))
            ax.set_xticks(range(len(levels)), [lab for _, lab in levels], fontsize=9, color=INK2)
            ax.set_xlim(-0.3, len(levels) - 1 + (1.15 if j == len(cols) - 1 else 0.3))
            ax.grid(axis="y", color=GRID, linewidth=0.8)
            ax.set_axisbelow(True)
            for s in ["top", "right"]:
                ax.spines[s].set_visible(False)
            for s in ["left", "bottom"]:
                ax.spines[s].set_color("#bdbdbd")
            ax.tick_params(colors=INK2, labelsize=9)
            if i == 0:
                ax.set_title(f"{NICE[ds]} · {FAMILY_TITLE[fam]}", fontsize=10.5, color=INK, loc="left")
            if j == 0:
                ax.set_ylabel("LPIPS (lower is better)" if metric == "lpips" else "PSNR, dB (higher is better)",
                              fontsize=9.5, color=INK)
    for i, labs in end_labels.items():
        place_end_labels(axes[i, len(cols) - 1], labs)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=3, frameon=False, fontsize=9.5,
               bbox_to_anchor=(0.99, 1.0))
    fig.suptitle("E3: degradation robustness (4×, mean over images, bars = 95% CI)",
                 x=0.01, ha="left", fontsize=12, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.96), h_pad=1.5)
    FIG_DIR.mkdir(exist_ok=True)
    for ext in ["png", "pdf"]:
        fig.savefig(FIG_DIR / f"fig1_e3_curves.{ext}", dpi=200)
    plt.close(fig)
    pd.DataFrame(rows).to_csv(ROOT / "results" / "e3_summary.csv", index=False)
    print(f"[plot_e3] Figure 1 -> {FIG_DIR / 'fig1_e3_curves.png'} (+ .pdf), table view results/e3_summary.csv")
    return missing


# --------------------------------------------------------------------------- H2 table
def h2_table(df):
    rng = np.random.default_rng(0)
    out = ["## E3 means (PSNR / SSIM / LPIPS)\n",
           "| Dataset | Condition | " + " | ".join(NICE[m] for m in MODELS) + " |",
           "|---|---|" + "---|" * len(MODELS)]
    conds = ["clean"] + [c for f in FAMILIES.values() for c, _ in f[1:]]
    for ds in DATASETS:
        for c in conds:
            cells = []
            for m in MODELS:
                s = df[(df.model == m) & (df.dataset == ds) & (df.condition == c)]
                cells.append("–" if s.empty else
                             f"{s.psnr.mean():.2f} / {s.ssim.mean():.4f} / {s.lpips.mean():.4f}")
            out.append(f"| {NICE[ds]} | {c} | " + " | ".join(cells) + " |")

    out += ["\n## H2: does SRGAN's LPIPS degrade faster than SRResNet's?\n",
            "Per image: dLPIPS = LPIPS(condition) − LPIPS(clean). Diff = dLPIPS(SRGAN) − dLPIPS(SRResNet); "
            "H2 predicts Diff > 0. CI: bootstrap over images (10,000 resamples, seed 0). "
            "p: two-sided Wilcoxon signed-rank on the per-image Diff.\n",
            "| Dataset | Condition | n | dLPIPS SRResNet | dLPIPS SRGAN | Diff [95% CI] | p | SRGAN worse on % images |",
            "|---|---|---|---|---|---|---|---|"]
    for ds in DATASETS:
        for c in conds[1:]:
            piv = {}
            for m in ["srresnet", "srgan"]:
                a = df[(df.model == m) & (df.dataset == ds) & (df.condition == c)].set_index("image").lpips
                b = df[(df.model == m) & (df.dataset == ds) & (df.condition == "clean")].set_index("image").lpips
                piv[m] = (a - b).dropna()
            common = piv["srresnet"].index.intersection(piv["srgan"].index)
            if len(common) < 2:
                out.append(f"| {NICE[ds]} | {c} | 0 | – | – | missing clean or condition rows | – | – |")
                continue
            d_res, d_gan = piv["srresnet"][common].values, piv["srgan"][common].values
            diff = d_gan - d_res
            boots = rng.choice(diff, size=(10000, len(diff)), replace=True).mean(axis=1)
            lo, hi = np.percentile(boots, [2.5, 97.5])
            p = stats.wilcoxon(diff).pvalue if np.any(diff != 0) else 1.0
            out.append(f"| {NICE[ds]} | {c} | {len(diff)} | {d_res.mean():+.4f} | {d_gan.mean():+.4f} | "
                       f"{diff.mean():+.4f} [{lo:+.4f}, {hi:+.4f}] | {p:.2g} | {100 * np.mean(diff > 0):.0f}% |")
    path = ROOT / "results" / "table_e3.md"
    path.write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"[plot_e3] tables -> {path}")
    print("\n".join(out[-(2 + len(DATASETS) * (len(conds) - 1)):]))


# --------------------------------------------------------------------------- Figure 2
def load_arr(p):
    with Image.open(p) as im:
        return np.asarray(im.convert("RGB"))


def best_crop(gan, res, hr, size):
    """Top-left of the size x size window where SRGAN's error exceeds SRResNet's the most:
    mean over the window of |SRGAN-HR| - |SRResNet-HR| (integral image)."""
    g, r, h = (x.astype(np.float64) for x in (gan, res, hr))
    d = (np.abs(g - h) - np.abs(r - h)).mean(axis=2)
    ii = np.pad(d.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    s = ii[size:, size:] - ii[:-size, size:] - ii[size:, :-size] + ii[:-size, :-size]
    stride = 4  # keep the LR crop aligned: top-left on a multiple of 4
    s = s[::stride, ::stride]
    y, x = np.unravel_index(np.argmax(s), s.shape)
    return y * stride, x * stride


def figure2(df, crop=96):
    conds = ["noise20", "jpeg20"]
    cols = ["LR (input)", "Bicubic", "SRResNet", "SRGAN", "HR"]
    picks = [(ds, c) for c in conds for ds in DATASETS]
    fig, axes = plt.subplots(len(picks), len(cols), figsize=(2.1 * len(cols), 2.3 * len(picks)))
    for r, (ds, c) in enumerate(picks):
        a = df[(df.model == "srgan") & (df.dataset == ds) & (df.condition == c)].set_index("image").lpips
        b = df[(df.model == "srresnet") & (df.dataset == ds) & (df.condition == c)].set_index("image").lpips
        gap = (a - b).dropna()
        if gap.empty:
            print(f"[plot_e3] Figure 2: no metrics for {ds}/{c}, row left empty")
            continue
        img = gap.idxmax()
        name = f"{img}.png"
        paths = {"srgan": sr_dir("srgan", ds, c) / name, "srresnet": sr_dir("srresnet", ds, c) / name,
                 "bicubic": sr_dir("bicubic", ds, c) / name, "hr": hr_dir(ds) / name, "lr": lr_dir(ds, c) / name}
        if not all(p.exists() for p in paths.values()):
            print(f"[plot_e3] Figure 2: missing files for {ds}/{c}/{img}: "
                  f"{[str(p) for p in paths.values() if not p.exists()]}")
            continue
        arr = {k: load_arr(p) for k, p in paths.items()}
        y, x = best_crop(arr["srgan"], arr["srresnet"], arr["hr"], crop)
        lr_crop = arr["lr"][y // 4:(y + crop) // 4, x // 4:(x + crop) // 4]
        tiles = [np.repeat(np.repeat(lr_crop, 4, 0), 4, 1)] + \
                [arr[k][y:y + crop, x:x + crop] for k in ["bicubic", "srresnet", "srgan", "hr"]]
        lp = {m: df[(df.model == m) & (df.dataset == ds) & (df.condition == c) & (df.image == img)].lpips
              for m in ["bicubic", "srresnet", "srgan"]}
        for k, (t, title) in enumerate(zip(tiles, cols)):
            ax = axes[r, k]
            ax.imshow(t, interpolation="nearest")
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if r == 0:
                ax.set_title(title, fontsize=10, color=INK)
            m = {1: "bicubic", 2: "srresnet", 3: "srgan"}.get(k)
            if m is not None and not lp[m].empty:
                ax.set_xlabel(f"LPIPS {lp[m].iloc[0]:.3f}", fontsize=8.5, color=INK2)
        axes[r, 0].set_ylabel(f"{NICE[ds]}\n{c}\n{img}", fontsize=8.5, color=INK, rotation=0,
                              ha="right", va="center", labelpad=10)
    fig.suptitle("E3 examples: image with the largest LPIPS(SRGAN) − LPIPS(SRResNet); "
                 "96×96 crop where SRGAN's error exceeds SRResNet's most",
                 x=0.01, ha="left", fontsize=10, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(FIG_DIR / "fig2_e3_examples.png", dpi=200)
    plt.close(fig)
    print(f"[plot_e3] Figure 2 -> {FIG_DIR / 'fig2_e3_examples.png'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-fig2", action="store_true")
    args = ap.parse_args()

    df = load()
    missing = figure1(df)
    h2_table(df)
    if not args.no_fig2:
        figure2(df)
    clean_missing = sorted(x for x in missing if x.endswith("/clean"))
    other_missing = sorted(x for x in missing if not x.endswith("/clean"))
    if clean_missing:
        print("\n[plot_e3] WARNING: clean (E1) rows missing, curves start at level 1 and dLPIPS can't be "
              "computed for:\n    " + "\n    ".join(clean_missing) +
              "\n  -> run E1 clean first, e.g.  python run_sr.py --model srgan --dataset urban100 "
              "--condition clean  then eval.py with the same arguments")
    if other_missing:
        print("[plot_e3] WARNING: missing E3 runs:\n    " + "\n    ".join(other_missing))
        sys.exit(1)


if __name__ == "__main__":
    main()
