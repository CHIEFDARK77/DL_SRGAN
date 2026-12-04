"""lap_ratio.py  (Person B, task B6, optional) - does SRGAN turn degradations into extra texture?

    python lap_ratio.py

lap_ratio = var(Laplacian(gray SR)) / var(Laplacian(gray HR)), computed per image by eval.py.
1 = as much high-frequency energy as the ground truth, >1 = extra (sharpened noise / invented
texture), <1 = too smooth. Ratios are averaged on the log scale (geometric mean), with a 95%
t-interval on mean(log ratio).

Writes
  figures/fig_b6_lap_ratio.{png,pdf}   geometric-mean lap_ratio vs degradation level, same layout
                                       as Figure 1 (dataset x family), log y-axis, dashed line at 1
  results/table_b6_lap_ratio.md        (a) geometric means per cell
                                       (b) mechanism check per (dataset, condition): per image,
                                           log(lap SRGAN / lap SRResNet) vs LPIPS(SRGAN) - LPIPS(SRResNet),
                                           Spearman rho + p. Positive rho = where SRGAN adds more
                                           high-frequency energy than SRResNet, it also loses more on LPIPS.
  results/b6_summary.csv               the plotted values (table view)
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd
from scipy import stats

from plot_e3 import (COLOR, DATASETS, FAMILIES, FAMILY_TITLE, FIG_DIR, GRID, INK, INK2, MARKER,
                     MODELS, NICE, ROOT, load, place_end_labels)


def geo_mean_ci(x):
    x = np.asarray(x, dtype=float)
    x = np.log(x[np.isfinite(x) & (x > 0)])
    n = len(x)
    if n < 2:
        return np.nan, np.nan, np.nan, n
    half = stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n)
    return np.exp(x.mean()), np.exp(x.mean() - half), np.exp(x.mean() + half), n


def figure(df):
    rows, end_labels = [], []
    cols = [(d, f) for d in DATASETS for f in FAMILIES]
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.6), sharey=True)
    for j, (ds, fam) in enumerate(cols):
        ax = axes[j]
        levels = FAMILIES[fam]
        for m in MODELS:
            xs, ys, lo, hi = [], [], [], []
            for k, (cond, _) in enumerate(levels):
                s = df[(df.model == m) & (df.dataset == ds) & (df.condition == cond)].lap_ratio
                if s.empty:
                    continue
                g, a, b, n = geo_mean_ci(s)
                xs.append(k); ys.append(g); lo.append(g - a); hi.append(b - g)
                rows.append({"model": m, "dataset": ds, "condition": cond, "geo_mean": g,
                             "ci95_lo": a, "ci95_hi": b, "n": n})
            if not xs:
                continue
            ax.errorbar(xs, ys, yerr=[lo, hi], color=COLOR[m], marker=MARKER[m], markersize=6,
                        linewidth=2, capsize=0, elinewidth=1.2, label=NICE[m],
                        markeredgecolor="white", markeredgewidth=1.2, zorder=3)
            if j == len(cols) - 1:
                end_labels.append((ys[-1], xs[-1], NICE[m]))
        ax.axhline(1.0, color="#7a7a7a", linestyle=(0, (4, 3)), linewidth=1, zorder=1)
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_xticks(range(len(levels)), [lab for _, lab in levels], fontsize=9, color=INK2)
        ax.set_xlim(-0.3, len(levels) - 1 + (1.15 if j == len(cols) - 1 else 0.3))
        ax.grid(axis="y", which="major", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for s in ["top", "right"]:
            ax.spines[s].set_visible(False)
        for s in ["left", "bottom"]:
            ax.spines[s].set_color("#bdbdbd")
        ax.tick_params(colors=INK2, labelsize=9)
        ax.set_title(f"{NICE[ds]} · {FAMILY_TITLE[fam]}", fontsize=10.5, color=INK, loc="left")
    axes[0].set_ylabel("Laplacian var., SR / HR\n(log; 1 = as in HR)", fontsize=9.5, color=INK)
    axes[0].annotate("same as HR", xy=(-0.25, 1.0), xytext=(0, 3), textcoords="offset points",
                     fontsize=8, color=INK2, va="bottom")
    fig.canvas.draw()
    place_end_labels(axes[-1], end_labels, min_gap=0.09)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=3, frameon=False, fontsize=9.5,
               bbox_to_anchor=(0.99, 1.0))
    fig.suptitle("B6: high-frequency energy relative to HR (geometric mean, bars = 95% CI)",
                 x=0.01, ha="left", fontsize=12, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    FIG_DIR.mkdir(exist_ok=True)
    for ext in ["png", "pdf"]:
        fig.savefig(FIG_DIR / f"fig_b6_lap_ratio.{ext}", dpi=200)
    plt.close(fig)
    pd.DataFrame(rows).to_csv(ROOT / "results" / "b6_summary.csv", index=False)
    print(f"[b6] figure -> {FIG_DIR / 'fig_b6_lap_ratio.png'} (+ .pdf), table view results/b6_summary.csv")
    return pd.DataFrame(rows)


def tables(df, summ):
    conds = ["clean"] + [c for f in FAMILIES.values() for c, _ in f[1:]]
    out = ["## (a) lap_ratio, geometric mean [95% CI]\n",
           "| Dataset | Condition | " + " | ".join(NICE[m] for m in MODELS) + " |",
           "|---|---|" + "---|" * len(MODELS)]
    for ds in DATASETS:
        for c in conds:
            cells = []
            for m in MODELS:
                r = summ[(summ.model == m) & (summ.dataset == ds) & (summ.condition == c)]
                cells.append("–" if r.empty else
                             f"{r.geo_mean.iloc[0]:.2f} [{r.ci95_lo.iloc[0]:.2f}, {r.ci95_hi.iloc[0]:.2f}]")
            out.append(f"| {NICE[ds]} | {c} | " + " | ".join(cells) + " |")

    out += ["\n## (b) Mechanism check: extra high-frequency energy vs LPIPS loss (SRGAN vs SRResNet)\n",
            "Per image: x = log(lap_ratio SRGAN / lap_ratio SRResNet), y = LPIPS(SRGAN) − LPIPS(SRResNet). "
            "Spearman rank correlation over images. Positive rho: images where SRGAN adds more "
            "high-frequency energy are the ones where it loses more on LPIPS.\n",
            "| Dataset | Condition | n | median lap SRGAN/SRResNet | rho | p |",
            "|---|---|---|---|---|---|"]
    for ds in DATASETS:
        for c in conds:
            g = df[(df.model == "srgan") & (df.dataset == ds) & (df.condition == c)].set_index("image")
            r = df[(df.model == "srresnet") & (df.dataset == ds) & (df.condition == c)].set_index("image")
            idx = g.index.intersection(r.index)
            if len(idx) < 3:
                out.append(f"| {NICE[ds]} | {c} | {len(idx)} | – | – | – |")
                continue
            x = np.log(g.lap_ratio[idx] / r.lap_ratio[idx])
            y = g.lpips[idx] - r.lpips[idx]
            rho, p = stats.spearmanr(x, y)
            out.append(f"| {NICE[ds]} | {c} | {len(idx)} | {np.exp(np.median(x)):.2f} | {rho:+.2f} | {p:.2g} |")
    path = ROOT / "results" / "table_b6_lap_ratio.md"
    path.write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"[b6] tables -> {path}\n")
    print("\n".join(out))


def main():
    df = load()
    if "lap_ratio" not in df.columns or df.lap_ratio.isna().all():
        raise SystemExit("[b6] metrics.csv has no lap_ratio values; re-run eval.py (current version)")
    n_missing = df.lap_ratio.isna().sum()
    if n_missing:
        print(f"[b6] WARNING: {n_missing} rows without lap_ratio (evaluated with an old eval.py?), skipped")
    summ = figure(df)
    tables(df, summ)


if __name__ == "__main__":
    main()
