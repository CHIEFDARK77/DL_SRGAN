"""select_failures.py  (Person A, task A4) - pick failure cases by metric and make crop strips.

    python select_failures.py                       # clean, noise20, jpeg20 on urban100 + manga109
    python select_failures.py --k 15 --conditions clean
    python select_failures.py --zoom 3

Selection is by metric only, never by eye. For every (dataset, condition):
  dLPIPS = LPIPS(SRGAN) - LPIPS(SRResNet)   (> 0: SRGAN looks worse to LPIPS)
  dPSNR  = PSNR(SRGAN)  - PSNR(SRResNet)
and the K images with the LARGEST dLPIPS are selected (where SRGAN does worst relative
to SRResNet). Ties are broken by the smaller dPSNR.

For each selected image, the 128x128 window with the largest mean SRGAN error |SR - HR|
(mean over RGB, 4-px border excluded as in eval.py) is cropped from every model and saved
as one strip:   HR | Bicubic | SRResNet | SRGAN | SRGAN error map
The error map uses one fixed scale for every strip (0 .. --err-max grey levels, inferno),
so strips can be compared with each other.

Writes
  figures/failures/<dataset>_<condition>/<rank>_<image>.png   the strips
  results/failures.csv                                        selected images, deltas, crop box
  results/failure_tags_A.csv, results/failure_tags_B.csv      blank tagging sheets, one per
      person, so tagging is independent (plan A4/B7). Existing sheets are NEVER overwritten;
      new rows are appended for selections that are not in them yet.
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib import colormaps
from PIL import Image, ImageDraw, ImageFont

from sr_common import ROOT, SCALE, hr_dir, sr_dir

CATEGORIES = [
    "distorted_regular_patterns",   # aliasing, moire
    "broken_straight_lines",
    "invented_texture_flat_regions",
    "amplified_noise",
    "jpeg_blocking_as_texture",
    "text_in_image",
    "other",
]
STRIP_MODELS = [("hr", "HR"), ("bicubic", "Bicubic"), ("srresnet", "SRResNet"), ("srgan", "SRGAN")]
BORDER = SCALE  # same 4-px crop as eval.py


def load(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"))


def worst_window(sr: np.ndarray, hr: np.ndarray, size: int):
    """Top-left (x, y) of the size x size window with the largest mean |SR - HR|."""
    err = np.abs(sr.astype(np.float64) - hr.astype(np.float64)).mean(axis=2)
    h, w = err.shape
    inner = err[BORDER:h - BORDER, BORDER:w - BORDER]
    s = min(size, *inner.shape)
    ii = np.pad(inner.cumsum(0).cumsum(1), ((1, 0), (1, 0)))  # integral image
    sums = ii[s:, s:] - ii[:-s, s:] - ii[s:, :-s] + ii[:-s, :-s]
    y, x = np.unravel_index(np.argmax(sums), sums.shape)
    return int(x) + BORDER, int(y) + BORDER, s, err


def make_strip(images: dict, err: np.ndarray, box, zoom: int, err_max: float, title: str) -> Image.Image:
    x, y, s = box
    tiles = [(label, Image.fromarray(images[m][y:y + s, x:x + s])) for m, label in STRIP_MODELS]
    e = np.clip(err[y:y + s, x:x + s] / err_max, 0, 1)
    emap = (colormaps["inferno"](e)[..., :3] * 255).astype(np.uint8)
    tiles.append((f"SRGAN |err| (0-{err_max:g})", Image.fromarray(emap)))

    font = ImageFont.load_default(size=14)
    t = s * zoom
    head, lab = 22, 20
    sheet = Image.new("RGB", (t * len(tiles), head + lab + t), "white")
    d = ImageDraw.Draw(sheet)
    d.text((4, 3), title, fill="black", font=font)
    for i, (label, tile) in enumerate(tiles):
        sheet.paste(tile.resize((t, t), Image.NEAREST), (i * t, head + lab))
        d.text((i * t + 4, head + 2), label, fill="black", font=font)
    return sheet


def update_tag_sheet(path: Path, selected: pd.DataFrame):
    """Append rows for new selections; never touch existing tags."""
    key = lambda r: (r["dataset"], r["condition"], r["image"])
    rows, seen = [], set()
    if path.exists():
        with open(path, newline="") as f:
            rows = list(csv.DictReader(f))
        seen = {key(r) for r in rows}
    fields = ["dataset", "condition", "rank", "image", "strip", *CATEGORIES, "notes"]
    added = 0
    for r in selected.to_dict("records"):
        if key(r) in seen:
            continue
        rows.append({"dataset": r["dataset"], "condition": r["condition"], "rank": r["rank"],
                     "image": r["image"], "strip": r["strip"], **{c: "" for c in CATEGORIES}, "notes": ""})
        added += 1
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    return added, len(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", default="results/metrics.csv")
    ap.add_argument("--datasets", nargs="+", default=["urban100", "manga109"])
    ap.add_argument("--conditions", nargs="+", default=["clean", "noise20", "jpeg20"])
    ap.add_argument("--k", type=int, default=12, help="images per (dataset, condition); plan: 10-15")
    ap.add_argument("--crop", type=int, default=128)
    ap.add_argument("--zoom", type=int, default=2, help="nearest-neighbour enlargement of each tile")
    ap.add_argument("--err-max", type=float, default=64.0, help="error-map colour scale, grey levels")
    args = ap.parse_args()

    df = pd.read_csv(ROOT / args.csv)
    df = df.drop_duplicates(["model", "dataset", "condition", "image"], keep="last")
    out_rows, missing = [], []
    for d in args.datasets:
        for c in args.conditions:
            sub = df[(df.dataset == d) & (df.condition == c)]
            w = sub.pivot(index="image", columns="model", values=["psnr", "lpips"])
            if not {"srgan", "srresnet"} <= set(sub.model):
                missing.append(f"{d}/{c}")
                continue
            w = w.dropna(subset=[("lpips", "srgan"), ("lpips", "srresnet")])
            sel = pd.DataFrame({
                "dataset": d, "condition": c, "image": w.index,
                "dlpips": w["lpips"]["srgan"] - w["lpips"]["srresnet"],
                "dpsnr": w["psnr"]["srgan"] - w["psnr"]["srresnet"],
                "lpips_srgan": w["lpips"]["srgan"], "lpips_srresnet": w["lpips"]["srresnet"],
                "psnr_srgan": w["psnr"]["srgan"], "psnr_srresnet": w["psnr"]["srresnet"],
            }).sort_values(["dlpips", "dpsnr"], ascending=[False, True]).head(args.k)
            sel.insert(2, "rank", range(1, len(sel) + 1))
            n_pos = int((w["lpips"]["srgan"] > w["lpips"]["srresnet"]).sum())
            print(f"[failures] {d}/{c}: {len(w)} images, SRGAN worse LPIPS on {n_pos}; "
                  f"selected {len(sel)} (dLPIPS {sel.dlpips.min():+.4f} .. {sel.dlpips.max():+.4f})")

            strip_dir = ROOT / "figures" / "failures" / f"{d}_{c}"
            strip_dir.mkdir(parents=True, exist_ok=True)
            for r in sel.to_dict("records"):
                name = f"{r['image']}.png"
                imgs = {"hr": load(hr_dir(d) / name)}
                for m in ("bicubic", "srresnet", "srgan"):
                    p = sr_dir(m, d, c) / name
                    if not p.exists():
                        sys.exit(f"[failures] missing SR output {p}; run run_sr.py for {m}/{d}/{c}")
                    imgs[m] = load(p)
                    if imgs[m].shape != imgs["hr"].shape:
                        sys.exit(f"[failures] size mismatch {p}")
                x, y, s, err = worst_window(imgs["srgan"], imgs["hr"], args.crop)
                title = (f"{d}/{c} #{r['rank']} {r['image']}   dLPIPS {r['dlpips']:+.4f}   "
                         f"dPSNR {r['dpsnr']:+.2f} dB   crop x={x} y={y}")
                strip = make_strip(imgs, err, (x, y, s), args.zoom, args.err_max, title)
                out = strip_dir / f"{r['rank']:02d}_{r['image']}.png"
                strip.save(out)
                out_rows.append({**r, "crop_x": x, "crop_y": y, "crop_size": s,
                                 "crop_mean_err": float(err[y:y + s, x:x + s].mean()),
                                 "strip": str(out.relative_to(ROOT))})

    if not out_rows:
        sys.exit(f"[failures] nothing selected; missing: {', '.join(missing)}")
    res = pd.DataFrame(out_rows)
    (ROOT / "results").mkdir(exist_ok=True)
    res.to_csv(ROOT / "results" / "failures.csv", index=False, float_format="%.6f")
    print(f"[failures] {len(res)} strips -> figures/failures/, list -> results/failures.csv")
    for who in ("A", "B"):
        added, total = update_tag_sheet(ROOT / "results" / f"failure_tags_{who}.csv", res)
        print(f"[failures] results/failure_tags_{who}.csv: +{added} new rows ({total} total)")
    if missing:
        print(f"[failures] WARNING: no SRGAN/SRResNet metrics for {', '.join(missing)} (skipped)")


if __name__ == "__main__":
    main()
