"""eval.py  (Person B, task B2) - one shared evaluation script for every condition.

    python eval.py --model srgan --dataset set5 --condition clean
    python eval.py --sanity --dataset set5        # HR vs itself: PSNR inf, SSIM 1, LPIPS 0

For every SR image in outputs/sr/<model>/<dataset>/<condition>/ it loads the HR
image with the same name from data/hr/<dataset>/ and computes:

  psnr, ssim : Y channel (Y = 16 + 65.481R + 128.553G + 24.966B, R,G,B in [0,1]),
               4-px border cropped from both images, data range 255.
               Y is kept as float (not rounded to uint8).
               SSIM = skimage structural_similarity with the original Wang et al.
               settings: 11x11 Gaussian window, sigma 1.5, population covariance.
  lpips      : lpips.LPIPS(net='alex'), RGB in [0,1] with normalize=True,
               full image, not cropped.
  lap_ratio  : var(Laplacian(gray SR)) / var(Laplacian(gray HR)), full image
               (task B6; cheap, so always computed). >1 = more high-frequency
               energy than the original.

Rows go to results/metrics.csv (columns: model, dataset, condition, image, psnr,
ssim, lpips, lap_ratio). Re-running a (model, dataset, condition) REPLACES its old
rows, so the file never holds duplicates.
"""
import argparse
import csv
import math
import os
import sys
import tempfile
import time

import cv2
import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity

from sr_common import CONDITIONS, DATASETS, MODELS, ROOT, SCALE, hr_dir, sr_dir

BORDER = SCALE  # 4-px border crop, as in the paper
METRICS_CSV = ROOT / "results" / "metrics.csv"
FIELDS = ["model", "dataset", "condition", "image", "psnr", "ssim", "lpips", "lap_ratio"]


# --------------------------------------------------------------------------- metrics
def load_rgb_uint8(path) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


def rgb_to_y(rgb_uint8: np.ndarray) -> np.ndarray:
    """ITU-R BT.601 luma, MATLAB rgb2ycbcr convention, float64 in [16, 235]."""
    x = rgb_uint8.astype(np.float64) / 255.0
    return 16.0 + 65.481 * x[..., 0] + 128.553 * x[..., 1] + 24.966 * x[..., 2]


def crop_border(a: np.ndarray, b: int = BORDER) -> np.ndarray:
    return a[b:-b, b:-b] if b > 0 else a


def psnr_y(y_sr: np.ndarray, y_hr: np.ndarray) -> float:
    mse = np.mean((y_sr - y_hr) ** 2)
    return math.inf if mse == 0 else 10.0 * math.log10(255.0 ** 2 / mse)


def ssim_y(y_sr: np.ndarray, y_hr: np.ndarray) -> float:
    return float(structural_similarity(
        y_hr, y_sr, data_range=255.0,
        gaussian_weights=True, sigma=1.5, use_sample_covariance=False))


def lap_var(rgb_uint8: np.ndarray) -> float:
    gray = cv2.cvtColor(rgb_uint8, cv2.COLOR_RGB2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


class LPIPSMetric:
    def __init__(self, device: str):
        import lpips
        import torch
        self.torch = torch
        self.device = torch.device(device)
        self.net = lpips.LPIPS(net="alex", verbose=False).eval().to(self.device)
        from importlib.metadata import version
        self.version = version("lpips")

    def _to_tensor(self, rgb_uint8):
        t = self.torch.from_numpy(rgb_uint8.astype(np.float32) / 255.0)
        return t.permute(2, 0, 1).unsqueeze(0)  # [1,3,H,W] in [0,1]

    def __call__(self, sr_uint8, hr_uint8) -> float:
        torch = self.torch
        sr, hr = self._to_tensor(sr_uint8), self._to_tensor(hr_uint8)
        with torch.no_grad():
            try:
                d = self.net(sr.to(self.device), hr.to(self.device), normalize=True)
            except torch.cuda.OutOfMemoryError:  # big Manga109 pages
                torch.cuda.empty_cache()
                self.net.to("cpu")
                d = self.net(sr, hr, normalize=True)
                self.net.to(self.device)
        return float(d.item())


def evaluate_pair(sr: np.ndarray, hr: np.ndarray, lpips_fn) -> dict:
    if sr.shape != hr.shape:
        raise ValueError(f"size mismatch: SR {sr.shape} vs HR {hr.shape}")
    y_sr, y_hr = crop_border(rgb_to_y(sr)), crop_border(rgb_to_y(hr))
    return {
        "psnr": psnr_y(y_sr, y_hr),
        "ssim": ssim_y(y_sr, y_hr),
        "lpips": lpips_fn(sr, hr) if lpips_fn else float("nan"),
        "lap_ratio": lap_var(sr) / max(lap_var(hr), 1e-12),
    }


# --------------------------------------------------------------------------- csv
def write_rows(new_rows, key):
    """Replace rows of this (model, dataset, condition) and write atomically."""
    METRICS_CSV.parent.mkdir(parents=True, exist_ok=True)
    kept = []
    if METRICS_CSV.exists():
        with open(METRICS_CSV, newline="") as f:
            kept = [r for r in csv.DictReader(f)
                    if (r["model"], r["dataset"], r["condition"]) != key]
    fd, tmp = tempfile.mkstemp(dir=METRICS_CSV.parent, suffix=".csv")
    with os.fdopen(fd, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(kept)
        w.writerows(new_rows)
    os.replace(tmp, METRICS_CSV)
    return len(kept)


def fmt(v):
    return "inf" if math.isinf(v) else ("" if math.isnan(v) else f"{v:.6f}")


# --------------------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", choices=MODELS)
    p.add_argument("--dataset", required=True, choices=DATASETS)
    p.add_argument("--condition", default="clean", choices=CONDITIONS)
    p.add_argument("--device", default=None, help="cuda / cpu (default: cuda if available)")
    p.add_argument("--no-lpips", action="store_true", help="skip LPIPS (quick checks only)")
    p.add_argument("--sanity", action="store_true", help="compare HR with itself; nothing is written")
    args = p.parse_args()
    if not args.sanity and not args.model:
        p.error("--model is required unless --sanity")

    lpips_fn = None
    if not args.no_lpips:
        import torch
        device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
        lpips_fn = LPIPSMetric(device)
        print(f"[eval] LPIPS alex, lpips {lpips_fn.version}, device {device}")

    hdir = hr_dir(args.dataset)
    in_dir = hdir if args.sanity else sr_dir(args.model, args.dataset, args.condition)
    files = sorted(in_dir.glob("*.png"))
    if not files:
        sys.exit(f"[eval] no PNGs in {in_dir}")

    rows, t0 = [], time.time()
    for f in files:
        hr_path = hdir / f.name
        if not hr_path.exists():
            sys.exit(f"[eval] HR missing for {f.name}: {hr_path}")
        m = evaluate_pair(load_rgb_uint8(f), load_rgb_uint8(hr_path), lpips_fn)
        rows.append({"model": args.model or "hr", "dataset": args.dataset,
                     "condition": args.condition, "image": f.stem,
                     **{k: fmt(v) for k, v in m.items()}})
        print(f"[eval] {f.stem:30s} PSNR {m['psnr']:7.3f}  SSIM {m['ssim']:.4f}  "
              f"LPIPS {m['lpips']:.4f}  lap {m['lap_ratio']:.3f}", flush=True)

    def mean(k):
        vals = [float(r[k]) for r in rows if r[k] not in ("",)]
        return float(np.mean(vals)) if vals else float("nan")

    tag = "sanity HR-vs-HR" if args.sanity else f"{args.model}/{args.dataset}/{args.condition}"
    print(f"[eval] {tag}: n={len(rows)}  PSNR {mean('psnr'):.3f}  SSIM {mean('ssim'):.4f}  "
          f"LPIPS {mean('lpips'):.4f}  lap_ratio {mean('lap_ratio'):.3f}  ({time.time() - t0:.1f}s)")

    if args.sanity:
        ok = all(math.isinf(float(r["psnr"])) and abs(float(r["ssim"]) - 1) < 1e-9 and
                 (r["lpips"] == "" or abs(float(r["lpips"])) < 1e-6) for r in rows)
        print("[eval] SANITY PASS" if ok else "[eval] SANITY FAIL")
        sys.exit(0 if ok else 1)

    n_kept = write_rows(rows, (args.model, args.dataset, args.condition))
    print(f"[eval] wrote {len(rows)} rows to {METRICS_CSV} ({n_kept} other rows kept)")


if __name__ == "__main__":
    main()
