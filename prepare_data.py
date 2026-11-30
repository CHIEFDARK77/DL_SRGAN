"""
prepare_data.py  (Person B, task B1)

For every dataset:
  1. load each HR image, convert to RGB
  2. crop right/bottom edges so width and height are divisible by SCALE (4)
  3. save to data/hr/<dataset>/<image>.png
  4. downsample by SCALE with sr_common.bicubic_resize (the project's one resize function)
  5. save to data/lr/<dataset>/clean/<image>.png

Expected raw layout (anything nested inside is fine, it is searched recursively):
  raw/set5/...  raw/set14/...  raw/bsd100/...  raw/urban100/...  raw/manga109/...

Many benchmark packs ship HR and LR together (e.g. "img_001_SRF_4_HR.png" and
"img_001_SRF_4_LR.png"). We only use the HR files and generate LR ourselves, so
every LR image in the project comes from one resize function.

Usage (from the repo root):
  python prepare_data.py
  python prepare_data.py --datasets set5 set14
  python prepare_data.py --raw_root D:/somewhere/raw
"""

import argparse
import csv
import re
import sys
from pathlib import Path

import PIL
from PIL import Image

# Shared names, paths and THE resize function, so LR generation matches run_sr.py's bicubic baseline
from sr_common import DATASETS, RESIZE_FUNCTION, ROOT, SCALE, bicubic_resize, hr_dir, lr_dir

EXPECTED_COUNTS = {"set5": 5, "set14": 14, "bsd100": 100, "urban100": 100, "manga109": 109}
IMG_EXTS = {".png", ".bmp", ".jpg", ".jpeg", ".tif", ".tiff"}

# Files that are LR (or other-scale) versions shipped with some benchmark packs -> skip
LR_PATTERN = re.compile(r"(_lr|_lr_|lrbi|x[234]$|_x[234]_)", re.IGNORECASE)
# Suffixes to strip from HR file names so names are clean, e.g. img_001_SRF_4_HR -> img_001
HR_SUFFIX = re.compile(r"(_SRF_\d+)?_HR$", re.IGNORECASE)


def find_hr_images(raw_dir: Path):
    files = []
    for p in sorted(raw_dir.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in IMG_EXTS:
            continue
        stem = p.stem
        # skip anything that looks like an LR / downscaled copy
        if LR_PATTERN.search(stem) and not stem.upper().endswith("_HR"):
            continue
        # skip files inside folders named like LR / LRbicx4 / x4
        if any(re.fullmatch(r"(lr.*|x[234]|lr_bicubic)", part, re.IGNORECASE) for part in p.parent.parts):
            continue
        files.append(p)
    return files


def clean_name(stem: str) -> str:
    return HR_SUFFIX.sub("", stem)


def process_dataset(name: str, raw_root: Path, manifest_rows: list):
    raw_dir = raw_root / name
    if not raw_dir.is_dir():
        print(f"[{name}] SKIP: {raw_dir} not found")
        return

    hr_out = hr_dir(name)
    lr_out = lr_dir(name, "clean")
    hr_out.mkdir(parents=True, exist_ok=True)
    lr_out.mkdir(parents=True, exist_ok=True)

    files = find_hr_images(raw_dir)
    seen = set()
    n_gray, n_cropped = 0, 0

    for src in files:
        out_name = clean_name(src.stem)
        if out_name in seen:
            print(f"[{name}] WARNING: duplicate name {out_name} from {src}, skipping")
            continue
        seen.add(out_name)

        img = Image.open(src)
        orig_mode = img.mode
        if orig_mode in ("L", "LA", "I", "I;16"):
            n_gray += 1
        if orig_mode != "RGB":
            img = img.convert("RGB")  # grayscale -> 3 identical channels; RGBA -> alpha dropped

        w, h = img.size
        w4, h4 = w - w % SCALE, h - h % SCALE
        if (w4, h4) != (w, h):
            n_cropped += 1
            img = img.crop((0, 0, w4, h4))  # crop right and bottom edges

        lr = bicubic_resize(img, (w4 // SCALE, h4 // SCALE))

        img.save(hr_out / f"{out_name}.png")
        lr.save(lr_out / f"{out_name}.png")

        manifest_rows.append({
            "dataset": name, "image": out_name, "source": str(src),
            "orig_mode": orig_mode, "orig_w": w, "orig_h": h,
            "hr_w": w4, "hr_h": h4, "lr_w": lr.size[0], "lr_h": lr.size[1],
        })

    n = len(seen)
    exp = EXPECTED_COUNTS.get(name)
    flag = "" if exp is None or n == exp else f"  <-- expected {exp}, CHECK!"
    print(f"[{name}] {n} images | cropped to /4: {n_cropped} | grayscale->RGB: {n_gray}{flag}")


def verify(datasets):
    """Every HR has a matching LR with exactly 1/4 the size."""
    ok = True
    for name in datasets:
        hdir, ldir = hr_dir(name), lr_dir(name, "clean")
        if not hdir.is_dir():
            continue
        hr_names = {p.name for p in hdir.glob("*.png")}
        lr_names = {p.name for p in ldir.glob("*.png")}
        if hr_names != lr_names:
            ok = False
            print(f"[verify] {name}: HR/LR file names differ: "
                  f"only HR={sorted(hr_names - lr_names)[:5]} only LR={sorted(lr_names - hr_names)[:5]}")
        for fn in sorted(hr_names & lr_names):
            hw, hh = Image.open(hdir / fn).size
            lw, lh = Image.open(ldir / fn).size
            if hw % SCALE or hh % SCALE or (lw * SCALE, lh * SCALE) != (hw, hh):
                ok = False
                print(f"[verify] {name}/{fn}: HR {hw}x{hh} vs LR {lw}x{lh} mismatch")
    print("[verify] ALL OK" if ok else "[verify] PROBLEMS FOUND (see above)")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw_root", default=str(ROOT / "raw"), help="folder with raw/<dataset>/ subfolders")
    ap.add_argument("--datasets", nargs="+", default=DATASETS, choices=DATASETS)
    args = ap.parse_args()

    raw_root = Path(args.raw_root)
    print(f"Pillow {PIL.__version__} | resize: {RESIZE_FUNCTION} | scale x{SCALE}")

    rows = []
    for name in args.datasets:
        process_dataset(name, raw_root, rows)

    if rows:
        manifest = ROOT / "data" / "manifest.csv"
        with open(manifest, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"Wrote {manifest} ({len(rows)} rows)")

    sys.exit(0 if verify(args.datasets) else 1)


if __name__ == "__main__":
    main()
