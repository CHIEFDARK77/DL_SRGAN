"""degrade.py  (Person B, task B3) - make the degraded LR conditions for E3.

    python degrade.py                          # urban100 + manga109, all six conditions
    python degrade.py --datasets urban100      # one dataset
    python degrade.py --preview                # also save figures/degradation_preview_<dataset>.png

Starts from data/lr/<dataset>/clean/*.png and writes data/lr/<dataset>/<condition>/*.png
(same file names), so run_sr.py and eval.py work on every condition unchanged.

  noise5/10/20 : add i.i.d. Gaussian noise, sigma = 5/10/20 on the 0-255 scale, independently
                 per pixel and per RGB channel; clip to [0,255]; round to integers.
                 Seed rule: seed = zlib.crc32(f"{dataset}/{image}/sigma{sigma}"), fed to
                 numpy.random.default_rng(seed). Deterministic across machines and runs
                 (Python's built-in hash() is randomised per process, so it is not used).
  jpeg90/50/20 : encode the clean LR with Pillow's JPEG encoder (libjpeg) at quality 90/50/20,
                 4:2:0 chroma subsampling, no optimize/progressive, decode the bytes again
                 (identical to saving a .jpg file and reloading it), save as PNG.

After writing, prints the mean PSNR (RGB) of each condition against the clean LR, which
must decrease with severity.
"""
import argparse
import io
import zlib

import numpy as np
import PIL
from PIL import Image, ImageDraw, features

from sr_common import ROOT, lr_dir

NOISE = {"noise5": 5, "noise10": 10, "noise20": 20}
JPEG = {"jpeg90": 90, "jpeg50": 50, "jpeg20": 20}
JPEG_SUBSAMPLING = 2  # Pillow: 0 = 4:4:4, 1 = 4:2:2, 2 = 4:2:0
E3_DATASETS = ["urban100", "manga109"]


def noise_seed(dataset: str, image: str, sigma: int) -> int:
    return zlib.crc32(f"{dataset}/{image}/sigma{sigma}".encode())


def add_noise(img: np.ndarray, sigma: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    noisy = img.astype(np.float64) + rng.normal(0.0, sigma, size=img.shape)
    return np.clip(np.round(noisy), 0, 255).astype(np.uint8)


def jpeg_roundtrip(img: Image.Image, quality: int) -> Image.Image:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality, subsampling=JPEG_SUBSAMPLING,
             optimize=False, progressive=False)
    buf.seek(0)
    with Image.open(buf) as j:
        return j.convert("RGB")


def psnr_rgb(a: np.ndarray, b: np.ndarray) -> float:
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else 10 * np.log10(255.0 ** 2 / mse)


def degrade_dataset(dataset: str, conditions):
    clean_dir = lr_dir(dataset, "clean")
    files = sorted(clean_dir.glob("*.png"))
    if not files:
        raise SystemExit(f"[degrade] no PNGs in {clean_dir}; run prepare_data.py first")
    for c in conditions:
        lr_dir(dataset, c).mkdir(parents=True, exist_ok=True)

    psnrs = {c: [] for c in conditions}
    for f in files:
        with Image.open(f) as im:
            clean_img = im.convert("RGB")
        clean = np.asarray(clean_img)
        for c in conditions:
            if c in NOISE:
                out = add_noise(clean, NOISE[c], noise_seed(dataset, f.stem, NOISE[c]))
                Image.fromarray(out).save(lr_dir(dataset, c) / f.name)
            else:
                out_img = jpeg_roundtrip(clean_img, JPEG[c])
                out_img.save(lr_dir(dataset, c) / f.name)
                out = np.asarray(out_img)
            assert out.shape == clean.shape, f"{c}/{f.name}: shape changed"
            psnrs[c].append(psnr_rgb(out, clean))

    print(f"[degrade] {dataset}: {len(files)} images x {len(conditions)} conditions")
    for c in conditions:
        n_out = len(list(lr_dir(dataset, c).glob("*.png")))
        flag = "" if n_out == len(files) else f"  <-- {n_out} files, expected {len(files)}!"
        print(f"    {c:8s} mean PSNR vs clean LR: {np.mean(psnrs[c]):6.2f} dB{flag}")
    return files


def check_monotonic(dataset: str):
    """Severity must increase: PSNR vs clean must go down within each family."""
    ok = True
    for family in (list(NOISE), list(JPEG)):
        vals = []
        for c in family:
            d = lr_dir(dataset, c)
            p = [psnr_rgb(np.asarray(Image.open(x).convert("RGB")),
                          np.asarray(Image.open(lr_dir(dataset, "clean") / x.name).convert("RGB")))
                 for x in sorted(d.glob("*.png"))[:10]]
            vals.append(np.mean(p))
        if not all(a > b for a, b in zip(vals, vals[1:])):
            ok = False
            print(f"[degrade] WARNING {dataset}: {family} not getting worse: {vals}")
    return ok


def preview(dataset: str, files, crop: int = 64, zoom: int = 4):
    """One strip per dataset: clean | noise5 | noise10 | noise20 | jpeg90 | jpeg50 | jpeg20,
    centre crop of the first image, enlarged with nearest-neighbour so pixels stay visible."""
    f = files[0]
    conds = ["clean", *NOISE, *JPEG]
    tiles = []
    for c in conds:
        im = Image.open(lr_dir(dataset, c) / f.name).convert("RGB")
        w, h = im.size
        s = min(crop, w, h)
        left, top = (w - s) // 2, (h - s) // 2
        tiles.append(im.crop((left, top, left + s, top + s)).resize((s * zoom, s * zoom), Image.NEAREST))
    tw, th = tiles[0].size
    label_h = 18
    sheet = Image.new("RGB", (tw * len(tiles), th + label_h), "white")
    draw = ImageDraw.Draw(sheet)
    for i, (c, t) in enumerate(zip(conds, tiles)):
        sheet.paste(t, (i * tw, label_h))
        draw.text((i * tw + 4, 3), c, fill="black")
    out = ROOT / "figures" / f"degradation_preview_{dataset}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)
    print(f"[degrade] preview ({f.stem}) -> {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", default=E3_DATASETS)
    ap.add_argument("--conditions", nargs="+", default=[*NOISE, *JPEG], choices=[*NOISE, *JPEG])
    ap.add_argument("--preview", action="store_true")
    args = ap.parse_args()

    print(f"[degrade] Pillow {PIL.__version__}, libjpeg {features.version('jpg')}, "
          f"numpy {np.__version__}, JPEG subsampling 4:2:0")
    ok = True
    for ds in args.datasets:
        files = degrade_dataset(ds, args.conditions)
        if set(args.conditions) == set(NOISE) | set(JPEG):
            ok &= check_monotonic(ds)
            if args.preview:
                preview(ds, files)
    print("[degrade] DONE" if ok else "[degrade] DONE WITH WARNINGS")


if __name__ == "__main__":
    main()
