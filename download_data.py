"""
download_data.py  (Person B, task B1) - fetch HR benchmark images into raw/<dataset>/

Sources (Hugging Face):
  set5, set14, bsd100, urban100 : eugenesiow/<Name>, file data/<Name>_HR.tar.gz  (HR only)
  manga109                      : figshare 10.6084/m9.figshare.28741085, file Manga109.zip
                                  (~518 MB; the HF copy goodfellowliu/Manga109 is gone). Contents
                                  may include LR versions -> extracted to raw/_manga109_full/ for you
                                  to inspect; copy ONLY the 109 HR images into raw/manga109/

Usage (from the repo root):
  pip install huggingface_hub
  python download_data.py                 # all five
  python download_data.py --datasets set5 # just one
"""
import argparse
import shutil
import tarfile
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path

from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "raw"

SOURCES = {
    "set5": ("eugenesiow/Set5", "data/Set5_HR.tar.gz"),
    "set14": ("eugenesiow/Set14", "data/Set14_HR.tar.gz"),
    "bsd100": ("eugenesiow/BSD100", "data/BSD100_HR.tar.gz"),
    "urban100": ("eugenesiow/Urban100", "data/Urban100_HR.tar.gz"),
    "manga109": ("figshare", "https://ndownloader.figshare.com/files/53460587"),
}
IMG_EXTS = {".png", ".bmp", ".jpg", ".jpeg", ".tif", ".tiff"}


def safe_extract(archive: Path, dest: Path):
    """Extract tar/zip, refusing paths that escape dest."""
    dest.mkdir(parents=True, exist_ok=True)
    dest_r = dest.resolve()
    if archive.name.endswith((".tar.gz", ".tgz", ".tar")):
        with tarfile.open(archive) as tf:
            for m in tf.getmembers():
                if not (dest / m.name).resolve().is_relative_to(dest_r) or m.issym() or m.islnk():
                    raise RuntimeError(f"unsafe member in {archive.name}: {m.name}")
            tf.extractall(dest)
    else:
        with zipfile.ZipFile(archive) as zf:
            for n in zf.namelist():
                if not (dest / n).resolve().is_relative_to(dest_r):
                    raise RuntimeError(f"unsafe member in {archive.name}: {n}")
            zf.extractall(dest)


def summarize(folder: Path):
    """Print image counts per sub-folder, so you can see where the HR images are."""
    counts = Counter(p.parent.relative_to(folder) for p in folder.rglob("*")
                     if p.is_file() and p.suffix.lower() in IMG_EXTS)
    for sub, n in sorted(counts.items(), key=lambda kv: str(kv[0])):
        print(f"    {sub}/ : {n} images")
    return sum(counts.values())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=list(SOURCES), choices=list(SOURCES))
    args = ap.parse_args()

    for name in args.datasets:
        repo, fname = SOURCES[name]
        print(f"[{name}] downloading {repo} :: {fname}")
        if repo == "figshare":
            local = RAW / "_downloads" / "Manga109.zip"
            local.parent.mkdir(parents=True, exist_ok=True)
            if not local.exists():
                urllib.request.urlretrieve(fname, local)
            src_url = "https://doi.org/10.6084/m9.figshare.28741085 (Manga109.zip)"
        else:
            local = Path(hf_hub_download(repo_id=repo, filename=fname, repo_type="dataset"))
            src_url = f"https://huggingface.co/datasets/{repo}"

        dest = RAW / ("_manga109_full" if name == "manga109" else name)
        if dest.exists():
            shutil.rmtree(dest)
        safe_extract(local, dest)
        total = summarize(dest)
        print(f"[{name}] extracted {total} images to {dest}")
        print(f"[{name}] source: {src_url}  (record in SETUP_LOG.md)\n")

    if "manga109" in args.datasets:
        print("NEXT for manga109: look at the folder list above, find the folder with the 109 HR\n"
              "images, and copy it to raw/manga109/, e.g.\n"
              "  mkdir -p raw/manga109 && cp raw/_manga109_full/<HR folder>/* raw/manga109/")


if __name__ == "__main__":
    main()
