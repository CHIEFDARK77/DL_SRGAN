"""tag_failures.py  (Person B, task B7) - tag A's failure strips independently.

    python tag_failures.py                     # tags into results/failure_tags_B.csv, resumes where you stopped
    python tag_failures.py --redo urban100_clean_03   # re-tag one strip (dataset_condition_rank)
    python tag_failures.py --summary           # just print your counts so far

Each strip (HR | Bicubic | SRResNet | SRGAN | error map) is shown in a window; type the
category numbers in the terminal. Only YOUR sheet is read or written; failure_tags_A.csv
is never opened.

  1 distorted_regular_patterns     (aliasing, moiré, screentone; add "screentone" in notes)
  2 broken_straight_lines
  3 invented_texture_flat_regions
  4 amplified_noise                (noise20 strips only)
  5 jpeg_blocking_as_texture       (jpeg20 strips only)
  6 text_in_image
  7 other                          (say what in the note)

Answers:  "1 3" = categories 1 and 3 · Enter = nothing visible · b = back one · q = save and quit
Tags are written as 1 / 0 in each category column, and the file is saved after every strip.
"""
import argparse
import csv
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SHEET = ROOT / "results" / "failure_tags_B.csv"
CATS = ["distorted_regular_patterns", "broken_straight_lines", "invented_texture_flat_regions",
        "amplified_noise", "jpeg_blocking_as_texture", "text_in_image", "other"]
SHORT = ["regular patterns", "broken lines", "flat-region texture", "amplified noise",
         "JPEG blocks -> texture", "text", "other"]
ONLY_IN = {"amplified_noise": "noise20", "jpeg_blocking_as_texture": "jpeg20"}


def load(path):
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        return reader.fieldnames, list(reader)


def save(path, fields, rows):
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".csv")
    with os.fdopen(fd, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)


def is_tagged(row):
    return any((row.get(c) or "").strip() for c in CATS)


def key(row):
    return f"{row['dataset']}_{row['condition']}_{int(row['rank']):02d}"


class Viewer:
    """matplotlib window if the backend is interactive, else the system image viewer."""

    def __init__(self, enabled=True):
        self.enabled, self.plt, self.proc = enabled, None, None
        if not enabled:
            return
        try:
            import matplotlib
            import matplotlib.pyplot as plt
            if matplotlib.get_backend().lower() not in ("agg", "pdf", "svg", "ps", "cairo", "template"):
                plt.ion()
                self.plt = plt
        except Exception:
            self.plt = None

    def show(self, path, title):
        if not self.enabled:
            return
        if self.plt is not None:
            import matplotlib.image as mpimg
            plt = self.plt
            plt.figure("B7 tagging", figsize=(16, 4.2))
            plt.clf()
            plt.imshow(mpimg.imread(path), interpolation="nearest")
            plt.axis("off")
            plt.title(title, fontsize=11, loc="left")
            plt.tight_layout()
            plt.show(block=False)
            plt.pause(0.05)
        else:
            if self.proc and self.proc.poll() is None:
                self.proc.terminate()
            self.proc = subprocess.Popen(["xdg-open", str(path)], stdout=subprocess.DEVNULL,
                                         stderr=subprocess.DEVNULL)

    def close(self):
        if self.plt is not None:
            self.plt.close("all")
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()


def ask(row, idx, total):
    cond = row["condition"]
    print(f"\n[{idx + 1}/{total}] {key(row)}  ({row['image']})")
    hint = "  ".join(f"{i + 1}={s}" for i, s in enumerate(SHORT)
                     if CATS[i] not in ONLY_IN or ONLY_IN[CATS[i]] == cond)
    print("   " + hint)
    while True:
        ans = input("   categories (Enter = none visible, b = back, q = quit): ").strip().lower()
        if ans in ("q", "b"):
            return ans, None, None
        try:
            picks = sorted({int(t) for t in ans.replace(",", " ").split()})
        except ValueError:
            print("   use numbers 1-7 separated by spaces"); continue
        if any(p < 1 or p > 7 for p in picks):
            print("   numbers must be 1-7"); continue
        bad = [p for p in picks if CATS[p - 1] in ONLY_IN and ONLY_IN[CATS[p - 1]] != cond]
        if bad:
            print(f"   {', '.join(SHORT[p - 1] for p in bad)} only applies to "
                  f"{', '.join(ONLY_IN[CATS[p - 1]] for p in bad)} strips; try again"); continue
        need_note = 7 in picks or not picks
        default = "none visible" if not picks else ""
        prompt = "   note (what is 'other'?): " if 7 in picks else \
                 f"   note [{default}]: " if default else "   note (optional, e.g. screentone / unsure): "
        note = input(prompt).strip() or default
        if 7 in picks and not note:
            print("   'other' needs a note"); continue
        return "ok", picks, note


def summary(rows):
    done = [r for r in rows if is_tagged(r)]
    print(f"\nTagged {len(done)}/{len(rows)} strips.")
    groups = sorted({(r["dataset"], r["condition"]) for r in rows})
    labels = [f"{d.replace('urban100', 'U').replace('manga109', 'M')}-{c}" for d, c in groups]
    print(f"{'category':32s}" + "".join(f"{l:>11s}" for l in labels) + "   total")
    for c in CATS:
        counts = [sum(1 for r in done if (r["dataset"], r["condition"]) == g and r[c] == "1") for g in groups]
        print(f"{c:32s}" + "".join(f"{n:11d}" for n in counts) + f"{sum(counts):8d}")
    none = [sum(1 for r in done if (r["dataset"], r["condition"]) == g and not any(r[c] == "1" for c in CATS))
            for g in groups]
    print(f"{'(no category)':32s}" + "".join(f"{n:11d}" for n in none) + f"{sum(none):8d}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sheet", default=str(SHEET))
    ap.add_argument("--redo", nargs="*", default=[], help="keys like urban100_clean_03 to re-tag")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--no-show", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()

    sheet = Path(args.sheet)
    if sheet.name.endswith("_A.csv"):
        sys.exit("This is A's sheet. Tag your own: results/failure_tags_B.csv")
    fields, rows = load(sheet)
    missing = [c for c in CATS + ["notes"] if c not in fields]
    if missing:
        sys.exit(f"sheet is missing columns: {missing}")
    if args.summary:
        summary(rows); return

    todo = [i for i, r in enumerate(rows) if key(r) in set(args.redo)] if args.redo \
        else [i for i, r in enumerate(rows) if not is_tagged(r)]
    if not todo:
        print("Nothing left to tag."); summary(rows); return
    print(f"{len(todo)} strip(s) to tag, {len(rows) - len(todo)} already done. Window shows each strip; answer here.")
    print("Left to right: HR | Bicubic | SRResNet | SRGAN | error map |SRGAN-HR| (0-64)")

    viewer = Viewer(enabled=not args.no_show)
    pos = 0
    try:
        while pos < len(todo):
            i = todo[pos]
            r = rows[i]
            img = ROOT / r["strip"]
            if not img.exists():
                print(f"   missing image {img}, skipped"); pos += 1; continue
            viewer.show(img, f"{key(r)}   {r['image']}   ({pos + 1}/{len(todo)})")
            try:
                status, picks, note = ask(r, pos, len(todo))
            except (EOFError, KeyboardInterrupt):
                print("\n   stopped; everything up to the previous strip is saved")
                break
            if status == "q":
                break
            if status == "b":
                pos = max(0, pos - 1); continue
            for n, c in enumerate(CATS, 1):
                r[c] = "1" if n in picks else "0"
            r["notes"] = note
            save(sheet, fields, rows)
            pos += 1
    finally:
        viewer.close()
    summary(rows)


if __name__ == "__main__":
    main()
