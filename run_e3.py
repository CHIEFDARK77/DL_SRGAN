"""run_e3.py  (Person B, task B4) - all E3 runs in one command, resumable.

    python run_e3.py                 # 3 models x {urban100, manga109} x 6 degraded conditions = 36 runs
    python run_e3.py --dry-run       # just list what would run / is already done
    python run_e3.py --models srgan --datasets urban100     # a subset
    python run_e3.py --cleanup       # after eval, delete SR PNGs except noise20 / jpeg20 (kept for figures)

For each (model, dataset, condition):
  1. python run_sr.py --model M --dataset D --condition C --skip-existing
  2. python eval.py   --model M --dataset D --condition C
A run counts as DONE when results/metrics.csv already has one row per LR image for it,
so re-running after a crash or Ctrl-C only does what is missing.
Every command and its exit code is appended to results/e3_runlog.txt.
"""
import argparse
import csv
import datetime
import shutil
import subprocess
import sys

from sr_common import MODELS, ROOT, lr_dir, sr_dir

DATASETS = ["urban100", "manga109"]
CONDITIONS = ["noise5", "noise10", "noise20", "jpeg90", "jpeg50", "jpeg20"]
KEEP_OUTPUTS = {"noise20", "jpeg20"}  # needed for Figure 2 / failure cases
METRICS_CSV = ROOT / "results" / "metrics.csv"
RUNLOG = ROOT / "results" / "e3_runlog.txt"


def done_counts():
    counts = {}
    if METRICS_CSV.exists():
        with open(METRICS_CSV, newline="") as f:
            for r in csv.DictReader(f):
                k = (r["model"], r["dataset"], r["condition"])
                counts[k] = counts.get(k, 0) + 1
    return counts


def run(cmd):
    stamp = datetime.datetime.now().isoformat(timespec="seconds")
    print(f"\n>>> {' '.join(cmd)}", flush=True)
    rc = subprocess.call(cmd, cwd=ROOT)
    RUNLOG.parent.mkdir(parents=True, exist_ok=True)
    with open(RUNLOG, "a") as f:
        f.write(f"{stamp}\trc={rc}\t{' '.join(cmd)}\n")
    return rc


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=MODELS, choices=MODELS)
    ap.add_argument("--datasets", nargs="+", default=DATASETS, choices=DATASETS)
    ap.add_argument("--conditions", nargs="+", default=CONDITIONS, choices=CONDITIONS)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--cleanup", action="store_true",
                    help="delete SR outputs of evaluated runs except noise20/jpeg20")
    args = ap.parse_args()

    py = sys.executable
    counts = done_counts()
    jobs = [(m, d, c) for d in args.datasets for c in args.conditions for m in args.models]
    todo, failed = [], []
    for m, d, c in jobs:
        n_lr = len(list(lr_dir(d, c).glob("*.png")))
        if n_lr == 0:
            sys.exit(f"[e3] no LR images in {lr_dir(d, c)}; run degrade.py first")
        status = "done" if counts.get((m, d, c), 0) == n_lr else "todo"
        print(f"[e3] {m:9s} {d:9s} {c:8s} {status}")
        if status == "todo":
            todo.append((m, d, c))
    print(f"[e3] {len(jobs) - len(todo)}/{len(jobs)} done, {len(todo)} to run")
    if args.dry_run:
        return

    for i, (m, d, c) in enumerate(todo, 1):
        print(f"\n[e3] ===== {i}/{len(todo)}: {m} / {d} / {c} =====", flush=True)
        common = ["--model", m, "--dataset", d, "--condition", c]
        if run([py, "run_sr.py", *common, "--skip-existing"]) != 0 or run([py, "eval.py", *common]) != 0:
            failed.append((m, d, c))
            print(f"[e3] FAILED {m}/{d}/{c} (see output above); continuing")

    if args.cleanup:
        counts = done_counts()
        for m, d, c in jobs:
            out = sr_dir(m, d, c)
            n_lr = len(list(lr_dir(d, c).glob("*.png")))
            if c not in KEEP_OUTPUTS and out.exists() and counts.get((m, d, c), 0) == n_lr:
                shutil.rmtree(out)
                print(f"[e3] cleanup: removed {out}")

    print(f"\n[e3] finished: {len(todo) - len(failed)} ok, {len(failed)} failed")
    for f in failed:
        print("    failed:", "/".join(f))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
