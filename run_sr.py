"""Run 4x super-resolution over one (model, dataset, condition) folder.

    python run_sr.py --model srgan --dataset set5 --condition clean

Reads   data/lr/<dataset>/<condition>/*.png
Writes  outputs/sr/<model>/<dataset>/<condition>/<same name>.png

Models: bicubic (PIL bicubic x4, same function used to make the LR images),
        srresnet, srgan (Lornatang/SRGAN-PyTorch pretrained x4 generators).
"""
import argparse
import sys
import time
from collections import OrderedDict

import numpy as np
import torch

import model as arch
from sr_common import (CONDITIONS, DATASETS, MODELS, SCALE, WEIGHTS,
                       bicubic_resize, hr_dir, load_rgb, lr_dir, sr_dir, to_uint8)
from PIL import Image


def load_generator(name: str, weights_path, device: torch.device) -> torch.nn.Module:
    """Build srresnet_x4 and load weights STRICTLY.

    The upstream utils.load_state_dict silently drops keys whose name/shape
    don't match, which would turn a bad checkpoint into a half-random model
    without any error. Here every key must match.
    """
    net = arch.srresnet_x4(in_channels=3, out_channels=3, channels=64, num_rcb=16)
    ckpt = torch.load(str(weights_path), map_location="cpu", weights_only=True)
    state = ckpt["state_dict"] if "state_dict" in ckpt else ckpt
    state = OrderedDict((k.removeprefix("_orig_mod."), v) for k, v in state.items())
    net.load_state_dict(state, strict=True)
    net.eval().to(device)
    print(f"[run_sr] loaded {name} weights from {weights_path} ({len(state)} tensors, strict)")
    return net


@torch.no_grad()
def super_resolve(net, lr_img: Image.Image, device: torch.device) -> Image.Image:
    x = torch.from_numpy(np.asarray(lr_img, dtype=np.float32) / 255.0)
    x = x.permute(2, 0, 1).unsqueeze(0).to(device)  # [1,3,H,W] RGB in [0,1], as in training
    y = net(x).clamp(0.0, 1.0)
    y = y.squeeze(0).permute(1, 2, 0).float().cpu().numpy()
    return Image.fromarray(to_uint8(y))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, choices=MODELS)
    p.add_argument("--dataset", required=True, choices=DATASETS)
    p.add_argument("--condition", required=True, choices=CONDITIONS)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--weights", default=None, help="override the default weight file")
    p.add_argument("--skip-existing", action="store_true", help="skip images whose output already exists")
    args = p.parse_args()

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    in_dir = lr_dir(args.dataset, args.condition)
    out_dir = sr_dir(args.model, args.dataset, args.condition)
    files = sorted(in_dir.glob("*.png"))
    if not files:
        sys.exit(f"[run_sr] no PNGs in {in_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device)
    net = None
    if args.model != "bicubic":
        net = load_generator(args.model, args.weights or WEIGHTS[args.model], device)

    hr_root = hr_dir(args.dataset)
    size_errors, t0 = [], time.time()
    for i, f in enumerate(files, 1):
        out_path = out_dir / f.name
        if args.skip_existing and out_path.exists():
            continue
        lr = load_rgb(f)
        target = (lr.width * SCALE, lr.height * SCALE)

        if net is None:
            sr = bicubic_resize(lr, target)
        else:
            try:
                sr = super_resolve(net, lr, device)
            except torch.cuda.OutOfMemoryError:
                print(f"[run_sr] OOM on {f.name}, retrying on CPU")
                torch.cuda.empty_cache()
                sr = super_resolve(net.to("cpu"), lr, torch.device("cpu"))
                net.to(device)

        # Output must be exactly 4x the LR, and the same size as the HR image.
        if sr.size != target:
            size_errors.append(f"{f.name}: SR {sr.size} != 4xLR {target}")
        hr_path = hr_root / f.name
        if hr_path.exists():
            with Image.open(hr_path) as hr:
                if hr.size != sr.size:
                    size_errors.append(f"{f.name}: SR {sr.size} != HR {hr.size}")

        sr.save(out_path)
        print(f"[run_sr] {i}/{len(files)} {f.name} {lr.size} -> {sr.size}", flush=True)

    print(f"[run_sr] {args.model}/{args.dataset}/{args.condition}: {len(files)} images "
          f"in {time.time() - t0:.1f}s on {device} -> {out_dir}")
    if not hr_root.exists():
        print(f"[run_sr] WARNING: {hr_root} not found, HR size check skipped")
    if size_errors:
        print("[run_sr] SIZE MISMATCHES:\n  " + "\n  ".join(size_errors))
        sys.exit(1)


if __name__ == "__main__":
    main()
