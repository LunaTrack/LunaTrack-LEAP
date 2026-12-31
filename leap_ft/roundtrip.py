"""Converts the unchanged base model to PyTorch and back to ONNX, and compares all three.

Proves the training path doesn't change the model by itself: if this passes, any
difference in a fine-tuned export comes from training.

Usage: python -m leap_ft.roundtrip [--crops CROPS.npy] [--out roundtrip.onnx]
       CROPS: [N, 112, 112] or [N, 224, 224] uint8 eye crops (resized as the app does);
       random images if omitted.
"""

import argparse
import sys

import cv2
import numpy as np
import onnxruntime as ort
import torch

from leap_ft.base import INPUT_NAME, SIDE, base_path, load_torch
from leap_ft.export import export

TOLERANCE = 1e-5


def to_side(crops):
    # The app resizes its crop to the model side with a bilinear filter.
    if crops.shape[1:] == (SIDE, SIDE):
        return np.asarray(crops)
    return np.stack([cv2.resize(np.ascontiguousarray(c), (SIDE, SIDE), interpolation=cv2.INTER_LINEAR) for c in crops])


def run_onnx(path, crops):
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    return np.concatenate([session.run(None, {INPUT_NAME: (c.astype(np.float32) / 255)[None, None]})[0] for c in crops])


@torch.no_grad()
def roundtrip(out_path, crops, base=None):
    """Returns max differences: (PyTorch vs base ONNX, export vs base ONNX)."""
    module = load_torch(base)
    want = run_onnx(base_path(base), crops)

    x = torch.from_numpy(crops.astype(np.float32) / 255)[:, None]
    torch_diff = float(np.abs(module(x).numpy() - want).max())

    export(module, out_path, note="unchanged round trip (test)")
    export_diff = float(np.abs(run_onnx(out_path, crops) - want).max())
    return torch_diff, export_diff


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--crops")
    ap.add_argument("--out", default="runs/roundtrip.onnx")
    ap.add_argument("--base")
    ap.add_argument("--limit", type=int, default=256, help="crops used, spread over the file")
    args = ap.parse_args()

    if args.crops:
        all_crops = np.load(args.crops, mmap_mode="r")
        idx = np.linspace(0, len(all_crops) - 1, min(args.limit, len(all_crops))).astype(int)
        crops = to_side(all_crops[idx])
    else:
        crops = np.random.default_rng(0).integers(0, 256, (32, SIDE, SIDE), dtype=np.uint8)

    import os

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    torch_diff, export_diff = roundtrip(args.out, crops, args.base)
    print(f"{len(crops)} crops: max |PyTorch - base| {torch_diff:.1e}, max |export - base| {export_diff:.1e}")
    return 0 if max(torch_diff, export_diff) < TOLERANCE else 1


if __name__ == "__main__":
    sys.exit(main())
