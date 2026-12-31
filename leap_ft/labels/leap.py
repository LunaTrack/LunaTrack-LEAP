"""Teacher outputs: the unchanged base LEAP on every crop, fed exactly as the app feeds it.

Writes data/NAME/leap.npy: float32 [N, 7, 2], points in 0..1 of the crop. These are
the corner and lid labels on frames where LEAP is right, and the anchor that keeps the
fine-tune from drifting where it already works.

Usage: python -m leap_ft.labels.leap [NAME ...]
"""

import os
import sys

import numpy as np
import onnxruntime as ort

from leap_ft.base import INPUT_NAME, base_path, check_base
from leap_ft.build_dataset import DATA, all_names
from leap_ft.recording import model_input


def run(sess, crops, chunk=512):
    out = []
    for s in range(0, len(crops), chunk):
        x = model_input(crops[s : s + chunk])
        # The base model takes one frame at a time (batch 1 is fixed in its graph).
        out += [sess.run(None, {INPUT_NAME: x[i : i + 1, None]})[0] for i in range(len(x))]
    return np.concatenate(out).reshape(-1, 7, 2).astype(np.float32)


def main():
    names = sys.argv[1:] or all_names()
    path = base_path()
    check_base(path)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = max(2, (os.cpu_count() or 4) - 4)
    sess = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
    for name in names:
        out = DATA / name / "leap.npy"
        if out.exists():
            print(f"{name}: kept")
            continue
        crops = np.load(DATA / name / "crops.npy", mmap_mode="r")
        np.save(out, run(sess, crops))
        print(f"{name}: {len(crops)} frames")
    return 0


if __name__ == "__main__":
    sys.exit(main())
