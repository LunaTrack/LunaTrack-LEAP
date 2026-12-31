"""Pupil labeller: EllSeg-Gen on every crop.

EllSeg-Gen (Kothari et al. 2022, bitbucket.org/RSKothari/multiset_gaze, MIT code) segments
the whole pupil, the part under the lid included, which is what LEAP's pupil point
follows. Its ONNX export (seg logits, soft-argmax pupil centre, ellipse head) is expected
at models/ellseg-gen.onnx ($ELLSEG_GEN_MODEL); it isn't part of this repo.

Writes data/NAME/gen.npz, in 224-crop pixels:
  centre  [N, 2]  the network's pupil centre (soft-argmax of the pupil logits)
  mask    [N, 5]  cv2.fitEllipse on the largest pupil region: cx, cy, w, h, deg (NaN if none)
  area    [N]     pupil pixels at the network's 240-high input (< 50 = no pupil)

Needs only numpy, opencv and onnxruntime, so it can run in an environment with the
DirectML provider for speed. Usage: python -m leap_ft.labels.gen [--cuda] [NAME ...]
--cuda: the model converted to PyTorch on an NVIDIA card, about 10 times the CPU's speed.
"""

import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

REPO = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO))
from leap_ft.build_dataset import DATA, all_names  # noqa: E402

W, H, SIDE = 320, 240, 224
PAD = (W - H) // 2
SCALE = H / SIDE
BATCH = 16
MIN_AREA = 50


def to_input(img):
    # As the EllSeg repos: 240 high, z-scored. The crop is square, so it is padded
    # left/right with edge pixels instead of cut to width, which would cut the lids.
    small = cv2.resize(img, (H, H), interpolation=cv2.INTER_LANCZOS4)
    x = cv2.copyMakeBorder(small, 0, 0, PAD, PAD, cv2.BORDER_REPLICATE).astype(np.float32)
    return (x - x.mean()) / (x.std() + 1e-6)


class CudaSession:
    """The model through onnx2torch on the CUDA card, with the part of InferenceSession used here."""

    def __init__(self, path):
        import onnx
        import torch
        from onnx2torch import convert

        self.torch = torch
        self.model = convert(onnx.load(path)).eval().cuda()

    def get_providers(self):
        return ["CUDA (PyTorch)"]

    def run(self, _, feed):
        with self.torch.inference_mode():
            return [y.cpu().numpy() for y in self.model(self.torch.from_numpy(feed["image"]).cuda())]


def session(cuda=False):
    path = os.environ.get("ELLSEG_GEN_MODEL") or str(REPO / "models" / "ellseg-gen.onnx")
    if cuda:
        return CudaSession(path)
    opts = ort.SessionOptions()
    opts.enable_mem_pattern = False
    opts.log_severity_level = 3
    # Leave cores free so the desktop stays usable.
    opts.intra_op_num_threads = max(2, (os.cpu_count() or 4) - 4)
    providers = [p for p in ("DmlExecutionProvider", "CPUExecutionProvider") if p in ort.get_available_providers()]
    return ort.InferenceSession(path, opts, providers=providers)


def label(sess, crops):
    n = len(crops)
    centre = np.full((n, 2), np.nan, np.float32)
    mask = np.full((n, 5), np.nan, np.float32)
    area = np.zeros(n, np.int32)

    for s in range(0, n, BATCH):
        batch = np.stack([to_input(crops[i]) for i in range(s, min(n, s + BATCH))])[:, None]
        seg, centres, _ = sess.run(None, {"image": batch})
        labels = seg.argmax(axis=1)

        for k in range(len(batch)):
            i = s + k
            cx, cy = (centres[k] + 1) / 2 * [W, H]
            centre[i] = ((cx - PAD) / SCALE, cy / SCALE)

            pupil = (labels[k] == 2).astype(np.uint8)
            area[i] = int(pupil.sum())
            if area[i] < MIN_AREA:
                continue
            _, lab, stats, _ = cv2.connectedComponentsWithStats(pupil)
            big = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
            contours, _ = cv2.findContours((lab == big).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            c = max(contours, key=len)[:, 0].astype(np.float32)
            if len(c) >= 5:
                pts = np.c_[(c[:, 0] - PAD) / SCALE, c[:, 1] / SCALE].astype(np.float32)
                (fx, fy), (fw, fh), deg = cv2.fitEllipse(pts)
                mask[i] = (fx, fy, fw, fh, deg)
    return centre, mask, area


def main():
    args = sys.argv[1:]
    names = [a for a in args if a != "--cuda"] or all_names()
    sess = session("--cuda" in args)
    print("EllSeg-Gen on", sess.get_providers()[0])
    for name in names:
        out = DATA / name / "gen.npz"
        if out.exists():
            print(f"{name}: kept")
            continue
        start = time.time()
        crops = np.load(DATA / name / "crops.npy", mmap_mode="r")
        centre, mask, area = label(sess, crops)
        np.savez(out, centre=centre, mask=mask, area=area)
        print(f"{name}: {len(crops)} frames in {time.time() - start:.0f} s, pupil in {np.mean(area >= MIN_AREA):.1%}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
