"""Builds the dataset: each recording's eye crops, made exactly as the app made them.

For every recording listed in data/splits.json it writes data/NAME/:
  crops.npy   uint8 [N, 224, 224], the camera's crop as the app applied it while recording
  times.npy   int64 [N], frame times in microseconds
  frames.npy  uint8 [N, 224, 224], the camera's whole frames, for re-cropping elsewhere
              (train --source frames, robustness --frames); added to older builds too
  meta.json   recording file, camera, frame count, the header's crop and sensor settings

The model input is derived from crops.npy on the fly (recording.model_input), so the
labellers, which want more pixels, read the same file.

NAME is a recording's file name for its left eye (camera 0 in splits.json) and NAME-R for
its right eye, stored mirrored: every label then has the left eye's layout (p0 medial). The app
does not mirror it, so the scorers turn it back before a model sees it.

splits.json names the recordings (see README): "camera" (0), "train", "test_recording" (the
best epoch is picked on these) and "test_session" (scored only). It may also hold "extra":
recordings that only train --extra uses, and "trim": {NAME: [first, end]}, the frames to keep
where a recording starts or ends on something that is not the eye.

Recordings are found in $LUNATRACK_RECORDINGS (default: the app's recordings folder).
Usage: python -m leap_ft.build_dataset [--force]
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

from leap_ft.base import REPO
from leap_ft.recording import camera_frames, eye_crops, read

DATA = REPO / "data"
SPLITS = DATA / "splits.json"


def recordings_dir():
    default = Path(os.environ.get("APPDATA", "")) / "dev.renna.lunatrack" / "recordings"
    return Path(os.environ.get("LUNATRACK_RECORDINGS") or default)


def splits():
    if not SPLITS.exists():
        raise SystemExit(f"{SPLITS} is missing: it names the recordings to use, see README.md")
    return json.loads(SPLITS.read_text(encoding="utf-8"))


def all_names(s=None):
    s = s or splits()
    return [n for k, v in s.items() if k not in ("camera", "trim") for n in v]


def mirrored_crop(crop):
    """The crop that cuts the mirror image of what `crop` cuts, out of the mirrored frame."""
    return crop | {"centerX": 224 - crop["centerX"], "angleDeg": -crop["angleDeg"]}


def build(name, camera, force=False):
    out = DATA / name
    file = recordings_dir() / f"{name.removesuffix('-R')}.ltrec"
    right = name.endswith("-R")
    camera = 1 if right else camera
    turn = (lambda a: np.ascontiguousarray(a[:, :, ::-1])) if right else (lambda a: a)  # noqa: E731
    if (out / "crops.npy").exists() and not force:
        if not (out / "frames.npy").exists():
            np.save(out / "frames.npy", turn(camera_frames(file, camera))[slice(*splits().get("trim", {}).get(name, [None]))])
        return False

    path = file
    header, _, _ = read(path)
    crops, times = eye_crops(path, camera)
    first, end = splits().get("trim", {}).get(name, [0, len(crops)])
    crops, times = crops[first:end], times[first:end]

    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "crops.npy", turn(crops))
    np.save(out / "times.npy", times)
    np.save(out / "frames.npy", turn(camera_frames(path, camera))[first:end])
    meta = {
        "recording": path.name,
        "camera": camera,
        "frames": int(len(crops)),
        "first_frame": int(first),
        "started_unix_ms": header.get("startedUnixMs"),
        "mirrored": right,
        "crop": mirrored_crop(header["crops"][camera]) if right else header["crops"][camera],
        "sensor": (header.get("sensor") or {}).get(str(camera)),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--force", action="store_true", help="rebuild recordings that exist")
    args = ap.parse_args()

    s = splits()
    for name in all_names(s):
        made = build(name, s["camera"], args.force)
        n = json.loads((DATA / name / "meta.json").read_text(encoding="utf-8"))["frames"]
        print(f"{name}: {n} frames{'' if made else ' (kept)'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
