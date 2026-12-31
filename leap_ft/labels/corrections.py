"""The hand labels (data/NAME/corrections.json) over the automatic ones.

The file maps a frame's index in crops.npy to its verdict:
  {"120": {"status": "accepted", "points": [[x, y], ...]}, "121": {"status": "rejected"}}
accepted: the 7 points (0..1 of the crop) replace the automatic ones, at weight
          REVIEWED_WEIGHT (null for a point, such as a hidden pupil: no label)
rejected: the frame is left out of training
"""

import json

import numpy as np

from leap_ft.build_dataset import DATA

REVIEWED_WEIGHT = 2.0


def apply(name, points, weight, keep=None):
    """points [N, 7, 2], weight [N, 7] -> copies with the corrections applied.
    keep: if given, the share (0..1) of accepted corrections to use, a fixed random subset."""
    path = DATA / name / "corrections.json"
    points, weight = points.copy(), weight.copy()
    if not path.exists():
        return points, weight
    items = json.loads(path.read_text(encoding="utf-8"))
    if keep is not None:
        accepted = sorted(k for k, c in items.items() if c["status"] == "accepted")
        chosen = set(np.random.default_rng(0).permutation(accepted)[: round(keep * len(accepted))])
        items = {k: c for k, c in items.items() if c["status"] != "accepted" or k in chosen}
    for key, c in items.items():
        i = int(key)
        if c["status"] == "rejected":
            weight[i] = 0
        elif c["status"] == "accepted":
            for j, p in enumerate(c["points"]):
                points[i, j] = p if p is not None else np.nan
                weight[i, j] = REVIEWED_WEIGHT if p is not None else 0
    return points, weight
