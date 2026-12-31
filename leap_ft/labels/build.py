"""Automatic labels: EllSeg-Gen's pupil and LEAP's own outline where each is right.

All offline, so every step may look at past and future frames.

Pupil (point 6): Gen's whole-pupil centre as it is. Gen and LEAP differ by an amount
that changes with gaze direction; on fully
visible pupils Gen sits on the dark pupil's centroid within 2 px where LEAP is off by up
to 14 px, so the difference is LEAP's error, which is what the fine-tune is for, and no
offset is applied. Single-frame jumps are dropped (more than JUMP_PX from the 5-frame
median) and what is left is smoothed over +-2 frames, by at most SMOOTH_PX: Gen's jitter
on a still eye is under it, and on a moving one a plain mean would lag. No label where the
eye is closed: Gen "finds" a pupil on closed eyes too, so closed is LEAP's eye aspect ratio under
CLOSED_EAR (shut eyes sit below it, full-down gaze above).

Outline (points 0-5): LEAP's own points on frames where LEAP is sane: every point near
the crop and the eye about as wide as its running median. Where LEAP's pupil is far
from the pupil label its outline is less trusted (weight FAR_OUTLINE_WEIGHT): LEAP may
have lost the eye, or only its pupil. Lids are smoothed over +-2 frames; the corners,
which can't move with the camera fixed, over +-1 s.

Hard frames: LEAP's corners more than HARD_CORNER_PX from the recording's usual corners
(median over gate-accepted frames). The camera is fixed, so the corners barely move;
where they do, LEAP has lost the eye. There both sources tend to fail together, so a
hard frame gets no outline label, and a pupil label only if Gen looks confident (mask
area at least WEAK_AREA of the recording's median, soft-argmax centre within
WEAK_CENTRE_PX of the mask's ellipse). Wrong labels teach worse than none: these frames
are left to the unsupervised terms in training.

Writes data/NAME/labels.npz:
  points  float32 [N, 7, 2] in 0..1 of the crop (NaN where unlabelled)
  weight  float32 [N, 7]    0 = no label
  doubt   float32 [N]       how doubtful the frame is (0 = sure), to pick frames for hand labels
  occ     float32 [N]       share of the pupil's height above the upper lid (NaN if unknown)
  hard    bool    [N]       hard frame (see above)

Usage: python -m leap_ft.labels.build [NAME ...]
"""

import json
import sys

import numpy as np

from leap_ft import app
from leap_ft.build_dataset import DATA, all_names

SIDE = 224
MIN_AREA = 50
JUMP_PX = 4.0
SMOOTH_PX = 1.0
VISIBLE_OCC = 0.15
AGREE_PX = 10.0
CORNER_HALF = 30
LID_HALF = 2
CLOSED_EAR = 0.25
FAR_OUTLINE_WEIGHT = 0.3
HARD_CORNER_PX = 25.0
WEAK_AREA = 0.65
WEAK_CENTRE_PX = 5.0


def rolling(values, ok, half, fn):
    """fn over the ok values within +-half frames; NaN where there are none."""
    n = len(values)
    out = np.full(values.shape, np.nan, np.float64)
    idx = np.nonzero(ok)[0]
    for i in range(n):
        lo, hi = np.searchsorted(idx, [i - half, i + half + 1])
        if hi > lo:
            out[i] = fn(values[idx[lo:hi]], axis=0)
    return out


def smooth(raw, kept):
    """The +-2 frame mean, no further than SMOOTH_PX from the frame's own value."""
    move = rolling(raw, kept, 2, np.mean) - raw
    size = np.hypot(*move.T)[:, None]
    return raw + move * np.minimum(1, SMOOTH_PX / np.maximum(size, 1e-9))


def lid_line_y(points, x):
    """The upper lid (corner 0 -> 1 -> 2 -> corner 3) at x, by straight segments."""
    poly = points[[0, 1, 2, 3]]
    poly = poly[np.argsort(poly[:, 0])]
    return np.interp(x, poly[:, 0], poly[:, 1])


def occlusion(leap_px, mask):
    """Share of the pupil's height above LEAP's upper lid, from Gen's pupil ellipse."""
    occ = np.full(len(mask), np.nan)
    for i, e in enumerate(mask):
        if not np.all(np.isfinite(e)) or not np.all(np.isfinite(leap_px[i])):
            continue
        cx, cy, w, h, deg = e
        r = np.radians(deg)
        half_y = np.sqrt((w / 2 * np.sin(r)) ** 2 + (h / 2 * np.cos(r)) ** 2)
        occ[i] = np.clip((lid_line_y(leap_px[i], cx) - (cy - half_y)) / (2 * half_y), 0, 1)
    return occ


def inputs(name):
    d = DATA / name
    leap = np.load(d / "leap.npy").astype(np.float64) * SIDE
    gen = np.load(d / "gen.npz")
    _, lid, accepted = app.run(leap / SIDE)
    seen = (gen["area"] >= MIN_AREA) & (lid >= CLOSED_EAR)
    occ = occlusion(leap, gen["mask"])
    return leap, gen, accepted, seen, occ


def build(name):
    d = DATA / name
    leap, gen, accepted, seen, occ = inputs(name)
    n = len(leap)
    raw = gen["centre"].astype(np.float64)

    ref = np.median(leap[accepted][:, [0, 3]] if accepted.sum() >= 30 else leap[:, [0, 3]], axis=0)
    hard = np.linalg.norm(leap[:, [0, 3]] - ref, axis=2).max(axis=1) > HARD_CORNER_PX
    area = gen["area"].astype(np.float64)
    off_mask = np.hypot(*(gen["centre"] - gen["mask"][:, :2]).T)
    weak = (area < WEAK_AREA * np.median(area[seen])) | ~(off_mask <= WEAK_CENTRE_PX)

    # Drop single-frame jumps, then smooth what is left.
    med = rolling(raw, seen, 2, np.median)
    kept = seen & (np.hypot(*(raw - med).T) <= JUMP_PX)
    pupil = smooth(raw, kept)
    pupil[~kept] = np.nan

    gap = np.hypot(*(leap[:, 6] - pupil).T)
    pupil_ok = kept & ~(hard & weak)
    far = pupil_ok & (gap > AGREE_PX)

    # LEAP's outline where LEAP is sane.
    near = np.all((leap >= -app.POINT_MARGIN * SIDE) & (leap <= (1 + app.POINT_MARGIN) * SIDE), axis=(1, 2))
    width = np.hypot(*(leap[:, 0] - leap[:, 3]).T)
    usual = rolling(width, near, 45, np.median)
    sane = near & (np.abs(width / usual - 1) <= app.WIDTH_TOLERANCE) & ~hard

    outline = np.full((n, 6, 2), np.nan)
    for k in (0, 3):
        outline[:, k] = rolling(leap[:, k], sane, CORNER_HALF, np.median)
    for k in (1, 2, 4, 5):
        outline[:, k] = rolling(leap[:, k], sane, LID_HALF, np.median)
    outline[~sane] = np.nan

    points = np.concatenate([outline, pupil[:, None]], axis=1) / SIDE
    weight = np.zeros((n, 7), np.float32)
    weight[sane, :6] = np.where(far[sane], FAR_OUTLINE_WEIGHT, 1)[:, None]
    weight[pupil_ok, 6] = 1

    # Doubtful frames: where LEAP's outline gave up, Gen's dropped jumps, and big LEAP-Gen
    # gaps on visible pupils (one of the two is wrong; usually LEAP, but check).
    doubt = (
        1.0 * (seen & ~sane)
        + 1.0 * hard
        + 0.5 * (seen & ~kept)
        + np.where(pupil_ok & (occ < VISIBLE_OCC), np.clip((gap - AGREE_PX) / 20, 0, 1), 0)
    ).astype(np.float32)

    np.savez(d / "labels.npz", points=points.astype(np.float32), weight=weight, doubt=doubt, occ=occ.astype(np.float32), hard=hard)

    # What the labels teach that LEAP doesn't already do: pupil labels far from LEAP.
    new = pupil_ok & (gap > 5)
    stats = {
        "frames": n,
        "outline_far": int((sane & far).sum()),
        "hard": int(hard.sum()),
        "gap_px_median": round(float(np.nanmedian(gap[pupil_ok])), 1) if pupil_ok.any() else None,
        "closed": int(((gen["area"] >= MIN_AREA) & ~seen).sum()),
        "pupil_labelled": round(float(pupil_ok.mean()), 3),
        "outline_labelled": round(float(sane.mean()), 3),
        "pupil_new_vs_leap": int(new.sum()),
        "doubtful": int((doubt > 0).sum()),
        "leap_refused": int((~accepted).sum()),
    }
    (d / "labels.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    return stats


def main():
    for name in sys.argv[1:] or all_names():
        print(name, build(name))
    return 0


if __name__ == "__main__":
    sys.exit(main())
