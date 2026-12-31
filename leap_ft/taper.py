"""Pseudo-labels whose outline closes with the eye.

A teacher whose outline follows the lash lines holds a closing eye at about half open until it
is nearly shut, then drops to zero: no hand label lies between shut and half open. A teacher
whose outline follows the visible edge of the eye goes all the way down with it. So under START
of the recording's usual opening (as the visible-edge teacher sees it) the outline moves from
the lash lines to the visible edge. The pupil and every other frame keep the lash-line
teacher's points.

    python -m leap_ft.taper LASH VISIBLE --out OUT      (pseudo-label file stems in data/NAME/)
"""

import argparse

import numpy as np

from leap_ft.build_dataset import DATA, splits

START = 0.5


def opening(points):
    """Eye aspect ratio of [N, 7, 2] outlines."""
    d = lambda a, b: np.linalg.norm(points[:, a] - points[:, b], axis=-1)  # noqa: E731
    return (d(1, 5) + d(2, 4)) / 2 / np.maximum(d(0, 3), 1e-6)


def taper(lash, visible):
    """(points, share [N] of the lash-line outline in them) from both teachers' points [N, 7, 2]
    of one recording. A recording of a shut eye has no open eye to compare with:
    unchanged."""
    e = opening(visible)
    usual = np.median(e)
    if usual <= 0.2:
        return lash.copy(), np.ones(len(lash), lash.dtype)
    s = np.clip(e / usual / START, 0, 1)
    s = (s * s * (3 - 2 * s)).astype(lash.dtype)
    out = lash.copy()
    out[:, :6] = s[:, None, None] * lash[:, :6] + (1 - s[:, None, None]) * visible[:, :6]
    return out, s


def main():
    ap = argparse.ArgumentParser(prog="leap_ft.taper")
    ap.add_argument("lash", help="pseudo-label file stem in data/NAME/ of the lash-line teacher")
    ap.add_argument("visible", help="the same of the visible-edge teacher")
    ap.add_argument("--out", required=True)
    ap.add_argument("names", nargs="*", help="recordings (default: the training ones)")
    a = ap.parse_args()
    for name in a.names or splits()["train"]:
        z, v = np.load(DATA / name / f"{a.lash}.npz"), np.load(DATA / name / f"{a.visible}.npz")
        points, s = taper(z["points"], v["points"])
        spread = z["spread"].copy()
        spread[:, :6] = s[:, None] * z["spread"][:, :6] + (1 - s[:, None]) * v["spread"][:, :6]
        np.savez(DATA / name / f"{a.out}.npz", points=points, spread=spread, jump=z["jump"], teachers=np.concatenate([z["teachers"], v["teachers"]]), skip=z["skip"])
        print(f"{name}: {int((s < 1).sum())} of {len(s)} frames tapered, usual opening {np.median(opening(v['points'])):.2f}")


if __name__ == "__main__":
    main()
