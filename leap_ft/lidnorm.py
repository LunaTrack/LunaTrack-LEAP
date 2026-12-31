"""Lid-point normalization: the lid points slid along the lid line the hand labels draw to
fixed places, the line itself (nearly) kept.

p1 is the upper lid's medial shoulder and p5 the lower lid's medial low point: features of
the lid, which also pin its shape. p2 and p4 sit on the smooth part toward p3, and where
exactly is a labeller's habit, so they go to a fixed arc-length fraction of the way from p1
to p3 (F2) and from p5 to p3 (F4), the hand labels' medians. That changes the line by about
1 px.

Shoulders (`shoulders=True`): p1 goes to the first point from p0 where the upper lid reaches
H1 of its peak height above the p0-p3 chord, p5 to the first point where the lower lid
reaches H5 of its depth below it. Closed eyes (no height) keep their p1 / p5.

The line: uniform Catmull-Rom through p0 p1 p2 p3 (upper) and p0 p5 p4 p3 (lower).

Usage: python -m leap_ft.lidnorm stats     per-recording fractions of the hand labels
       python -m leap_ft.lidnorm check     how far normalizing moves points and the line
       python -m leap_ft.lidnorm check-all the same with the shoulders (p1 p5) too
"""

import json
import sys

import numpy as np

F2, F4 = 0.41, 0.46
H1, H5 = 0.95, 0.92


def catmull(ctrl, n=32):
    """Uniform Catmull-Rom through ctrl [K, 2] (ends repeated) -> dense polyline."""
    c = np.vstack([ctrl[:1], ctrl, ctrl[-1:]])
    t = np.linspace(0, 1, n, endpoint=False)[:, None]
    segs = [0.5 * (2 * c[i] + (c[i + 1] - c[i - 1]) * t + (2 * c[i - 1] - 5 * c[i] + 4 * c[i + 1] - c[i + 2]) * t**2
                   + (3 * c[i] - c[i - 1] - 3 * c[i + 1] + c[i + 2]) * t**3) for i in range(1, len(c) - 2)]
    return np.vstack(segs + [ctrl[-1:]])


def arc(curve):
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(curve, axis=0), axis=1))]
    return s / max(s[-1], 1e-12)


def lids(P):
    """Upper and lower dense lid lines (both from p0 to p3) of 6 outline points [6, 2]."""
    return catmull(P[[0, 1, 2, 3]]), catmull(P[[0, 5, 4, 3]])


def fraction(curve, q):
    """Arc-length fraction of the curve point nearest to q."""
    return arc(curve)[np.argmin(np.linalg.norm(curve - q, axis=1))]


def at(curve, t):
    s = arc(curve)
    return np.array([np.interp(t, s, curve[:, 0]), np.interp(t, s, curve[:, 1])])


def fractions(P):
    """(p2 between p1 and p3, p4 between p5 and p3) as arc-length fractions."""
    up, lo = lids(P)
    t1, t2, t5, t4 = fraction(up, P[1]), fraction(up, P[2]), fraction(lo, P[5]), fraction(lo, P[4])
    return (t2 - t1) / max(1 - t1, 1e-6), (t4 - t5) / max(1 - t5, 1e-6)


def shoulder(curve, a, b, h, side):
    """The first point of the curve (from a) whose height off the chord a-b on `side` (+1 up
    in the image, -1 down) reaches h of the curve's highest; None when the curve is flat."""
    d = (b - a) / max(np.linalg.norm(b - a), 1e-12)
    y = ((curve - a) @ np.array([d[1], -d[0]])) * side
    j = int(np.argmax(y))
    if y[j] < 0.02 * np.linalg.norm(b - a):
        return None
    return curve[np.nonzero(y[: j + 1] >= h * y[j])[0][0]]


def normalize(P, f2=F2, f4=F4, shoulders=False):
    """6 (or 7) points [K, 2] -> a copy with p2 and p4 at f2 / f4 of the way to p3 (and with
    shoulders, p1 / p5 first moved to H1 / H5 of their lid's height)."""
    Q = np.array(P, np.float64).copy()
    if shoulders:
        up, lo = lids(Q[:6])
        for k, c, h, side in ((1, up, H1, 1), (5, lo, H5, -1)):
            q = shoulder(c, Q[0], Q[3], h, side)
            if q is not None:
                Q[k] = q
    up, lo = lids(Q[:6])
    t1, t5 = fraction(up, Q[1]), fraction(lo, Q[5])
    Q[2] = at(up, t1 + f2 * (1 - t1))
    Q[4] = at(lo, t5 + f4 * (1 - t5))
    return Q


def normalize_set(points, weight, idx, shoulders=False):
    """In place on points [N, 7, 2] for the frames idx with all six outline points labelled.
    Returns how many were normalized."""
    n = 0
    for i in idx:
        if (weight[i, :6] > 0).all():
            points[i, :6] = normalize(points[i, :6], shoulders=shoulders).astype(points.dtype)
            n += 1
    return n


def _hand(name):
    from leap_ft.build_dataset import DATA

    f = DATA / name / "corrections.json"
    if not f.exists():
        return np.zeros((0, 6, 2))
    c = json.loads(f.read_text(encoding="utf-8"))
    P = []
    for v in c.values():
        q = v.get("points")
        if v.get("status") == "accepted" and q and all(x is not None for x in q[:6]):
            P.append([list(x) for x in q[:6]])
    return np.array(P, np.float64).reshape(-1, 6, 2) * 224


def main():
    from leap_ft.build_dataset import splits

    s = splits()
    names = s["train"] + s["test_recording"] + s["test_session"]
    mode = sys.argv[1] if len(sys.argv) > 1 else "stats"
    allf = []
    for n in names:
        P = _hand(n)
        if not len(P):
            continue
        f = np.array([fractions(p) for p in P])
        allf.append(f)
        if mode == "stats":
            print(f"{n:24s} {len(P):3d}  p2 {np.median(f[:, 0]):.2f}  p4 {np.median(f[:, 1]):.2f}")
            continue
        moves, line = [], []
        for p in P:
            q = normalize(p, shoulders=mode == "check-all")
            moves.append(np.linalg.norm(q[[1, 2, 4, 5]] - p[[1, 2, 4, 5]], axis=1))
            (u0, l0), (u1, l1) = lids(p), lids(q)
            line.append(np.concatenate([np.min(np.linalg.norm(a[:, None] - b[None], axis=-1), 1) for a, b in ((u1, u0), (l1, l0))]))
        moves = np.array(moves)
        print(f"{n:24s} {len(P):3d}  move median p1 {np.median(moves[:, 0]):4.1f} p2 {np.median(moves[:, 1]):5.1f} "
              f"p4 {np.median(moves[:, 2]):5.1f} p5 {np.median(moves[:, 3]):4.1f} px; "
              f"line change mean {np.median([v.mean() for v in line]):.2f} max {np.median([v.max() for v in line]):.2f} px (median frame)")
    f = np.concatenate(allf)
    print(f"{'all':24s} {len(f):3d}  p2 {np.median(f[:, 0]):.2f}  p4 {np.median(f[:, 1]):.2f}  (F2 {F2}, F4 {F4})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
