"""What the app does with LEAP's points, mirrored for evaluation.

- gaze: from the pupil (point 6), 1 - 2p on both axes (positive right and up), only on
  frames the gate accepts.
- gate: every point within 0.1 of the crop, the eye's width (corner 0 to corner 3)
  within 25% of the median of the last 90 widths (once there are 15), and the pupil
  inside the outline (points 0-5) grown 1.5x around its middle.
- lid: the eye aspect ratio, the mean of the 1-5 and 2-4 distances over the corner
  distance.
"""

from collections import deque

import numpy as np

POINT_MARGIN = 0.1
WIDTH_TOLERANCE = 0.25
WIDTH_HISTORY = 90
MIN_WIDTH_HISTORY = 15
OUTLINE_GROWTH = 1.5


def eye_aspect_ratio(p):
    d = lambda a, b: float(np.hypot(*(p[a] - p[b])))  # noqa: E731
    return (d(1, 5) + d(2, 4)) / 2 / d(0, 3)


def pupil_in_outline(p):
    outline = p[:6]
    middle = outline.mean(axis=0)
    grown = middle + (outline - middle) * OUTLINE_GROWTH
    x, y = p[6]
    inside = False
    for i in range(6):
        a, b = grown[i], grown[(i + 1) % 6]
        if (a[1] > y) != (b[1] > y) and x < a[0] + (y - a[1]) / (b[1] - a[1]) * (b[0] - a[0]):
            inside = not inside
    return inside


class Gate:
    def __init__(self):
        self.widths = deque(maxlen=WIDTH_HISTORY)

    def accepts(self, p):
        if not np.all((p >= -POINT_MARGIN) & (p <= 1 + POINT_MARGIN)):
            return False
        width = float(np.hypot(*(p[0] - p[3])))
        usual = sorted(self.widths)[len(self.widths) // 2] if len(self.widths) >= MIN_WIDTH_HISTORY else None
        self.widths.append(width)
        if usual is not None and abs(width / usual - 1) > WIDTH_TOLERANCE:
            return False
        return pupil_in_outline(p)


def run(points):
    """points: [N, 7, 2] in frame order -> (gaze [N, 2] NaN where refused, lid [N], accepted [N])."""
    gate = Gate()
    n = len(points)
    gaze = np.full((n, 2), np.nan)
    lid = np.full(n, np.nan)
    accepted = np.zeros(n, bool)
    for i, p in enumerate(np.asarray(points, np.float64)):
        if not np.all(np.isfinite(p)):
            continue
        lid[i] = eye_aspect_ratio(p)
        if gate.accepts(p):
            accepted[i] = True
            gaze[i] = 1 - 2 * p[6]
    return gaze, lid, accepted


def percentile(values, at):
    """replay_eval's nearest-rank percentile."""
    s = np.sort(values)
    return float(s[int(round((len(s) - 1) * at))])
