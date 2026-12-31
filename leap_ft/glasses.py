"""What glasses do to the camera's picture, put on a crop whose labels are known (train --glasses).

In the order the light meets them:
  shadow       the frame keeps some LEDs off the eye: a soft edge, or a band, across the crop,
               or the whole eye darker than the skin round it
  dark corner  one end of the eye, mostly the outer one, as dark as a pupil, which a model
               easily takes for it
  pale lashes  lit strands over the pupil, which defocus then smears into a grey veil
  defocus      the lens shifts the camera's focus: a disc, not a Gaussian
  reflections  LEDs on the lens: specks, defocused discs, now and then a patch over the eye
  haze         stray light: everything drawn toward one level, perhaps on one side only
  exposure     a frame darker or brighter as a whole

Each comes on its own chance and strength, so the model meets them apart and together. The
labels stay those of the clear picture. Not covered: the lens also moves and scales the eye
(the geometric augmentation does some of that), and a frame that hides the eye itself.
"""

from functools import lru_cache

import cv2
import numpy as np


# Under this contrast of the pupil (pupil_contrast) a picture is drawn again: there even
# the teacher is lost, so the label could only teach a guess. Clear frames have 70 and more.
MIN_CONTRAST = 12
TRIES = 5


@lru_cache(maxsize=4)
def grid(side):
    y, x = np.mgrid[0:side, 0:side].astype(np.float32)
    return x, y


def disc(x, radius):
    """x defocused by a disc of this radius (px)."""
    k = int(np.ceil(radius))
    v, u = np.mgrid[-k : k + 1, -k : k + 1]
    m = np.clip(radius + 0.5 - np.hypot(u, v), 0, 1).astype(np.float32)
    return cv2.filter2D(x, -1, m / m.sum(), borderType=cv2.BORDER_REPLICATE)


def edge(side, through, rng):
    """0..1 across a soft border through a point: straight, or an arc as a rim's shadow is."""
    x, y = grid(side)
    a, soft = rng.uniform(0, 2 * np.pi), rng.uniform(1.5, 14)
    n = np.array([np.cos(a), np.sin(a)])
    if rng.random() < 0.5:
        d = (x - through[0]) * n[0] + (y - through[1]) * n[1]
    else:
        r = rng.uniform(80, 400)
        c = through - n * r
        d = np.hypot(x - c[0], y - c[1]) - r
        if rng.random() < 0.5:
            d = -d
    return 1 / (1 + np.exp(np.clip(-d / soft, -30, 30))), d, soft


def shadow(x, eye, rng):
    lit, d, soft = edge(len(x), eye + rng.normal(0, 30, 2), rng)
    if rng.random() < 0.35:  # a band: light again on its far side
        lit = np.maximum(lit, 1 / (1 + np.exp(np.clip((d + rng.uniform(15, 70)) / soft, -30, 30))))
    keep = rng.uniform(0.25, 0.85)
    return x * (keep + (1 - keep) * lit)


def dark_eye(x, lids, rng):
    m = np.zeros(x.shape, np.float32)
    cv2.fillPoly(m, [lids.round().astype(np.int32)], 1.0)
    grow = 2 * int(rng.integers(0, 7)) + 1
    m = cv2.GaussianBlur(cv2.dilate(m, np.ones((grow, grow), np.uint8)), (0, 0), rng.uniform(3, 10))
    return x * (1 - (1 - rng.uniform(0.35, 0.9)) * m)


def dark_corner(x, lids, rng):
    """One end of the eye in the dark: with the skin there, or the eye's opening alone."""
    gx, gy = grid(len(x))
    a, b = (lids[0], lids[3]) if rng.random() < 0.75 else (lids[3], lids[0])
    d = b - a
    lean = np.array([-d[1], d[0]]) * rng.normal(0, 0.4)  # the border's slant across the eye
    t = ((gx - a[0]) * (d[0] + lean[0]) + (gy - a[1]) * (d[1] + lean[1])) / max(d @ d, 1e-6)
    m = 1 / (1 + np.exp(np.clip(-(t - (1 - rng.uniform(0.1, 0.45))) / rng.uniform(0.02, 0.1), -30, 30)))
    if rng.random() < 0.6:
        eye = np.zeros(x.shape, np.float32)
        cv2.fillPoly(eye, [lids.round().astype(np.int32)], 1.0)
        grow = 2 * int(rng.integers(3, 14)) + 1
        m = m * cv2.GaussianBlur(cv2.dilate(eye, np.ones((grow, grow), np.uint8)), (0, 0), rng.uniform(3, 8))
    return x * (1 - (1 - rng.uniform(0.03, 0.5)) * m)


def pale_lashes(x, lids, rng):
    """Strands from the upper lid down over the eye; lids: p0..p5 in px."""
    m = np.zeros(x.shape, np.float32)
    across = lids[3] - lids[0]
    width = max(np.linalg.norm(across), 1e-6)
    down = lids[4:6].mean(0) - lids[1:3].mean(0)
    height = np.linalg.norm(down)
    if height < 8:  # shut: the lashes hang on the lower lid, not over a pupil
        return x
    # Along the lid's four points; the fan's lean is shared, each strand strays from it a little.
    at = np.sort(rng.uniform(0, 3, int(rng.integers(12, 45))))
    root = np.stack([np.interp(at, range(4), lids[:4, k]) for k in (0, 1)], 1)
    lean = across / width * rng.normal(0, 0.25) * height
    tip = root + down * rng.uniform(0.4, 1.2, (len(at), 1)) + lean + rng.normal(0, 4, (len(at), 2))
    for a, b in zip(root * 16, tip * 16):
        cv2.line(m, tuple(int(v) for v in a), tuple(int(v) for v in b), float(rng.uniform(0.3, 1)), int(rng.integers(1, 3)), cv2.LINE_AA, 4)
    light = np.percentile(x[::4, ::4], 60) * rng.uniform(0.4, 0.9)
    return x + (light - x) * np.minimum(m, 1) * rng.uniform(0.3, 0.9)


def spot(x, centre, radius, strength, soft, rng):
    """One reflection drawn into x: an ellipse, its light added toward white."""
    squash, t = rng.uniform(0.5, 1), rng.uniform(0, np.pi)
    reach = int(np.ceil(radius + 6 * soft))
    x0, y0 = np.maximum(np.floor(centre).astype(int) - reach, 0)
    x1, y1 = np.minimum(np.ceil(centre).astype(int) + reach + 1, len(x))
    if x0 >= x1 or y0 >= y1:
        return
    gx, gy = grid(len(x))
    dx, dy = gx[y0:y1, x0:x1] - centre[0], gy[y0:y1, x0:x1] - centre[1]
    u = dx * np.cos(t) + dy * np.sin(t)
    v = (dy * np.cos(t) - dx * np.sin(t)) / squash
    part = x[y0:y1, x0:x1]
    part += (255 - part) * strength / (1 + np.exp(np.clip((np.hypot(u, v) - radius) / soft, -30, 30)))


def reflections(x, eye, rng):
    x = x.astype(np.float32, copy=True)
    side = len(x)
    for _ in range(int(rng.integers(0, 11))):
        spot(x, rng.uniform(0, side, 2), rng.uniform(0.7, 2.5), rng.uniform(0.5, 1), rng.uniform(0.3, 0.8), rng)
    for _ in range(int(rng.integers(0, 7))):
        spot(x, rng.uniform(0, side, 2), rng.uniform(3, 13), rng.uniform(0.15, 1), rng.uniform(0.5, 2.5), rng)
    if rng.random() < 0.3:
        for _ in range(int(rng.integers(1, 4))):
            centre = eye + rng.normal(0, 30, 2) if rng.random() < 0.5 else rng.uniform(0, side, 2)
            spot(x, centre, rng.uniform(14, 28), rng.uniform(0.3, 0.95), rng.uniform(1.5, 6), rng)
    return x


def haze(x, eye, rng):
    h = rng.uniform(0.05, 0.5)
    if rng.random() < 0.4:
        h = h * edge(len(x), eye + rng.normal(0, 60, 2), rng)[0]
    return x + (rng.uniform(100, 255) - x) * h


def pupil_contrast(img, pupil):
    """How much darker the pupil still is than the ring round it, in 8-bit levels after
    base.level's gain. The pupil's dark end counts, so a reflection may cover part of it."""
    x0, y0 = np.maximum(pupil.astype(int) - 48, 0)
    x1, y1 = pupil.astype(int) + 49
    if x1 <= 0 or y1 <= 0:
        return 0.0
    gx, gy = grid(len(img))
    part, r = img[y0:y1, x0:x1], np.hypot(gx[y0:y1, x0:x1] - pupil[0], gy[y0:y1, x0:x1] - pupil[1])
    inside, ring = part[r < 14], part[(r > 26) & (r < 48)]
    if len(inside) < 20 or len(ring) < 20:
        return 0.0
    gain = min(231 / max(np.percentile(img[::4, ::4], 95), 1), 8)
    return float(np.percentile(ring, 60) - np.percentile(inside, 20)) * gain


def glasses(img, pts, w, rng, tone=None):
    """img: a gray crop, uint8 [S, S]; pts [7, 2] its points in px of img, w [7] their weights
    (a point without a label is not used). -> uint8, the same shape; a pupil that could be told
    from its surroundings before still can. tone: the 256-entry table the caller puts the
    result through; the pupil has to be visible after it (it can turn dark greys black)."""
    pupil = np.asarray(pts[6], np.float64)

    def visible(x):
        return pupil_contrast(x if tone is None else tone[x], pupil) >= MIN_CONTRAST

    check = w[6] > 0 and np.isfinite(pupil).all() and visible(img)
    for _ in range(TRIES):
        out = draw(img, pts, w, rng)
        if not check or visible(out):
            return out
    return img


def draw(img, pts, w, rng):
    x = img.astype(np.float32)
    known = np.asarray(w[:6]) > 0
    lids = np.asarray(pts[:6], np.float64) if known.all() and np.isfinite(pts[:6]).all() else None
    eye = lids.mean(0) if lids is not None else np.full(2, len(x) / 2)

    if rng.random() < 0.6:
        x = shadow(x, eye, rng)
    if lids is not None and rng.random() < 0.3:
        x = dark_eye(x, lids, rng)
    if lids is not None and rng.random() < 0.35:
        x = dark_corner(x, lids, rng)
    if lids is not None and rng.random() < 0.35:
        x = pale_lashes(x, lids, rng)
    if rng.random() < 0.7:
        x = disc(x.astype(np.float32), rng.uniform(0.5, 6))
    if rng.random() < 0.85:
        x = reflections(x, eye, rng)
    hazy = rng.random() < 0.4
    if hazy:
        x = haze(x, eye, rng)
    if rng.random() < 0.4:
        # Rounding to 8 bits below keeps a dark frame's coarse steps, which the levelling makes
        # larger again. Not both faint and dark: nothing would be left to see.
        x = x * rng.uniform(0.5 if hazy else 0.2, 1.3)
    return np.clip(x, 0, 255).astype(np.uint8)
